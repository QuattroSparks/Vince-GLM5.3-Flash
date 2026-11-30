// One-shot RoCE all-gather between DGX Sparks: the GPU side of b12x's "RoCEnante" protocol
// (https://github.com/local-inference-lab/b12x, b12x/comm/roce/_allgather_cute.py at commit
// 8a99d639410e39d5f39cb4037675331beceea1d4, Copyright the b12x contributors, Apache License 2.0),
// reimplemented in CUDA C++ from its CuTe DSL kernel with the same stages and memory orderings.
//
// The pinned host region (roce_proxy.c) holds, per rank: recv[src][slot], flag[src][slot][hca], send[slot] and a
// control record {seq, nbytes, error seq, missing peer, nbytes of slot 0, nbytes of slot 1, missing hca}. One launch:
//   1. every block stages its share of the local shard into send[seq & 1];
//   2. the last block to finish staging (a free-running arrival counter) publishes nbytes and rings ctrl.seq after
//      a system fence; the proxy thread RDMA-writes the payload to every peer, then a flag per HCA stripe;
//   3. one thread per (peer, HCA) spins on that stripe's flag with system-scope acquire loads (a limit poisons);
//   4. every block copies the shards in rank order: its own from the input, the peers' from the NIC-written slots;
//   5. the last block to finish advances the device epoch, so CUDA graphs replay the exchange.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_relaxed_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_relaxed_sys_v4(const uint4* p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_relaxed_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t atom_add_relaxed_gpu(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ void fence_sc_sys() { asm volatile("fence.sc.sys;" ::: "memory"); }
__device__ __forceinline__ void fence_sc_gpu() { asm volatile("fence.sc.gpu;" ::: "memory"); }

// ctrl record, in 32-bit words
constexpr int C_SEQ = 0, C_NBYTES = 1, C_ERROR = 2, C_PEER = 3, C_SLOT_NBYTES = 4, C_HCA = 6;

__global__ void gather_kernel(const uint4* __restrict__ in, uint4* __restrict__ out, int shard_packs, uint32_t nbytes,
                              int row_packs, char* recv_base, char* flag_base, char* send_base, uint32_t* ctrl,
                              long long slot_bytes, uint32_t* epoch, uint32_t* stage_ctr, uint32_t* tail_ctr,
                              uint32_t* poison, uint32_t spin_limit, int world, int rank, int slots, int flag_stride,
                              int n_hca) {
    const int tid = threadIdx.x;
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq & 1u;
    uint4* send_slot = reinterpret_cast<uint4*>(send_base + (long long)slot * slot_bytes);
    const int index = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    // a recorded timeout poisons the runtime: later launches do nothing until the host raises
    if (ld_relaxed_gpu(poison) != 0u) return;

    for (int i = index; i < shard_packs; i += stride) send_slot[i] = in[i];                         // 1. stage
    __syncthreads();
    if (tid == 0) {                                                                                 // 2. doorbell
        fence_sc_sys();
        const uint32_t prior = atom_add_relaxed_gpu(stage_ctr, 1u);
        if ((prior + 1u) % gridDim.x == 0u) {
            st_relaxed_sys(ctrl + C_NBYTES, nbytes);
            st_relaxed_sys(ctrl + C_SLOT_NBYTES + slot, nbytes);
            fence_sc_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        }
    }
    if (tid < world * n_hca) {                                                                      // 3. wait
        const int peer = tid / n_hca, hca = tid - peer * n_hca;
        if (peer != rank) {
            const uint32_t* flag = reinterpret_cast<const uint32_t*>(
                flag_base + (((long long)peer * slots + slot) * n_hca + hca) * flag_stride);
            uint32_t polls = 0;
            while (ld_acquire_sys(flag) != seq) {
                if (++polls >= spin_limit) {
                    st_relaxed_sys(ctrl + C_PEER, (uint32_t)peer);
                    st_relaxed_sys(ctrl + C_HCA, (uint32_t)hca);
                    st_relaxed_sys(ctrl + C_ERROR, seq);
                    st_release_gpu(poison, seq);
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(poison) == 0u) {                                                             // 4. copy out
        const int out_row_packs = world * row_packs;
        for (int source = 0; source < world; ++source) {
            const uint4* peer_slot = reinterpret_cast<const uint4*>(
                recv_base + ((long long)source * slots + slot) * slot_bytes);
            for (int i = index; i < shard_packs; i += stride) {
                const int row = i / row_packs, col = i - row * row_packs;
                const uint4 w = source == rank ? in[i] : ld_relaxed_sys_v4(peer_slot + i);
                out[(long long)row * out_row_packs + (long long)source * row_packs + col] = w;
            }
        }
    }
    fence_sc_gpu();                                                                                 // 5. epoch
    __syncthreads();
    if (tid == 0) {
        const uint32_t prior = atom_add_relaxed_gpu(tail_ctr, 1u);
        if ((prior + 1u) % gridDim.x == 0u) {
            fence_sc_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(epoch, seq);
        }
    }
}


// Fused RoCE all-gather + rank-ordered fp32 sum -> bf16 round + 4-stream mHC hc_post (in-place on x).
// Exact same protocol (steps 1-3, 5) and exact same arithmetic as gather_kernel + glue._hc_post (ROUND=False).
__global__ void gather_hc_post_kernel(
    const uint4* __restrict__ in, __nv_bfloat16* __restrict__ x, const float* __restrict__ post,
    const float* __restrict__ comb, int shard_packs, uint32_t nbytes, int d_packs, char* recv_base, char* flag_base,
    char* send_base, uint32_t* ctrl, long long slot_bytes, uint32_t* epoch, uint32_t* stage_ctr, uint32_t* tail_ctr,
    uint32_t* poison, uint32_t spin_limit, int world, int rank, int slots, int flag_stride, int n_hca) {
    const int tid = threadIdx.x;
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq & 1u;
    uint4* send_slot = reinterpret_cast<uint4*>(send_base + (long long)slot * slot_bytes);
    const int index = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    if (ld_relaxed_gpu(poison) != 0u) return;

    for (int i = index; i < shard_packs; i += stride) send_slot[i] = in[i];
    __syncthreads();
    if (tid == 0) {
        fence_sc_sys();
        const uint32_t prior = atom_add_relaxed_gpu(stage_ctr, 1u);
        if ((prior + 1u) % gridDim.x == 0u) {
            st_relaxed_sys(ctrl + C_NBYTES, nbytes);
            st_relaxed_sys(ctrl + C_SLOT_NBYTES + slot, nbytes);
            fence_sc_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        }
    }
    if (tid < world * n_hca) {
        const int peer = tid / n_hca, hca = tid - peer * n_hca;
        if (peer != rank) {
            const uint32_t* flag = reinterpret_cast<const uint32_t*>(
                flag_base + (((long long)peer * slots + slot) * n_hca + hca) * flag_stride);
            uint32_t polls = 0;
            while (ld_acquire_sys(flag) != seq) {
                if (++polls >= spin_limit) {
                    st_relaxed_sys(ctrl + C_PEER, (uint32_t)peer);
                    st_relaxed_sys(ctrl + C_HCA, (uint32_t)hca);
                    st_relaxed_sys(ctrl + C_ERROR, seq);
                    st_release_gpu(poison, seq);
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(poison) == 0u) {
        const int D = d_packs * 4;
        for (int i = index; i < shard_packs; i += stride) {
            const int row = i / d_packs;
            const int d = (i - row * d_packs) * 4;
            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
            for (int source = 0; source < world; ++source) {
                uint4 w;
                if (source == rank) {
                    w = in[i];
                } else {
                    const uint4* peer_slot = reinterpret_cast<const uint4*>(
                        recv_base + ((long long)source * slots + slot) * slot_bytes);
                    w = ld_relaxed_sys_v4(peer_slot + i);
                }
                const float f0 = __uint_as_float(w.x), f1 = __uint_as_float(w.y),
                            f2 = __uint_as_float(w.z), f3 = __uint_as_float(w.w);
                if (source == 0) {
                    acc0 = f0; acc1 = f1; acc2 = f2; acc3 = f3;
                } else {
                    acc0 += f0; acc1 += f1; acc2 += f2; acc3 += f3;
                }
            }
            const float br[4] = {
                __bfloat162float(__float2bfloat16_rn(acc0)),
                __bfloat162float(__float2bfloat16_rn(acc1)),
                __bfloat162float(__float2bfloat16_rn(acc2)),
                __bfloat162float(__float2bfloat16_rn(acc3)),
            };
            __nv_bfloat16* xrow = x + (size_t)row * (4 * D) + d;
            float xv[4][4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint2 xw = *reinterpret_cast<const uint2*>(xrow + (size_t)s * D);
                const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&xw.x);
                const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&xw.y);
                xv[s][0] = __low2float(h0); xv[s][1] = __high2float(h0);
                xv[s][2] = __low2float(h1); xv[s][3] = __high2float(h1);
            }
            const float* crow = comb + (size_t)row * 16;
            const float* prow = post + (size_t)row * 4;
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float c0 = crow[0 * 4 + s];
                const float c1 = crow[1 * 4 + s];
                const float c2 = crow[2 * 4 + s];
                const float c3 = crow[3 * 4 + s];
                const float ps = prow[s];
                float ov[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // Match Triton _hc_post's exact sm_121 FMA contraction (f32x2 SLP swap on s=0 even lanes).
                    float mixed = (s == 0 && (j & 1) == 0)
                        ? __fmaf_rn(c1, xv[1][j], __fmul_rn(c0, xv[0][j]))
                        : __fmaf_rn(c0, xv[0][j], __fmul_rn(c1, xv[1][j]));
                    mixed = __fmaf_rn(c2, xv[2][j], mixed);
                    mixed = __fmaf_rn(c3, xv[3][j], mixed);
                    ov[j] = __fmaf_rn(ps, br[j], mixed);
                }
                const __nv_bfloat162 o0 = __floats2bfloat162_rn(ov[0], ov[1]);
                const __nv_bfloat162 o1 = __floats2bfloat162_rn(ov[2], ov[3]);
                uint2 packed;
                packed.x = *reinterpret_cast<const uint32_t*>(&o0);
                packed.y = *reinterpret_cast<const uint32_t*>(&o1);
                *reinterpret_cast<uint2*>(xrow + (size_t)s * D) = packed;
            }
        }
    }
    fence_sc_gpu();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prior = atom_add_relaxed_gpu(tail_ctr, 1u);
        if ((prior + 1u) % gridDim.x == 0u) {
            fence_sc_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(epoch, seq);
        }
    }
}

// Fused RoCE all-gather + rank-ordered fp32 sum -> bf16 (replaces all_gather + clone + 3x add_ + to(bf16) in DFlash2).
__global__ void gather_sum_bf16_kernel(
    const uint4* __restrict__ in, uint2* __restrict__ out, int shard_packs, uint32_t nbytes, char* recv_base,
    char* flag_base, char* send_base, uint32_t* ctrl, long long slot_bytes, uint32_t* epoch, uint32_t* stage_ctr,
    uint32_t* tail_ctr, uint32_t* poison, uint32_t spin_limit, int world, int rank, int slots, int flag_stride,
    int n_hca) {
    const int tid = threadIdx.x;
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq & 1u;
    uint4* send_slot = reinterpret_cast<uint4*>(send_base + (long long)slot * slot_bytes);
    const int index = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;
    if (ld_relaxed_gpu(poison) != 0u) return;

    for (int i = index; i < shard_packs; i += stride) send_slot[i] = in[i];
    __syncthreads();
    if (tid == 0) {
        fence_sc_sys();
        const uint32_t prior = atom_add_relaxed_gpu(stage_ctr, 1u);
        if ((prior + 1u) % gridDim.x == 0u) {
            st_relaxed_sys(ctrl + C_NBYTES, nbytes);
            st_relaxed_sys(ctrl + C_SLOT_NBYTES + slot, nbytes);
            fence_sc_sys();
            st_relaxed_sys(ctrl + C_SEQ, seq);
        }
    }
    if (tid < world * n_hca) {
        const int peer = tid / n_hca, hca = tid - peer * n_hca;
        if (peer != rank) {
            const uint32_t* flag = reinterpret_cast<const uint32_t*>(
                flag_base + (((long long)peer * slots + slot) * n_hca + hca) * flag_stride);
            uint32_t polls = 0;
            while (ld_acquire_sys(flag) != seq) {
                if (++polls >= spin_limit) {
                    st_relaxed_sys(ctrl + C_PEER, (uint32_t)peer);
                    st_relaxed_sys(ctrl + C_HCA, (uint32_t)hca);
                    st_relaxed_sys(ctrl + C_ERROR, seq);
                    st_release_gpu(poison, seq);
                    break;
                }
            }
        }
    }
    __syncthreads();
    if (ld_relaxed_gpu(poison) == 0u) {
        for (int i = index; i < shard_packs; i += stride) {
            float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
            for (int source = 0; source < world; ++source) {
                uint4 w;
                if (source == rank) {
                    w = in[i];
                } else {
                    const uint4* peer_slot = reinterpret_cast<const uint4*>(
                        recv_base + ((long long)source * slots + slot) * slot_bytes);
                    w = ld_relaxed_sys_v4(peer_slot + i);
                }
                const float f0 = __uint_as_float(w.x), f1 = __uint_as_float(w.y),
                            f2 = __uint_as_float(w.z), f3 = __uint_as_float(w.w);
                if (source == 0) {
                    acc0 = f0; acc1 = f1; acc2 = f2; acc3 = f3;
                } else {
                    acc0 += f0; acc1 += f1; acc2 += f2; acc3 += f3;
                }
            }
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc0, acc1);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc2, acc3);
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&o0);
            packed.y = *reinterpret_cast<const uint32_t*>(&o1);
            out[i] = packed;
        }
    }
    fence_sc_gpu();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prior = atom_add_relaxed_gpu(tail_ctr, 1u);
        if ((prior + 1u) % gridDim.x == 0u) {
            fence_sc_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(epoch, seq);
        }
    }
}

}  // namespace


void roce_gather_cuda(const at::Tensor& in, at::Tensor& out, int64_t shard_packs, int64_t nbytes, int64_t row_packs,
                      int64_t recv_base, int64_t flag_base, int64_t send_base, int64_t ctrl, int64_t slot_bytes,
                      int64_t epoch, int64_t stage_ctr, int64_t tail_ctr, int64_t poison, int64_t spin_limit,
                      int64_t world, int64_t rank, int64_t slots, int64_t flag_stride, int64_t n_hca, int64_t grid,
                      int64_t threads) {
    auto stream = at::cuda::getCurrentCUDAStream();
    gather_kernel<<<(unsigned)grid, (unsigned)threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(in.data_ptr()), reinterpret_cast<uint4*>(out.data_ptr()), (int)shard_packs,
        (uint32_t)nbytes, (int)row_packs, reinterpret_cast<char*>(recv_base), reinterpret_cast<char*>(flag_base),
        reinterpret_cast<char*>(send_base), reinterpret_cast<uint32_t*>(ctrl), (long long)slot_bytes,
        reinterpret_cast<uint32_t*>(epoch), reinterpret_cast<uint32_t*>(stage_ctr),
        reinterpret_cast<uint32_t*>(tail_ctr), reinterpret_cast<uint32_t*>(poison), (uint32_t)spin_limit, (int)world,
        (int)rank, (int)slots, (int)flag_stride, (int)n_hca);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void roce_gather_hc_post_cuda(
    const at::Tensor& in, at::Tensor& x, const at::Tensor& post, const at::Tensor& comb, int64_t shard_packs,
    int64_t nbytes, int64_t d_packs, int64_t recv_base, int64_t flag_base, int64_t send_base, int64_t ctrl,
    int64_t slot_bytes, int64_t epoch, int64_t stage_ctr, int64_t tail_ctr, int64_t poison, int64_t spin_limit,
    int64_t world, int64_t rank, int64_t slots, int64_t flag_stride, int64_t n_hca, int64_t grid, int64_t threads) {
    auto stream = at::cuda::getCurrentCUDAStream();
    gather_hc_post_kernel<<<(unsigned)grid, (unsigned)threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(in.data_ptr()), reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
        post.data_ptr<float>(), comb.data_ptr<float>(), (int)shard_packs, (uint32_t)nbytes, (int)d_packs,
        reinterpret_cast<char*>(recv_base), reinterpret_cast<char*>(flag_base), reinterpret_cast<char*>(send_base),
        reinterpret_cast<uint32_t*>(ctrl), (long long)slot_bytes, reinterpret_cast<uint32_t*>(epoch),
        reinterpret_cast<uint32_t*>(stage_ctr), reinterpret_cast<uint32_t*>(tail_ctr),
        reinterpret_cast<uint32_t*>(poison), (uint32_t)spin_limit, (int)world, (int)rank, (int)slots,
        (int)flag_stride, (int)n_hca);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void roce_gather_sum_bf16_cuda(
    const at::Tensor& in, at::Tensor& out, int64_t shard_packs, int64_t nbytes, int64_t recv_base, int64_t flag_base,
    int64_t send_base, int64_t ctrl, int64_t slot_bytes, int64_t epoch, int64_t stage_ctr, int64_t tail_ctr,
    int64_t poison, int64_t spin_limit, int64_t world, int64_t rank, int64_t slots, int64_t flag_stride, int64_t n_hca,
    int64_t grid, int64_t threads) {
    auto stream = at::cuda::getCurrentCUDAStream();
    gather_sum_bf16_kernel<<<(unsigned)grid, (unsigned)threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(in.data_ptr()), reinterpret_cast<uint2*>(out.data_ptr()), (int)shard_packs,
        (uint32_t)nbytes, reinterpret_cast<char*>(recv_base), reinterpret_cast<char*>(flag_base),
        reinterpret_cast<char*>(send_base), reinterpret_cast<uint32_t*>(ctrl), (long long)slot_bytes,
        reinterpret_cast<uint32_t*>(epoch), reinterpret_cast<uint32_t*>(stage_ctr),
        reinterpret_cast<uint32_t*>(tail_ctr), reinterpret_cast<uint32_t*>(poison), (uint32_t)spin_limit, (int)world,
        (int)rank, (int)slots, (int)flag_stride, (int)n_hca);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
