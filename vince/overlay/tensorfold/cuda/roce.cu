// Vince GLM5.3 Flash v3.0 RoCE decode kernels:
//   - 3-slot addressing (slot = seq % slots)
//   - Single-block host-flag polling (block 0 polls peer flags + own doorbell, signals GPU-scope `ready = poison + 1`
//     in L2 for blocks 1..gridDim.x-1; eliminates ~2.4 us/block PCIe polling contention from pico-dgx-ds4)
//   - Single system fence on staging (GPU fence per block, single fence.acq_rel.sys + st.release.sys on last block)
//   - Programmatic Dependent Launch (PDL, TF_GLM_PDL=1): griddepcontrol.wait at entry before reading non-__restrict__
//     inputs, griddepcontrol.launch_dependents right after doorbell so downstream kernel prefetches weights during wait

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

namespace {

static bool pdl_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = getenv("TF_GLM_PDL");
        v = (!e || !*e || e[0] != '0') ? 1 : 0;
    }
    return v != 0;
}

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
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
__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_release_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}
__device__ __forceinline__ void fence_acq_rel_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
__device__ __forceinline__ void fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

// ctrl record in 32-bit words (fits 3-slot nbytes at ctrl[4..6], C_HCA at 7)
constexpr int C_SEQ = 0, C_NBYTES = 1, C_ERROR = 2, C_PEER = 3, C_SLOT_NBYTES = 4, C_HCA = 7;

__device__ __forceinline__ void roce_doorbell_and_wait(
    uint32_t seq, uint32_t slot, uint32_t nbytes, char* flag_base, uint32_t* ctrl, uint32_t* stage_ctr,
    uint32_t* poison, uint32_t spin_limit, int world, int rank, int slots, int flag_stride, int n_hca) {
    const int tid = threadIdx.x;
    uint32_t* ready = poison + 1;

    __syncthreads();
    if (tid == 0) {
        bool last = gridDim.x == 1;
        if (!last) {
            fence_acq_rel_gpu();
            const uint32_t prior = atom_add_acq_rel_gpu(stage_ctr, 1u);
            last = ((prior + 1u) % gridDim.x) == 0u;
        }
        if (last) {
            fence_acq_rel_sys();
            st_relaxed_sys(ctrl + C_NBYTES, nbytes);
            st_relaxed_sys(ctrl + C_SLOT_NBYTES + slot, nbytes);
            st_release_sys(ctrl + C_SEQ, seq);
        }
    }
    __syncthreads();
    pdl_launch();

    // Single-block host polling: only block 0 polls peer flags + own doorbell (grid barrier),
    // then signals GPU-scope `ready` in L2 for blocks 1..gridDim.x-1.
    if (blockIdx.x == 0) {
        if (tid < 32) {
            const int total_flags = world * n_hca;
            const uint32_t* fptr = nullptr;
            int f_peer = -1, f_hca = 0;
            if (tid < total_flags) {
                const int peer = tid / n_hca, hca = tid - peer * n_hca;
                if (peer != rank) {
                    fptr = reinterpret_cast<const uint32_t*>(
                        flag_base + (((long long)peer * slots + slot) * n_hca + hca) * flag_stride);
                    f_peer = peer;
                    f_hca = hca;
                }
            }
            bool ok = (fptr == nullptr);
            uint32_t polls = 0;
            while (!__all_sync(0xffffffffu, ok)) {
                if (!ok) {
                    if (ld_acquire_sys(fptr) == seq) {
                        ok = true;
                    } else if (++polls >= spin_limit) {
                        st_relaxed_sys(ctrl + C_PEER, (uint32_t)f_peer);
                        st_relaxed_sys(ctrl + C_HCA, (uint32_t)f_hca);
                        st_relaxed_sys(ctrl + C_ERROR, seq);
                        st_release_gpu(poison, seq);
                        ok = true;
                    }
                }
            }
        }
        __syncthreads();
        if (tid == 0 && gridDim.x > 1) st_release_gpu(ready, seq);
    } else {
        if (tid == 0) {
            while ((int32_t)(ld_acquire_gpu(ready) - seq) < 0) {
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void roce_finish_epoch(uint32_t seq, uint32_t* ctrl, uint32_t* tail_ctr, uint32_t* epoch) {
    __syncthreads();
    if (threadIdx.x == 0) {
        bool last = gridDim.x == 1;
        if (!last) {
            fence_acq_rel_gpu();
            const uint32_t prior = atom_add_acq_rel_gpu(tail_ctr, 1u);
            last = ((prior + 1u) % gridDim.x) == 0u;
        }
        if (last) {
            fence_acq_rel_gpu();
            if (ld_relaxed_sys(ctrl + C_ERROR) == 0u) st_release_gpu(epoch, seq);
        }
    }
}

__global__ void gather_kernel(const uint4* in, uint4* out, int shard_packs, uint32_t nbytes,
                              int row_packs, char* recv_base, char* flag_base, char* send_base, uint32_t* ctrl,
                              long long slot_bytes, uint32_t* epoch, uint32_t* stage_ctr, uint32_t* tail_ctr,
                              uint32_t* poison, uint32_t spin_limit, int world, int rank, int slots, int flag_stride,
                              int n_hca) {
    pdl_wait();
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(poison) != 0u) return;
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq % (uint32_t)slots;
    uint4* send_slot = reinterpret_cast<uint4*>(send_base + (long long)slot * slot_bytes);
    const int index = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    for (int i = index; i < shard_packs; i += stride) send_slot[i] = in[i];
    roce_doorbell_and_wait(seq, slot, nbytes, flag_base, ctrl, stage_ctr, poison, spin_limit, world, rank, slots,
                           flag_stride, n_hca);

    if (ld_relaxed_gpu(poison) == 0u) {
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
    roce_finish_epoch(seq, ctrl, tail_ctr, epoch);
}

__global__ void gather_hc_post_kernel(
    const uint4* in, __nv_bfloat16* x, const float* post, const float* comb, int shard_packs, uint32_t nbytes,
    int d_packs, char* recv_base, char* flag_base, char* send_base, uint32_t* ctrl, long long slot_bytes,
    uint32_t* epoch, uint32_t* stage_ctr, uint32_t* tail_ctr, uint32_t* poison, uint32_t spin_limit, int world,
    int rank, int slots, int flag_stride, int n_hca) {
    pdl_wait();
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(poison) != 0u) return;
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq % (uint32_t)slots;
    uint4* send_slot = reinterpret_cast<uint4*>(send_base + (long long)slot * slot_bytes);
    const int index = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    for (int i = index; i < shard_packs; i += stride) send_slot[i] = in[i];
    roce_doorbell_and_wait(seq, slot, nbytes, flag_base, ctrl, stage_ctr, poison, spin_limit, world, rank, slots,
                           flag_stride, n_hca);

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
    roce_finish_epoch(seq, ctrl, tail_ctr, epoch);
}

__global__ void gather_sum_bf16_kernel(
    const uint4* in, uint2* out, int shard_packs, uint32_t nbytes, char* recv_base,
    char* flag_base, char* send_base, uint32_t* ctrl, long long slot_bytes, uint32_t* epoch, uint32_t* stage_ctr,
    uint32_t* tail_ctr, uint32_t* poison, uint32_t spin_limit, int world, int rank, int slots, int flag_stride,
    int n_hca) {
    pdl_wait();
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(poison) != 0u) return;
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq % (uint32_t)slots;
    uint4* send_slot = reinterpret_cast<uint4*>(send_base + (long long)slot * slot_bytes);
    const int index = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    for (int i = index; i < shard_packs; i += stride) send_slot[i] = in[i];
    roce_doorbell_and_wait(seq, slot, nbytes, flag_base, ctrl, stage_ctr, poison, spin_limit, world, rank, slots,
                           flag_stride, n_hca);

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
    roce_finish_epoch(seq, ctrl, tail_ctr, epoch);
}


__device__ __forceinline__ void unpack8_bf16(uint4 w, float (&f)[8]) {
    const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        f[2 * k]     = __uint_as_float(u[k] << 16);
        f[2 * k + 1] = __uint_as_float(u[k] & 0xffff0000u);
    }
}

__device__ __forceinline__ uint4 pack8_f32_to_bf16(const uint4 w0, const uint4 w1) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(__uint_as_float(w0.x), __uint_as_float(w0.y));
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(__uint_as_float(w0.z), __uint_as_float(w0.w));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(__uint_as_float(w1.x), __uint_as_float(w1.y));
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(__uint_as_float(w1.z), __uint_as_float(w1.w));
    uint4 pk;
    pk.x = *reinterpret_cast<const uint32_t*>(&b0);
    pk.y = *reinterpret_cast<const uint32_t*>(&b1);
    pk.z = *reinterpret_cast<const uint32_t*>(&b2);
    pk.w = *reinterpret_cast<const uint32_t*>(&b3);
    return pk;
}

// BF16-wire RoCE all-gather + mHC hc_post: stages fp32 `in` as bf16 (half wire bytes!), sums all ranks' bf16 shards
// in strict rank order (own shard uses the same bf16 rounding so every rank is bit-identical), updates x in place.
__global__ void gather_hc_post_bf16_kernel(
    const uint4* in, __nv_bfloat16* x, const float* post, const float* comb, int wire_packs, uint32_t wire_bytes,
    int d_wp, char* recv_base, char* flag_base, char* send_base, uint32_t* ctrl, long long slot_bytes,
    uint32_t* epoch, uint32_t* stage_ctr, uint32_t* tail_ctr, uint32_t* poison, uint32_t spin_limit, int world,
    int rank, int slots, int flag_stride, int n_hca) {
    pdl_wait();
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(poison) != 0u) return;
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq % (uint32_t)slots;
    uint4* send_slot = reinterpret_cast<uint4*>(send_base + (long long)slot * slot_bytes);
    const int index = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    for (int i = index; i < wire_packs; i += stride) {
        send_slot[i] = pack8_f32_to_bf16(in[2 * i], in[2 * i + 1]);
    }
    roce_doorbell_and_wait(seq, slot, wire_bytes, flag_base, ctrl, stage_ctr, poison, spin_limit, world, rank, slots,
                           flag_stride, n_hca);

    if (ld_relaxed_gpu(poison) == 0u) {
        const int D = d_wp * 8;
        for (int i = index; i < wire_packs; i += stride) {
            const int row = i / d_wp;
            const int d = (i - row * d_wp) * 8;
            float acc[8];
            for (int source = 0; source < world; ++source) {
                uint4 w;
                if (source == rank) {
                    w = pack8_f32_to_bf16(in[2 * i], in[2 * i + 1]);
                } else {
                    const uint4* peer_slot = reinterpret_cast<const uint4*>(
                        recv_base + ((long long)source * slots + slot) * slot_bytes);
                    w = ld_relaxed_sys_v4(peer_slot + i);
                }
                float f[8];
                unpack8_bf16(w, f);
                if (source == 0) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = f[j];
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] += f[j];
                }
            }
            float br[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) br[j] = __bfloat162float(__float2bfloat16_rn(acc[j]));
            __nv_bfloat16* xrow = x + (size_t)row * (4 * D) + d;
            float xv[4][8];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint4 xw = *reinterpret_cast<const uint4*>(xrow + (size_t)s * D);
                unpack8_bf16(xw, xv[s]);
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
                float ov[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float mixed = (s == 0 && (j & 1) == 0)
                        ? __fmaf_rn(c1, xv[1][j], __fmul_rn(c0, xv[0][j]))
                        : __fmaf_rn(c0, xv[0][j], __fmul_rn(c1, xv[1][j]));
                    mixed = __fmaf_rn(c2, xv[2][j], mixed);
                    mixed = __fmaf_rn(c3, xv[3][j], mixed);
                    ov[j] = __fmaf_rn(ps, br[j], mixed);
                }
                const __nv_bfloat162 o0 = __floats2bfloat162_rn(ov[0], ov[1]);
                const __nv_bfloat162 o1 = __floats2bfloat162_rn(ov[2], ov[3]);
                const __nv_bfloat162 o2 = __floats2bfloat162_rn(ov[4], ov[5]);
                const __nv_bfloat162 o3 = __floats2bfloat162_rn(ov[6], ov[7]);
                uint4 packed;
                packed.x = *reinterpret_cast<const uint32_t*>(&o0);
                packed.y = *reinterpret_cast<const uint32_t*>(&o1);
                packed.z = *reinterpret_cast<const uint32_t*>(&o2);
                packed.w = *reinterpret_cast<const uint32_t*>(&o3);
                *reinterpret_cast<uint4*>(xrow + (size_t)s * D) = packed;
            }
        }
    }
    roce_finish_epoch(seq, ctrl, tail_ctr, epoch);
}

// BF16-wire RoCE all-gather + rank-ordered sum -> bf16 out (DFlash2).
__global__ void gather_sum_bf16_in16_kernel(
    const uint4* in, uint4* out, int wire_packs, uint32_t wire_bytes, char* recv_base,
    char* flag_base, char* send_base, uint32_t* ctrl, long long slot_bytes, uint32_t* epoch, uint32_t* stage_ctr,
    uint32_t* tail_ctr, uint32_t* poison, uint32_t spin_limit, int world, int rank, int slots, int flag_stride,
    int n_hca) {
    pdl_wait();
    const int tid = threadIdx.x;
    if (ld_relaxed_gpu(poison) != 0u) return;
    const uint32_t seq = ld_relaxed_gpu(epoch) + 1u;
    const uint32_t slot = seq % (uint32_t)slots;
    uint4* send_slot = reinterpret_cast<uint4*>(send_base + (long long)slot * slot_bytes);
    const int index = blockIdx.x * blockDim.x + tid, stride = gridDim.x * blockDim.x;

    for (int i = index; i < wire_packs; i += stride) {
        send_slot[i] = pack8_f32_to_bf16(in[2 * i], in[2 * i + 1]);
    }
    roce_doorbell_and_wait(seq, slot, wire_bytes, flag_base, ctrl, stage_ctr, poison, spin_limit, world, rank, slots,
                           flag_stride, n_hca);

    if (ld_relaxed_gpu(poison) == 0u) {
        for (int i = index; i < wire_packs; i += stride) {
            float acc[8];
            for (int source = 0; source < world; ++source) {
                uint4 w;
                if (source == rank) {
                    w = pack8_f32_to_bf16(in[2 * i], in[2 * i + 1]);
                } else {
                    const uint4* peer_slot = reinterpret_cast<const uint4*>(
                        recv_base + ((long long)source * slots + slot) * slot_bytes);
                    w = ld_relaxed_sys_v4(peer_slot + i);
                }
                float f[8];
                unpack8_bf16(w, f);
                if (source == 0) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] = f[j];
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[j] += f[j];
                }
            }
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(acc[0], acc[1]);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(acc[2], acc[3]);
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4], acc[5]);
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(acc[6], acc[7]);
            uint4 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&o0);
            packed.y = *reinterpret_cast<const uint32_t*>(&o1);
            packed.z = *reinterpret_cast<const uint32_t*>(&o2);
            packed.w = *reinterpret_cast<const uint32_t*>(&o3);
            out[i] = packed;
        }
    }
    roce_finish_epoch(seq, ctrl, tail_ctr, epoch);
}

template <typename Kernel, typename... Args>
static void launch_pdl(Kernel k, unsigned grid, unsigned threads, cudaStream_t stream, Args... args) {
    if (pdl_enabled()) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(grid);
        cfg.blockDim = dim3(threads);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, args...));
    } else {
        k<<<grid, threads, 0, stream>>>(args...);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

}  // namespace

void roce_gather_cuda(const at::Tensor& in, at::Tensor& out, int64_t shard_packs, int64_t nbytes, int64_t row_packs,
                      int64_t recv_base, int64_t flag_base, int64_t send_base, int64_t ctrl, int64_t slot_bytes,
                      int64_t epoch, int64_t stage_ctr, int64_t tail_ctr, int64_t poison, int64_t spin_limit,
                      int64_t world, int64_t rank, int64_t slots, int64_t flag_stride, int64_t n_hca, int64_t grid,
                      int64_t threads) {
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_pdl(gather_kernel, (unsigned)grid, (unsigned)threads, stream,
        reinterpret_cast<const uint4*>(in.data_ptr()), reinterpret_cast<uint4*>(out.data_ptr()), (int)shard_packs,
        (uint32_t)nbytes, (int)row_packs, reinterpret_cast<char*>(recv_base), reinterpret_cast<char*>(flag_base),
        reinterpret_cast<char*>(send_base), reinterpret_cast<uint32_t*>(ctrl), (long long)slot_bytes,
        reinterpret_cast<uint32_t*>(epoch), reinterpret_cast<uint32_t*>(stage_ctr),
        reinterpret_cast<uint32_t*>(tail_ctr), reinterpret_cast<uint32_t*>(poison), (uint32_t)spin_limit, (int)world,
        (int)rank, (int)slots, (int)flag_stride, (int)n_hca);
}

void roce_gather_hc_post_cuda(
    const at::Tensor& in, at::Tensor& x, const at::Tensor& post, const at::Tensor& comb, int64_t shard_packs,
    int64_t nbytes, int64_t d_packs, int64_t recv_base, int64_t flag_base, int64_t send_base, int64_t ctrl,
    int64_t slot_bytes, int64_t epoch, int64_t stage_ctr, int64_t tail_ctr, int64_t poison, int64_t spin_limit,
    int64_t world, int64_t rank, int64_t slots, int64_t flag_stride, int64_t n_hca, int64_t grid, int64_t threads) {
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_pdl(gather_hc_post_kernel, (unsigned)grid, (unsigned)threads, stream,
        reinterpret_cast<const uint4*>(in.data_ptr()), reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
        post.data_ptr<float>(), comb.data_ptr<float>(), (int)shard_packs, (uint32_t)nbytes, (int)d_packs,
        reinterpret_cast<char*>(recv_base), reinterpret_cast<char*>(flag_base), reinterpret_cast<char*>(send_base),
        reinterpret_cast<uint32_t*>(ctrl), (long long)slot_bytes, reinterpret_cast<uint32_t*>(epoch),
        reinterpret_cast<uint32_t*>(stage_ctr), reinterpret_cast<uint32_t*>(tail_ctr),
        reinterpret_cast<uint32_t*>(poison), (uint32_t)spin_limit, (int)world, (int)rank, (int)slots,
        (int)flag_stride, (int)n_hca);
}

void roce_gather_sum_bf16_cuda(
    const at::Tensor& in, at::Tensor& out, int64_t shard_packs, int64_t nbytes, int64_t recv_base, int64_t flag_base,
    int64_t send_base, int64_t ctrl, int64_t slot_bytes, int64_t epoch, int64_t stage_ctr, int64_t tail_ctr,
    int64_t poison, int64_t spin_limit, int64_t world, int64_t rank, int64_t slots, int64_t flag_stride, int64_t n_hca,
    int64_t grid, int64_t threads) {
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_pdl(gather_sum_bf16_kernel, (unsigned)grid, (unsigned)threads, stream,
        reinterpret_cast<const uint4*>(in.data_ptr()), reinterpret_cast<uint2*>(out.data_ptr()), (int)shard_packs,
        (uint32_t)nbytes, reinterpret_cast<char*>(recv_base), reinterpret_cast<char*>(flag_base),
        reinterpret_cast<char*>(send_base), reinterpret_cast<uint32_t*>(ctrl), (long long)slot_bytes,
        reinterpret_cast<uint32_t*>(epoch), reinterpret_cast<uint32_t*>(stage_ctr),
        reinterpret_cast<uint32_t*>(tail_ctr), reinterpret_cast<uint32_t*>(poison), (uint32_t)spin_limit, (int)world,
        (int)rank, (int)slots, (int)flag_stride, (int)n_hca);
}


void roce_gather_hc_post_bf16_cuda(
    const at::Tensor& in, at::Tensor& x, const at::Tensor& post, const at::Tensor& comb, int64_t wire_packs,
    int64_t wire_bytes, int64_t d_wp, int64_t recv_base, int64_t flag_base, int64_t send_base, int64_t ctrl,
    int64_t slot_bytes, int64_t epoch, int64_t stage_ctr, int64_t tail_ctr, int64_t poison, int64_t spin_limit,
    int64_t world, int64_t rank, int64_t slots, int64_t flag_stride, int64_t n_hca, int64_t grid, int64_t threads) {
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_pdl(gather_hc_post_bf16_kernel, (unsigned)grid, (unsigned)threads, stream,
        reinterpret_cast<const uint4*>(in.data_ptr()), reinterpret_cast<__nv_bfloat16*>(x.data_ptr()),
        post.data_ptr<float>(), comb.data_ptr<float>(), (int)wire_packs, (uint32_t)wire_bytes, (int)d_wp,
        reinterpret_cast<char*>(recv_base), reinterpret_cast<char*>(flag_base), reinterpret_cast<char*>(send_base),
        reinterpret_cast<uint32_t*>(ctrl), (long long)slot_bytes, reinterpret_cast<uint32_t*>(epoch),
        reinterpret_cast<uint32_t*>(stage_ctr), reinterpret_cast<uint32_t*>(tail_ctr),
        reinterpret_cast<uint32_t*>(poison), (uint32_t)spin_limit, (int)world, (int)rank, (int)slots,
        (int)flag_stride, (int)n_hca);
}

void roce_gather_sum_bf16_in16_cuda(
    const at::Tensor& in, at::Tensor& out, int64_t wire_packs, int64_t wire_bytes, int64_t recv_base,
    int64_t flag_base, int64_t send_base, int64_t ctrl, int64_t slot_bytes, int64_t epoch, int64_t stage_ctr,
    int64_t tail_ctr, int64_t poison, int64_t spin_limit, int64_t world, int64_t rank, int64_t slots,
    int64_t flag_stride, int64_t n_hca, int64_t grid, int64_t threads) {
    auto stream = at::cuda::getCurrentCUDAStream();
    launch_pdl(gather_sum_bf16_in16_kernel, (unsigned)grid, (unsigned)threads, stream,
        reinterpret_cast<const uint4*>(in.data_ptr()), reinterpret_cast<uint4*>(out.data_ptr()), (int)wire_packs,
        (uint32_t)wire_bytes, reinterpret_cast<char*>(recv_base), reinterpret_cast<char*>(flag_base),
        reinterpret_cast<char*>(send_base), reinterpret_cast<uint32_t*>(ctrl), (long long)slot_bytes,
        reinterpret_cast<uint32_t*>(epoch), reinterpret_cast<uint32_t*>(stage_ctr),
        reinterpret_cast<uint32_t*>(tail_ctr), reinterpret_cast<uint32_t*>(poison), (uint32_t)spin_limit, (int)world,
        (int)rank, (int)slots, (int)flag_stride, (int)n_hca);
}
