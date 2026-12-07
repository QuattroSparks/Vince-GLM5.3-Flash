// GLM-5.3-Flash's EXL3 routed experts on CUDA: the grouped trellis GEMV and the Hadamard rotations around it.
//
// Format (see exl3.py, after ExLlamaV3, MIT, Copyright (c) 2025 Turboderp): a 16x16 tile is 32 little-endian
// 32-bit words; lane L of a warp decodes the tile's values 8L..8L+7 from words L-1 and L, and those eight values
// are exactly the B fragments of two mma.m16n8k16 (columns 0-7 and 8-15 of the tile), so a tile goes from memory
// to the tensor cores without a shuffle or a layout change.
//
// Every output depends only on its own row: the rows of a window share an mma tile but mma keeps rows
// independent, the K range of every warp and split is fixed by the shape, and warps and splits are summed in a
// fixed order (shared memory, then the epilogue kernels), never with atomics.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdlib.h>
#include <cuda_bf16.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

namespace {

static bool exl3_pdl_enabled() {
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
template <typename Kernel, typename... Args>
static void launch_pdl(Kernel k, dim3 grid, unsigned threads, size_t smem, cudaStream_t stream, Args... args) {
    if (exl3_pdl_enabled()) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(threads);
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, args...));
    } else {
        k<<<grid, threads, smem, stream>>>(args...);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}


constexpr float HAD_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)

// Two values of the "mcg" codebook from two 16-bit states, as a half2 (first state in .x).
__device__ __forceinline__ uint32_t mcg2(uint32_t s0, uint32_t s1) {
    uint32_t x0 = s0 * 0xCBAC1FEDu;
    uint32_t x1 = s1 * 0xCBAC1FEDu;
    x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint32_t lo = __byte_perm(x0, x1, 0x5410);
    uint32_t hi = __byte_perm(x0, x1, 0x7632);
    half2 r = __hadd2(*reinterpret_cast<half2*>(&lo), *reinterpret_cast<half2*>(&hi));
    return *reinterpret_cast<uint32_t*>(&r);
}

// This lane's eight values of a 4-bit tile (word = tile[lane]) as the B fragments of its two n8 halves.
__device__ __forceinline__ void decode_tile(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t p = __shfl_sync(0xffffffffu, w, (lane + 31) & 31);
    uint32_t s = __funnelshift_r(w, p, 20);
    b0[0] = mcg2((s >> 8) & 0xffffu, (s >> 4) & 0xffffu);
    b0[1] = mcg2(s & 0xffffu, w >> 16);
    b1[0] = mcg2((w >> 12) & 0xffffu, (w >> 8) & 0xffffu);
    b1[1] = mcg2((w >> 4) & 0xffffu, w & 0xffffu);
}

// decode_tile's values with fewer integer instructions (the prompt kernels): the byte-aligned 16-bit states taken
// with one PRMT each and w >> 4 shared by two states. The same states, so the same bits.
__device__ __forceinline__ void decode_tile_p(uint32_t w, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    const uint32_t p = __shfl_sync(0xffffffffu, w, (lane + 31) & 31);
    const uint32_t s = __funnelshift_r(w, p, 20);
    const uint32_t t = w >> 4;
    b0[0] = mcg2(__byte_perm(s, 0u, 0x4421), (s >> 4) & 0xffffu);          // (s >> 8) & 0xffff, (s >> 4) & 0xffff
    b0[1] = mcg2(s & 0xffffu, w >> 16);
    b1[0] = mcg2(__byte_perm(t, 0u, 0x4421), __byte_perm(w, 0u, 0x4421));   // (w >> 12) & 0xffff, (w >> 8) & 0xffff
    b1[1] = mcg2(__byte_perm(t, 0u, 0x4410), w & 0xffffu);                  // (w >> 4) & 0xffff, w & 0xffff
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t load_pair(const half* x, bool ok) {
    return ok ? *reinterpret_cast<const uint32_t*>(x) : 0u;
}

// 16 bytes of trellis words, read once a window (no L1 allocation); asm volatile keeps it where it stands relative
// to the (volatile) mma, so the ring depth is what the code says (patches/0580 of jayleaton/glm53-tensorfold-spark).
__device__ __forceinline__ uint4 ldg_nc_v4(const uint32_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// Grid (item, n block, mat * SK + split) -> Z[mat][split][pair][n]; warps sum fixed k ranges, added in warp order.
// SEQ (prompt chunks): grid (.., .., mat); one program runs the SK splits in turn and writes Z[mat][0][pair][n] =
// ((0 + split 0) + split 1) + ..., the epilogue's own sum, so an SK = 1 epilogue gives the same bits without the
// SK fp32 partials' round trip through memory.
template <int NT, int W, bool NFIRST, bool PF, bool SEQ>
__global__ void __launch_bounds__(W * 32) grouped_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const uint32_t* __restrict__ T0,
    const uint32_t* __restrict__ T1, const int* __restrict__ items, const int* __restrict__ counts,
    const int* __restrict__ members, float* __restrict__ Z, int K, int N, int P, int SK, int E) {
    // NFIRST: the n blocks of an item are adjacent in launch order, so they read its rows while L2 holds them
    const int item = NFIRST ? blockIdx.y : blockIdx.x;
    const int nblock = NFIRST ? blockIdx.x : blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (e >= E) return;                                  // the shared expert (id E) is not EXL3
    const int mat = SEQ ? blockIdx.z : blockIdx.z / SK;
    const half* X = mat ? X1 : X0;
    const uint32_t* T = mat ? T1 : T0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;

    __shared__ int rows_sh[16];
    if (threadIdx.x < 16) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int r0 = rows_sh[g], r1 = rows_sh[g + 8];
    const half* x0 = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
    const half* x1 = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;

    const int per_split = KT / SK, per_warp = per_split / W;
    const int nt0 = nblock * NT;
    constexpr int OUT = 16 * NT * 16 / (W * 32);        // the sums a thread writes (SEQ keeps them in registers)
    float tot[OUT];
    __shared__ float red[W][16][NT * 16];
    for (int si = 0; si < (SEQ ? SK : 1); ++si) {
    const int split = SEQ ? si : blockIdx.z % SK;
    const int kt0 = split * per_split + warp * per_warp;
    const uint32_t* tile = T + (((size_t)e * KT + kt0) * NTILES + nt0) * 32 + lane;

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    if (PF) {
        // the next k step's words and A fragments load while this one decodes and multiplies (the same mma order)
        uint32_t words[NT], a[4];
#pragma unroll
        for (int i = 0; i < NT; ++i) words[i] = __ldg(tile + i * 32);
        {
            const int k = kt0 * 16;
            a[0] = load_pair(x0 + k, r0 >= 0); a[1] = load_pair(x1 + k, r1 >= 0);
            a[2] = load_pair(x0 + k + 8, r0 >= 0); a[3] = load_pair(x1 + k + 8, r1 >= 0);
        }
        for (int kt = kt0; kt < kt0 + per_warp; ++kt) {
            uint32_t nw[NT], na[4];
            const bool more = kt + 1 < kt0 + per_warp;
            if (more) {
                const uint32_t* next = tile + (size_t)NTILES * 32;
#pragma unroll
                for (int i = 0; i < NT; ++i) nw[i] = __ldg(next + i * 32);
                const int k = (kt + 1) * 16;
                na[0] = load_pair(x0 + k, r0 >= 0); na[1] = load_pair(x1 + k, r1 >= 0);
                na[2] = load_pair(x0 + k + 8, r0 >= 0); na[3] = load_pair(x1 + k + 8, r1 >= 0);
            }
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                uint32_t b0[2], b1[2];
                decode_tile(words[i], lane, b0, b1);
                mma16816(acc[i][0], a, b0);
                mma16816(acc[i][1], a, b1);
            }
            if (more) {
#pragma unroll
                for (int i = 0; i < NT; ++i) words[i] = nw[i];
#pragma unroll
                for (int c = 0; c < 4; ++c) a[c] = na[c];
            }
            tile += (size_t)NTILES * 32;
        }
    } else {
        for (int kt = kt0; kt < kt0 + per_warp; ++kt) {
            uint32_t words[NT];
#pragma unroll
            for (int i = 0; i < NT; ++i) words[i] = __ldg(tile + i * 32);
            const int k = kt * 16;
            uint32_t a[4] = {load_pair(x0 + k, r0 >= 0), load_pair(x1 + k, r1 >= 0),
                             load_pair(x0 + k + 8, r0 >= 0), load_pair(x1 + k + 8, r1 >= 0)};
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                uint32_t b0[2], b1[2];
                decode_tile(words[i], lane, b0, b1);
                mma16816(acc[i][0], a, b0);
                mma16816(acc[i][1], a, b1);
            }
            tile += (size_t)NTILES * 32;
        }
    }

    // warps' partial sums through shared memory, added in warp order
    if (SEQ && si > 0) __syncthreads();                // the previous split's sums are read
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col] = acc[i][h][0];
            red[warp][g][col + 1] = acc[i][h][1];
            red[warp][g + 8][col] = acc[i][h][2];
            red[warp][g + 8][col + 1] = acc[i][h][3];
        }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < OUT; ++j) {
        const int idx = threadIdx.x + j * W * 32;
        const int row = idx / (NT * 16), col = idx % (NT * 16);
        const int r = rows_sh[row];
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        if (SEQ) {
            tot[j] = si == 0 ? 0.f + s : tot[j] + s;
        } else if (r >= 0) {
            Z[(((size_t)mat * SK + split) * P + r) * N + nt0 * 16 + col] = s;
        }
    }
    }  // splits
    if (SEQ) {
#pragma unroll
        for (int j = 0; j < OUT; ++j) {
            const int idx = threadIdx.x + j * W * 32;
            const int row = idx / (NT * 16), col = idx % (NT * 16);
            const int r = rows_sh[row];
            if (r >= 0) Z[((size_t)mat * P + r) * N + nt0 * 16 + col] = tot[j];
        }
    }
}

// Fast Walsh-Hadamard transform of 128 values held 4 per lane (lane L: values 4L..4L+3), natural order, fixed
// butterfly order: strides 1, 2 in registers, 4..64 across lanes.
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}

// fwht128 with each cross-lane butterfly as one FFMA fmaf(+-1, v, o): exact +-1*v, same single rounding as fwht128
// (after Mia / K12 exl3p 0078).
__device__ __forceinline__ void fwht128f(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
        const float sg = (lane & m) ? -1.f : 1.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = fmaf(sg, v[j], o);
        }
    }
}

// Program (member row, 128-block of K, matrix): Xh[mat][row][block] = fp16((x[row] * suh[mat][e]) @ H) for the
// gate and up projections of every routed slot (row, slot) with slot < slots - 1 (the last slot is the shared
// expert). One warp per program. ROWS (prompt chunks of a layer whose experts all share one suh for gate and up):
// program (row, block) writes Xh[row][block] from suh0 = that vector, the same arithmetic as every pair's input of
// that row, so each pair's fp16 input has the same bits, computed once a row instead of 2 x top_k times.
template <bool ROWS>
__global__ void rot_in_kernel(const __nv_bfloat16* x, int x_stride, const int* pick,
                              const half* __restrict__ suh0, const half* __restrict__ suh1, half* __restrict__ out0,
                              half* __restrict__ out1, int K, int slots) {
    pdl_wait();
    pdl_launch();
    const int p = blockIdx.x, blk = blockIdx.y, mat = blockIdx.z;
    int row, e;
    if (ROWS) {
        row = p;
        e = 0;
    } else {
        row = p / slots;
        const int slot = p % slots;
        if (slot == slots - 1) return;
        e = pick[row * slots + slot];
    }
    const int lane = threadIdx.x;
    const half* suh = (mat ? suh1 : suh0) + (size_t)e * K + blk * 128 + 4 * lane;
    const __nv_bfloat16* xr = x + (size_t)row * x_stride + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(suh[j]);
    fwht128(v, lane);
    half* o = (mat ? out1 : out0) + (size_t)p * K + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// Vectorized rot_rows: W warps per CTA (W=1 for small decode windows, W=4 for prompt chunks), 8-byte uint2 loads/stores,
// fwht128f; exact same arithmetic and bits as rot_in_kernel<true>.
template <int W>
__global__ void rot_rows_vec_kernel(const __nv_bfloat16* x, int x_stride,
                                    const half* __restrict__ suh, half* __restrict__ out, int K) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int off = (blockIdx.y * W + warp) * 128 + 4 * lane;
    if (off >= K) return;
    const uint2 sw = __ldg(reinterpret_cast<const uint2*>(suh + off));
    pdl_wait();
    pdl_launch();
    const uint2 xw = *reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + off);
    const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(&xw.x);
    const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(&xw.y);
    const half2 s01 = *reinterpret_cast<const half2*>(&sw.x);
    const half2 s23 = *reinterpret_cast<const half2*>(&sw.y);
    float v[4];
    v[0] = __low2float(x01) * __low2float(s01);
    v[1] = __high2float(x01) * __high2float(s01);
    v[2] = __low2float(x23) * __low2float(s23);
    v[3] = __high2float(x23) * __high2float(s23);
    fwht128f(v, lane);
    const half2 o01 = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
    const half2 o23 = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&o01);
    packed.y = *reinterpret_cast<const uint32_t*>(&o23);
    *reinterpret_cast<uint2*>(out + (size_t)row * K + off) = packed;
}

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Program (member row, 128-block of the rank's intermediate width): gate and up outputs summed over the splits in
// order, rotated, scaled by svh; GLM's limited SwiGLU with the grouped kernels' bf16 roundings; then the down
// projection's input rotation: Xd[row][block] = fp16((act * suh_d[e]) @ H).
__global__ void gateup_epilogue_kernel(const float* Z, const int* pick,
                                       const half* __restrict__ svh_g, const half* __restrict__ svh_u,
                                       const half* __restrict__ suh_d, half* __restrict__ xd, int P, int N, int SK,
                                       int slots, float limit) {
    pdl_wait();
    pdl_launch();
    const int p = blockIdx.x, blk = blockIdx.y;
    const int row = p / slots, slot = p % slots;
    if (slot == slots - 1) return;
    const int lane = threadIdx.x;
    const int e = pick[row * slots + slot];
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sg = 0.f, su = 0.f;
        for (int s = 0; s < SK; ++s) {
            sg += Z[((size_t)(0 * SK + s) * P + p) * N + n + j];
            su += Z[((size_t)(1 * SK + s) * P + p) * N + n + j];
        }
        gv[j] = sg;
        uv[j] = su;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float gg = fminf(bf16r(gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j])), limit);
        float uu = fminf(fmaxf(bf16r(uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j])), -limit), limit);
        float act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        v[j] = act * __half2float(suh_d[(size_t)e * N + n + j]);
    }
    fwht128(v, lane);
    half* o = xd + (size_t)p * N + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// Program (member row, 128-block of the model width): the down projection's output summed over the splits in
// order, rotated and scaled by svh: Y[row][slot][:] (fp32, this rank's share of the expert's output).
__global__ void down_epilogue_kernel(const float* Z, const int* pick,
                                     const half* __restrict__ svh_d, float* __restrict__ y, int P, int D, int SK,
                                     int slots) {
    pdl_wait();
    pdl_launch();
    const int p = blockIdx.x, blk = blockIdx.y;
    const int row = p / slots, slot = p % slots;
    if (slot == slots - 1) return;
    const int lane = threadIdx.x;
    const int e = pick[row * slots + slot];
    const int n = blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float s = 0.f;
        for (int k = 0; k < SK; ++k) s += Z[((size_t)k * P + p) * D + n + j];
        v[j] = s;
    }
    fwht128(v, lane);
    float* o = y + (size_t)p * D + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(svh_d[(size_t)e * D + n + j]);
}

// ---- decode windows: grouped_kernel's arithmetic with its epilogues fused -------------------------------------
// Every mma chain, warp sum and split sum is grouped_kernel's (non-SEQ, register prefetch of the next k step): a
// warp runs k tiles kt0 .. kt0 + STEPS - 1 of its split in order from zero, the warps are added in warp order, the
// splits in split order from 0. What changes:
// FUSE 1 (the down projection, SK = 1): the block's 128 columns are one Hadamard block, so it applies
//   down_epilogue_kernel's arithmetic to its own sums and writes Y, no Z round trip, no epilogue launch;
// FUSE 2 (gate and up): each block still writes its Z partial; the last of the 2 * SK blocks of an (item, n block)
//   to finish (an atomic count, reset for the next launch) runs gateup_epilogue_kernel's arithmetic on the item's
//   rows and 128 columns, reading the partials in split order: the same sums whichever block finishes last.
// XROW: X holds one row a token (rot_rows, a layer whose experts share one suh), pair p reads row p / slots.
// LD (TF_GLM_EXL3_LOADS; data movement only, every chain and sum as above, so the same bits):
//   0: 32-bit __ldg of word `lane` of each tile, one k step ahead, after the count -> item -> members round trips;
//   1: adapted from jayleaton/glm53-tensorfold-spark patches/0580 (exl3_ld.cu ld_kernel, LD_NC; Apache-2.0,
//      Copyright 2026 Jay Leaton). Changes: in our dec_kernel (its items / counts plan, fused epilogues and XROW
//      inputs kept), PD fixed at compile time, no probes / PDL. The count and the item are read together and the
//      first PD k steps' trellis words are issued before the member rows reach shared memory; the words come as
//      ld.global.nc.L1::no_allocate.v4 (lane l: bytes 16 l .. of each 512 B of a step, NT / 4 loads a lane), PD
//      steps in flight, through a 1 KB staging area in the warp's own slice of `red` (two __syncwarp a step), read
//      back as word `lane` of each tile.
template <int NT, int W, int STEPS, int FUSE, bool XROW, int LD = 0, int PD = 1, int SWZ = 0>
__global__ void __launch_bounds__(W * 32) dec_kernel(
    const half* X0, const half* X1, const uint32_t* __restrict__ T0,
    const uint32_t* __restrict__ T1, const int* __restrict__ items, const int* __restrict__ counts,
    const int* __restrict__ members, float* Z, int K, int N, int P, int SK, int E, int slots,
    const half* __restrict__ sv0, const half* __restrict__ sv1, const half* __restrict__ su2, void* __restrict__ out,
    float limit, int* done) {
    static_assert(FUSE == 0 || NT * 16 == 128, "a fused epilogue needs one 128-column Hadamard block a program");
    static_assert(LD == 0 || (NT % 4 == 0 && PD >= 1 && STEPS % PD == 0), "LD 1: NT a multiple of 4, PD | STEPS");
    int item = blockIdx.x, nblock = blockIdx.y, zz = blockIdx.z;
    if constexpr (SWZ != 0) {                            // launch order only: the blocks of one k slice run together
        const unsigned lid = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
        nblock = (int)(lid % gridDim.y);
        const unsigned r = lid / gridDim.y;
        if (SWZ == 1) { item = (int)(r % gridDim.x); zz = (int)(r / gridDim.x); }
        else { zz = (int)(r % gridDim.z); item = (int)(r / gridDim.z); }
    }
    int e, first, cnt;
    if constexpr (LD == 0) {
        if (item >= counts[0]) return;
        e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    } else {                                             // one round trip: items holds a row for every block
        const int total = counts[0];
        e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
        if (item >= total) return;
    }
    if (e >= E) return;                                  // the shared expert (id E) is not EXL3
    const int mat = zz / SK, split = zz % SK;
    const half* X = mat ? X1 : X0;
    const uint32_t* T = mat ? T1 : T0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;

    __shared__ int rows_sh[16];
    __shared__ __align__(16) float red[W][16][NT * 16];
    constexpr int NV = NT / 4;                           // LD 1: 16-byte loads a lane a k step
    uint4 rv[LD == 1 ? PD : 1][LD == 1 ? NV : 1];
    const uint32_t* tbase = T + (((size_t)e * KT + split * (KT / SK) + warp * STEPS) * NTILES + nblock * NT) * 32;
    const size_t kstep = (size_t)NTILES * 32;            // words from one k tile to the next
    if constexpr (LD == 1) {
#pragma unroll
        for (int d = 0; d < PD; ++d)
#pragma unroll
            for (int v = 0; v < NV; ++v) rv[d][v] = ldg_nc_v4(tbase + d * kstep + 128 * v + 4 * lane);
    }
    if (threadIdx.x < 16) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    pdl_wait();
    pdl_launch();
    const int r0 = rows_sh[g], r1 = rows_sh[g + 8];
    const int xr0 = r0 < 0 ? 0 : (XROW ? r0 / slots : r0), xr1 = r1 < 0 ? 0 : (XROW ? r1 / slots : r1);
    const half* x0 = X + (size_t)xr0 * K + 2 * t;
    const half* x1 = X + (size_t)xr1 * K + 2 * t;
    const int nt0 = nblock * NT;
    const int kt0 = split * (KT / SK) + warp * STEPS;
    const uint32_t* tile = T + (((size_t)e * KT + kt0) * NTILES + nt0) * 32 + lane;

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    if constexpr (LD == 1) {
        uint32_t ra[PD][4];
#pragma unroll
        for (int d = 0; d < PD; ++d) {
            const int k = (kt0 + d) * 16;
            ra[d][0] = load_pair(x0 + k, r0 >= 0); ra[d][1] = load_pair(x1 + k, r1 >= 0);
            ra[d][2] = load_pair(x0 + k + 8, r0 >= 0); ra[d][3] = load_pair(x1 + k + 8, r1 >= 0);
        }
        uint32_t* stage = reinterpret_cast<uint32_t*>(&red[warp][0][0]);
        for (int kb = 0; kb < STEPS; kb += PD) {
#pragma unroll
            for (int d = 0; d < PD; ++d) {
                const int s = kb + d;
                const bool more = s + PD < STEPS;
                uint32_t a[4], words[NT];
#pragma unroll
                for (int c = 0; c < 4; ++c) a[c] = ra[d][c];
                __syncwarp();                            // every lane has read the previous step back
#pragma unroll
                for (int v = 0; v < NV; ++v) *reinterpret_cast<uint4*>(stage + 128 * v + 4 * lane) = rv[d][v];
                if (more) {                              // the slot's registers are free again
#pragma unroll
                    for (int v = 0; v < NV; ++v)
                        rv[d][v] = ldg_nc_v4(tbase + (size_t)(s + PD) * kstep + 128 * v + 4 * lane);
                    const int k = (kt0 + s + PD) * 16;
                    ra[d][0] = load_pair(x0 + k, r0 >= 0); ra[d][1] = load_pair(x1 + k, r1 >= 0);
                    ra[d][2] = load_pair(x0 + k + 8, r0 >= 0); ra[d][3] = load_pair(x1 + k + 8, r1 >= 0);
                }
                __syncwarp();
#pragma unroll
                for (int i = 0; i < NT; ++i) words[i] = stage[i * 32 + lane];
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    uint32_t b0[2], b1[2];
                    decode_tile(words[i], lane, b0, b1);
                    mma16816(acc[i][0], a, b0);
                    mma16816(acc[i][1], a, b1);
                }
            }
        }
        __syncwarp();                                    // the staging area becomes red[warp] below
    } else {
    // grouped_kernel's PF loop as it is (a runtime loop: unrolling it measured slower)
    uint32_t words[NT], a[4];
#pragma unroll
    for (int i = 0; i < NT; ++i) words[i] = __ldg(tile + i * 32);
    {
        const int k = kt0 * 16;
        a[0] = load_pair(x0 + k, r0 >= 0); a[1] = load_pair(x1 + k, r1 >= 0);
        a[2] = load_pair(x0 + k + 8, r0 >= 0); a[3] = load_pair(x1 + k + 8, r1 >= 0);
    }
    for (int kt = kt0; kt < kt0 + STEPS; ++kt) {
        uint32_t nw[NT], na[4];
        const bool more = kt + 1 < kt0 + STEPS;
        if (more) {
            const uint32_t* next = tile + (size_t)NTILES * 32;
#pragma unroll
            for (int i = 0; i < NT; ++i) nw[i] = __ldg(next + i * 32);
            const int k = (kt + 1) * 16;
            na[0] = load_pair(x0 + k, r0 >= 0); na[1] = load_pair(x1 + k, r1 >= 0);
            na[2] = load_pair(x0 + k + 8, r0 >= 0); na[3] = load_pair(x1 + k + 8, r1 >= 0);
        }
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            uint32_t b0[2], b1[2];
            decode_tile(words[i], lane, b0, b1);
            mma16816(acc[i][0], a, b0);
            mma16816(acc[i][1], a, b1);
        }
        if (more) {
#pragma unroll
            for (int i = 0; i < NT; ++i) words[i] = nw[i];
#pragma unroll
            for (int c = 0; c < 4; ++c) a[c] = na[c];
        }
        tile += (size_t)NTILES * 32;
    }
    }

#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col] = acc[i][h][0];
            red[warp][g][col + 1] = acc[i][h][1];
            red[warp][g + 8][col] = acc[i][h][2];
            red[warp][g + 8][col + 1] = acc[i][h][3];
        }
    __syncthreads();

    if constexpr (FUSE == 1) {
        // down_epilogue_kernel on this block's sums: v = 0 + (the warps' sums in warp order), rotated, times svh
        const half* svh_d = sv0;
        float* y = reinterpret_cast<float*>(out);
        for (int i = warp; i < cnt; i += W) {
            const int p = rows_sh[i];
            const int n = nt0 * 16 + 4 * lane;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = red[0][i][4 * lane + j];
#pragma unroll
                for (int w = 1; w < W; ++w) s += red[w][i][4 * lane + j];
                float z = 0.f;
                z += s;
                v[j] = z;
            }
            fwht128f(v, lane);
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh_d + (size_t)e * N + n));
            const half2 s01 = *reinterpret_cast<const half2*>(&sv.x), s23 = *reinterpret_cast<const half2*>(&sv.y);
            *reinterpret_cast<float4*>(y + (size_t)p * N + n) = make_float4(
                v[0] * HAD_SCALE * __low2float(s01), v[1] * HAD_SCALE * __high2float(s01),
                v[2] * HAD_SCALE * __low2float(s23), v[3] * HAD_SCALE * __high2float(s23));
        }
        return;
    } else {
        constexpr int OUT = 16 * NT * 16 / (W * 32);
#pragma unroll
        for (int j = 0; j < OUT; ++j) {
            const int idx = threadIdx.x + j * W * 32;
            const int row = idx / (NT * 16), col = idx % (NT * 16);
            const int r = rows_sh[row];
            float s = red[0][row][col];
#pragma unroll
            for (int w = 1; w < W; ++w) s += red[w][row][col];
            if (r >= 0) Z[(((size_t)mat * SK + split) * P + r) * N + nt0 * 16 + col] = s;
        }
        if constexpr (FUSE == 2) {
            __shared__ int last;
            __threadfence();                               // this block's partials before its count
            __syncthreads();
            if (threadIdx.x == 0) {
                int* c = done + (size_t)item * gridDim.y + nblock;
                last = atomicAdd(c, 1) == 2 * SK - 1;
                if (last) *c = 0;                          // the next launch starts from zero
            }
            __syncthreads();
            if (!last) return;
            __threadfence();                               // every block's partials are visible from here
            const half* svh_g = sv0;
            const half* svh_u = sv1;
            const half* suh_d = su2;
            half* xd = reinterpret_cast<half*>(out);
            for (int i = warp; i < cnt; i += W) {
                const int p = rows_sh[i];
                const int n = nt0 * 16 + 4 * lane;
                float gv[4], uv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float sg = 0.f, su = 0.f;
                    for (int s = 0; s < SK; ++s) {
                        sg += __ldcg(Z + ((size_t)(0 * SK + s) * P + p) * N + n + j);
                        su += __ldcg(Z + ((size_t)(1 * SK + s) * P + p) * N + n + j);
                    }
                    gv[j] = sg;
                    uv[j] = su;
                }
                fwht128(gv, lane);
                fwht128(uv, lane);
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float gg = fminf(bf16r(gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j])), limit);
                    float uu = fminf(fmaxf(bf16r(uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j])),
                                           -limit), limit);
                    float act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
                    v[j] = act * __half2float(suh_d[(size_t)e * N + n + j]);
                }
                fwht128(v, lane);
                half* o = xd + (size_t)p * N + n;
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
            }
        }
    }
}

// ---- prompt chunks: Y^T = W^T X^T --------------------------------------------------------------------------------
// A decoded trellis tile is, reordered, an m16n8k16 A fragment of W^T (lane (g, t): a0 = b0[0], a1 = b1[0],
// a2 = b0[1], a3 = b1[1]), so each warp decodes its own tiles straight into registers and every decoded fragment
// feeds the whole pass's member rows (up to 64 tokens, the prefill plan's item) as B fragments from shared memory.
// Each output is one fp32 chain of mma over ascending k tiles (no split K, no partials in memory), so a row's bits
// depend on its own values only (any chunking gives the same prompt state), though they are not the decode
// kernel's (which sums split and warp partials). The epilogues are gateup/down_epilogue_kernel's formulas.
constexpr int PBK = 32;              // k values a shared-memory stage (2 k tiles)
constexpr int PKT = PBK / 16;
constexpr int PXS = PBK + 8;         // stage row stride in halves (+16 B: ldmatrix rows on distinct banks)

__device__ __forceinline__ uint32_t lds32(uint32_t a) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(a));
    return v;
}
__device__ __forceinline__ void cp_async16s(uint32_t dst, const void* src, int n) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm_x4s(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2s(uint32_t (&r)[2], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(a));
}

// mcg2 with (x & 0x8FFF8FFF) ^ 0x3B603B60 as one LOP3 on a mask register (after Mia / K12 exl3p 0078); same bits.
__device__ __forceinline__ uint32_t mcg2_p(uint32_t s0, uint32_t s1) {
    const uint32_t m = 0x8FFF8FFFu;
    uint32_t x0, x1;
    asm("lop3.b32 %0, %1, %2, 0x3B603B60, 0x6a;\n" : "=r"(x0) : "r"(s0 * 0xCBAC1FEDu), "r"(m));
    asm("lop3.b32 %0, %1, %2, 0x3B603B60, 0x6a;\n" : "=r"(x1) : "r"(s1 * 0xCBAC1FEDu), "r"(m));
    const uint32_t lo = __byte_perm(x0, x1, 0x5410), hi = __byte_perm(x0, x1, 0x7632);
    const half2 r = __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// 4-bit tile A fragment from lane word w and (lane - 1) word p, in A order {b0[0], b1[0], b0[1], b1[1]} (exl3p 0078).
__device__ __forceinline__ void decode_a8(uint32_t w, uint32_t p, uint32_t (&a)[4]) {
    const uint32_t s = __funnelshift_r(w, p, 20), t = w >> 4;
    a[0] = mcg2_p(__byte_perm(s, 0u, 0x4421), (s >> 4) & 0xffffu);
    a[1] = mcg2_p(__byte_perm(t, 0u, 0x4421), __byte_perm(w, 0u, 0x4421));
    a[2] = mcg2_p(s & 0xffffu, w >> 16);
    a[3] = mcg2_p(__byte_perm(t, 0u, 0x4410), w & 0xffffu);
}

constexpr int PWORDS = 16 * PKT * 32;          // a stage's trellis words (16 m tiles x PKT k tiles x 32)
constexpr int GU_ES = 128 + 4, DN_ES = 256 + 4;

template <int MATS, int PM, int NW, bool SHX = false>
struct PromptCfg {
    static constexpr int MT = 16 / NW, NB = PM / 8, T = NW * 32;
    static constexpr int XM = SHX ? 1 : MATS;               // member-row copies a stage holds
    static constexpr int PS = XM == 1 ? 4 : 3;              // 4 stages at shared rows/down, 3 at separate gate/up
    static constexpr size_t STAGE_HALVES = (size_t)XM * PM * PXS + 2 * PWORDS;
    static constexpr uint32_t STAGE_BYTES = (uint32_t)(STAGE_HALVES * 2);
};

template <int PM, int XM = 2, int PS = (XM == 1 ? 4 : 3)>
constexpr size_t prompt_smem() {
    const size_t st = (size_t)PS * (XM * PM * PXS + 2 * PWORDS) * 2;
    const size_t ep = (size_t)2 * (PM / 2) * GU_ES * 4;
    const size_t dn = (size_t)(PM / 2) * DN_ES * 4;
    return st > ep ? (st > dn ? st : dn) : (ep > dn ? ep : dn);
}

// Which (matrix, m tile) warp-tile q (0..15) of block cb is.
template <int MATS>
__device__ __forceinline__ void prompt_tile(int q, int cb, int& mat, int& nt) {
    mat = MATS == 2 ? q >> 3 : 0;
    nt = MATS == 2 ? cb * 8 + (q & 7) : cb * 16 + q;
}

// Per-thread cp.async addresses computed once per item (after Mia / K12 exl3p 0078).
template <int MATS, int PM, int NW, bool SHX, int NBA>
struct PromptTLoads {
    using C = PromptCfg<MATS, PM, NW, SHX>;
    static constexpr int XPIECES = C::XM * PM * (PBK / 8), XPT = (XPIECES + C::T - 1) / C::T;
    static constexpr int WPIECES = 16 * PKT * 8, WPT = (WPIECES + C::T - 1) / C::T;
    const half* xs[XPT];
    uint32_t xd[XPT];
    int xn[XPT];
    bool xon[XPT];
    const uint32_t* ws[WPT];
    uint32_t wd[WPT];
    bool won[WPT];
    size_t wstep;

    __device__ __forceinline__ void init(const half* X0, const half* X1, const uint32_t* T0_e, const uint32_t* T1_e,
                                         const int* rows_sh, int K, int NTILES, int cb, uint32_t sbase) {
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int idx = (int)threadIdx.x + j * C::T;
            const bool in = idx < XPIECES;
            const int m = idx / (PM * (PBK / 8)), rem = idx % (PM * (PBK / 8)), i = rem / (PBK / 8),
                      part = rem % (PBK / 8);
            const int r = in ? rows_sh[i] : -1;
            xs[j] = (m ? X1 : X0) + (size_t)(r < 0 ? 0 : r) * K + part * 8;
            xn[j] = r >= 0 ? 16 : 0;
            xon[j] = in && i < NBA * 8;
            xd[j] = sbase + (uint32_t)(((m * PM + i) * PXS + part * 8) * 2);
        }
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int idx = (int)threadIdx.x + j * C::T;
            won[j] = idx < WPIECES;
            const int q = won[j] ? idx / (PKT * 8) : 0, kk = (idx / 8) % PKT, part = idx % 8;
            int wm, nt;
            prompt_tile<MATS>(q, cb, wm, nt);
            ws[j] = (wm ? T1_e : T0_e) + ((size_t)kk * NTILES + nt) * 32 + part * 4;
            wd[j] = sbase + (uint32_t)(C::XM * PM * PXS * 2 + ((q * PKT + kk) * 32 + part * 4) * 4);
        }
        wstep = (size_t)PKT * NTILES * 32;
    }

    __device__ __forceinline__ void issue(int c, uint32_t off) const {
#pragma unroll
        for (int j = 0; j < XPT; ++j)
            if (xon[j]) cp_async16s(xd[j] + off, xs[j] + (size_t)c * PBK, xn[j]);
#pragma unroll
        for (int j = 0; j < WPT; ++j)
            if (won[j]) cp_async16s(wd[j] + off, ws[j] + (size_t)c * wstep, 16);
    }
};

// Main loop compiled for NBA 8-member column blocks, PS pipeline stages, double-buffered A fragments (exl3p 0078).
template <int MATS, int PM, int NW, bool SHX, int NBA>
__device__ __forceinline__ void prompt_mainloop(const half* __restrict__ X0, const half* __restrict__ X1,
                                                const uint32_t* __restrict__ T0, const uint32_t* __restrict__ T1,
                                                const int* rows_sh, int e, int K, int NTILES, int cb,
                                                unsigned char* smem, float (&acc)[16 / NW][NBA][4]) {
    using C = PromptCfg<MATS, PM, NW, SHX>;
    constexpr int PS = C::PS;
    constexpr uint32_t SB = C::STAGE_BYTES, TB = 32 * 4;
    static_assert(PS >= 3 && (size_t)PS * SB <= prompt_smem<PM, C::XM, PS>(), "stages fit shared buffer");
    static_assert(PKT % 2 == 0, "two A fragment sets require even PKT");
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mat, nt_unused;
    prompt_tile<MATS>(warp * C::MT, cb, mat, nt_unused);
    const int KT = K >> 4, chunks = K / PBK;
    const size_t e_off = (size_t)e * KT * NTILES * 32;
    const uint32_t* T0_e = T0 + e_off;
    const uint32_t* T1_e = T1 + e_off;
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);

#pragma unroll
    for (int i = 0; i < C::MT; ++i)
#pragma unroll
        for (int j = 0; j < NBA; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    PromptTLoads<MATS, PM, NW, SHX, NBA> ld;
    ld.init(X0, X1, T0_e, T1_e, rows_sh, K, NTILES, cb, sbase);
#pragma unroll
    for (int s = 0; s < PS - 1; ++s) {
        if (s < chunks) ld.issue(s, (uint32_t)(s * SB));
        cp_async_commit();
    }

    const uint32_t xlane =
        (uint32_t)((((SHX ? 0 : mat * PM) + (lane & 7) + ((lane >> 4) & 1) * 8) * PXS + ((lane >> 3) & 1) * 8) * 2);
    const uint32_t wwarp = (uint32_t)(C::XM * PM * PXS * 2 + warp * C::MT * PKT * TB);
    const uint32_t wo_prev = (uint32_t)(((lane + 31) & 31) * 4);
    const uint32_t wo_curr = (uint32_t)(lane * 4);
    auto decode = [&](uint32_t tile, uint32_t (&a)[4]) {
        const uint32_t p = lds32(tile + wo_prev);
        const uint32_t w = lds32(tile + wo_curr);
        decode_a8(w, p, a);
    };

    cp_async_wait<PS - 2>();
    __syncthreads();                                   // stage 0 landed
    uint32_t A[2][C::MT][4];
#pragma unroll
    for (int i = 0; i < C::MT; ++i) decode(sbase + wwarp + (uint32_t)(i * PKT * TB), A[0][i]);

    uint32_t sc = sbase, sn = sbase + SB;
    uint32_t fill = (uint32_t)((PS - 1) * SB);
    for (int c = 0; c < chunks; ++c) {
        cp_async_wait<PS - 3>();                       // stage c + 1 landed: its first k tile decodes during stage c
        __syncthreads();                               // all warps done with stage c - 1
        if (c + PS - 1 < chunks) ld.issue(c + PS - 1, fill);
        cp_async_commit();
        fill = fill + SB == (uint32_t)(PS * SB) ? 0u : fill + SB;
#pragma unroll
        for (int kk = 0; kk < PKT; ++kk) {
            const int cur = kk & 1, nxt = cur ^ 1;
            const uint32_t src = kk + 1 < PKT ? sc + (uint32_t)((kk + 1) * TB) : sn;
#pragma unroll
            for (int i = 0; i < C::MT; ++i) decode(src + wwarp + (uint32_t)(i * PKT * TB), A[nxt][i]);
            const uint32_t xk = sc + xlane + (uint32_t)(kk * 32);
#pragma unroll
            for (int jp = 0; jp < (NBA + 1) / 2; ++jp) {
                const uint32_t xa = xk + (uint32_t)(jp * 16 * PXS * 2);
                if (2 * jp + 1 < NBA) {
                    uint32_t r[4];
                    ldsm_x4s(r, xa);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
#pragma unroll
                    for (int i = 0; i < C::MT; ++i) {
                        mma16816(acc[i][2 * jp], A[cur][i], bl);
                        mma16816(acc[i][2 * jp + 1], A[cur][i], bh);
                    }
                } else {
                    uint32_t r[2];
                    ldsm_x2s(r, xa);
#pragma unroll
                    for (int i = 0; i < C::MT; ++i) mma16816(acc[i][2 * jp], A[cur][i], r);
                }
            }
        }
        sc = sn;
        sn = sn + SB == sbase + (uint32_t)(PS * SB) ? sbase : sn + SB;
    }
    cp_async_wait<0>();
    __syncthreads();                                   // the stages become the epilogue's rows
}

// acc (this warp's m tiles, members PM / 2 * hf .. + PM / 2 - 1 of NBA blocks) -> E[member - PM / 2 * hf][col] fp32.
template <int MT, int PM, int NBA>
__device__ __forceinline__ void prompt_spill(float* E, int ES, int col0, const float (&acc)[MT][NBA][4], int hf) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int q = 0; q < PM / 16; ++q) {
            const int nb = hf * (PM / 16) + q;
            if (nb < NBA) {
                const int tok = q * 8 + 2 * t, col = col0 + i * 16 + g;
                E[(size_t)tok * ES + col] = acc[i][nb][0];
                E[(size_t)(tok + 1) * ES + col] = acc[i][nb][1];
                E[(size_t)tok * ES + col + 8] = acc[i][nb][2];
                E[(size_t)(tok + 1) * ES + col + 8] = acc[i][nb][3];
            }
        }
}

// The launch order of a prompt plan's items (ORDER): the items of experts that take one item (their weights come
// from DRAM, few mma) and of experts that take several (their passes run together and share the weights through L2:
// mostly mma) merged evenly, each list in plan order, so DRAM and the tensor cores stay busy together instead of in
// turns. Only which block runs which item changes: every output keeps its bits. The shared expert's items (id E, the
// plan's last) are left out: order[slot] = item for slot < the routed items, -1 after. One block.
__global__ void __launch_bounds__(1024) prompt_order_kernel(const int* __restrict__ items,
                                                            const int* __restrict__ counts, int* __restrict__ order,
                                                            int cap, int E) {
    __shared__ int wsum[32];
    __shared__ int routed;
    const int all = min(counts[0], cap);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) routed = 0;
    __syncthreads();
    for (int i = tid; i < all; i += 1024)               // items are in expert order: the routed ones come first
        if (items[3 * i] < E && (i + 1 == all || items[3 * (i + 1)] >= E)) routed = i + 1;
    __syncthreads();
    const int n = routed;
    const int per = (n + 1023) / 1024;
    const int lo = min(n, tid * per), hi = min(n, lo + per);
    auto heavy = [&](int i) {
        const int e = items[3 * i];
        return (i > 0 && items[3 * (i - 1)] == e) || (i + 1 < n && items[3 * (i + 1)] == e);
    };
    int h = 0;
    for (int i = lo; i < hi; ++i) h += heavy(i);
    int v = h;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
    }
    if (lane == 31) wsum[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = wsum[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += u;
        }
        wsum[lane] = w;
    }
    __syncthreads();
    const int nh = wsum[31], nl = n - nh;
    int rh = (warp ? wsum[warp - 1] : 0) + v - h;       // heavy items before lo
    for (int i = lo; i < hi; ++i) {
        if (heavy(i)) {                                // heavy rank r sits at (r + 1/2) / nh; lights before it: strictly
            const int r = rh++;
            const long long X = (2LL * r + 1) * nl;
            const int cl = X > nh ? (int)min((long long)nl, (X - nh + 2LL * nh - 1) / (2LL * nh)) : 0;
            order[r + cl] = i;
        } else {                                       // light rank l at (l + 1/2) / nl; heavies at or before it
            const int l = i - rh;
            const long long Y = (2LL * l + 1) * nh;
            const int ch = Y >= nl ? (int)min((long long)nh, (Y - nl) / (2LL * nl) + 1) : 0;
            order[l + ch] = i;
        }
    }
    for (int i = n + tid; i < all; i += 1024) order[i] = -1;
}

#define TF_EXL3_PROMPT_NBA64(cnt, CALL) \
    switch (((cnt) + 7) >> 3) {         \
        case 1: CALL(1); break;         \
        case 2: CALL(2); break;         \
        case 3: CALL(3); break;         \
        case 4: CALL(4); break;         \
        case 5: CALL(5); break;         \
        case 6: CALL(6); break;         \
        case 7: CALL(7); break;         \
        default: CALL(8); break;        \
    }

template <int PM, int NW, bool SHX, int NBA>
__device__ __forceinline__ void prompt_gateup_n(
    const half* __restrict__ Xg, const half* __restrict__ Xu, const uint32_t* __restrict__ Tg,
    const uint32_t* __restrict__ Tu, const half* __restrict__ svh_g, const half* __restrict__ svh_u,
    const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N, float limit,
    unsigned char* smem_raw, const int* rows_sh, const int* xrows_sh, int cb, int e, int cnt) {
    constexpr int MT = 16 / NW, PH = PM / 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[MT][NBA][4];
    prompt_mainloop<2, PM, NW, SHX, NBA>(Xg, Xu, Tg, Tu, SHX ? xrows_sh : rows_sh, e, K, N >> 4, cb, smem_raw, acc);
    float* Eg = reinterpret_cast<float*>(smem_raw);
    int mat, nt;
    prompt_tile<2>(warp * MT, cb, mat, nt);
    const int col0 = (nt - cb * 8) * 16;
    const int n = cb * 128 + 4 * lane;
    for (int hf = 0; hf < 2 && hf * PH < cnt; ++hf) {
        if (hf) __syncthreads();                             // the first half's rows are read
        prompt_spill<MT, PM, NBA>(Eg + (size_t)mat * PH * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < PH && hf * PH + i < cnt; i += NW) {
            const int p = rows_sh[hf * PH + i];
            float gv[4], uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gv[j] = Eg[(size_t)i * GU_ES + 4 * lane + j];
                uv[j] = Eg[(size_t)(PH + i) * GU_ES + 4 * lane + j];
            }
            fwht128f(gv, lane);
            fwht128f(uv, lane);
            const uint2 sg = __ldg(reinterpret_cast<const uint2*>(svh_g + (size_t)e * N + n));
            const uint2 su = __ldg(reinterpret_cast<const uint2*>(svh_u + (size_t)e * N + n));
            const uint2 sd = __ldg(reinterpret_cast<const uint2*>(suh_d + (size_t)e * N + n));
            const half2 sg01 = *reinterpret_cast<const half2*>(&sg.x), sg23 = *reinterpret_cast<const half2*>(&sg.y);
            const half2 su01 = *reinterpret_cast<const half2*>(&su.x), su23 = *reinterpret_cast<const half2*>(&su.y);
            const half2 sd01 = *reinterpret_cast<const half2*>(&sd.x), sd23 = *reinterpret_cast<const half2*>(&sd.y);
            const float sgf[4] = {__low2float(sg01), __high2float(sg01), __low2float(sg23), __high2float(sg23)};
            const float suf[4] = {__low2float(su01), __high2float(su01), __low2float(su23), __high2float(su23)};
            const float sdf[4] = {__low2float(sd01), __high2float(sd01), __low2float(sd23), __high2float(sd23)};
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = fminf(bf16r(gv[j] * HAD_SCALE * sgf[j]), limit);
                float uu = fminf(fmaxf(bf16r(uv[j] * HAD_SCALE * suf[j]), -limit), limit);
                float act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
                v[j] = act * sdf[j];
            }
            fwht128f(v, lane);
            const half2 o01 = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
            const half2 o23 = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
            uint2 packed;
            packed.x = *reinterpret_cast<const uint32_t*>(&o01);
            packed.y = *reinterpret_cast<const uint32_t*>(&o23);
            *reinterpret_cast<uint2*>(xd + (size_t)p * N + n) = packed;
        }
    }
}

// SHX: Xg = Xu = Xh [rows, K], one row a token (pair p reads row p / slots); otherwise Xg, Xu [pairs, K].
template <int PM, int NW, bool SHX>
__global__ void __launch_bounds__(NW * 32, 16 / NW) prompt_gateup_kernel(
    const half* __restrict__ Xg, const half* __restrict__ Xu, const uint32_t* __restrict__ Tg,
    const uint32_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
    const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u,
    const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N, int E, float limit, int slots,
    const int* __restrict__ order) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[PM];
    __shared__ int xrows_sh[SHX ? PM : 1];              // SHX: the members' token rows
    const int cb = blockIdx.x;
    if ((int)blockIdx.y >= counts[0]) return;
    const int item = order ? order[blockIdx.y] : blockIdx.y;
    if (item < 0) return;                                // ORDER leaves the shared expert's items out
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (e >= E) return;                                  // the shared expert
    if (threadIdx.x < PM) {
        const int p = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
        rows_sh[threadIdx.x] = p;
        if (SHX) xrows_sh[threadIdx.x] = p < 0 ? -1 : p / slots;
    }
    __syncthreads();
    if constexpr (PM == 64) {
#define CALL_GU(NBA_) prompt_gateup_n<64, NW, SHX, NBA_>(Xg, Xu, Tg, Tu, svh_g, svh_u, suh_d, xd, K, N, limit, smem_raw, rows_sh, xrows_sh, cb, e, cnt)
        TF_EXL3_PROMPT_NBA64(cnt, CALL_GU)
#undef CALL_GU
    } else {
        prompt_gateup_n<PM, NW, SHX, PM / 8>(Xg, Xu, Tg, Tu, svh_g, svh_u, suh_d, xd, K, N, limit, smem_raw, rows_sh, xrows_sh, cb, e, cnt);
    }
}


// ---- Stage 2 Prefill: Zero-Shuffle P-Order EXL3 FP8 e4m3 MMA + Fused red.v4.f32 Combine ----

__device__ __forceinline__ uint32_t f16x4_to_e4m3x4(uint32_t h01, uint32_t h23) {
    uint16_t a, b;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(a) : "r"(h01));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b) : "r"(h23));
    return (uint32_t)a | ((uint32_t)b << 16);
}

__device__ __forceinline__ void decode_a8_e4m3(uint32_t w0, uint32_t p0, uint32_t w1, uint32_t p1, uint32_t (&f)[4]) {
    uint32_t a[4];
    decode_a8(w0, p0, a);
    f[0] = f16x4_to_e4m3x4(a[0], a[2]);
    f[1] = f16x4_to_e4m3x4(a[1], a[3]);
    decode_a8(w1, p1, a);
    f[2] = f16x4_to_e4m3x4(a[0], a[2]);
    f[3] = f16x4_to_e4m3x4(a[1], a[3]);
}

__device__ __forceinline__ void mma16832_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void red_add_v4_f32(float* addr, float a, float b, float c, float d) {
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

// Rotate each row x[row] * suh @ H, compute per-row absmax/448 scale, and pack P-order e4m3 bytes into out8[row, K].
__global__ void __launch_bounds__(256) rot_rows_fp8_kernel(
    const __nv_bfloat16* __restrict__ x, int x_stride, const half* __restrict__ suh,
    uint8_t* __restrict__ out8, float* __restrict__ scales, int K) {
    __shared__ float sh_v[4096];
    __shared__ float wmax[8];
    const int row = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int nblk = K >> 7;
    float amax = 0.f;
    for (int blk = warp; blk < nblk; blk += 8) {
        const int off = blk * 128 + 4 * lane;
        const uint2 xw = *reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + off);
        const uint2 sw = __ldg(reinterpret_cast<const uint2*>(suh + off));
        const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162*>(&xw.x);
        const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162*>(&xw.y);
        const half2 s01 = *reinterpret_cast<const half2*>(&sw.x);
        const half2 s23 = *reinterpret_cast<const half2*>(&sw.y);
        float v[4];
        v[0] = __low2float(x01) * __low2float(s01);
        v[1] = __high2float(x01) * __high2float(s01);
        v[2] = __low2float(x23) * __low2float(s23);
        v[3] = __high2float(x23) * __high2float(s23);
        fwht128f(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float val = v[j] * HAD_SCALE;
            sh_v[off + j] = val;
            amax = fmaxf(amax, fabsf(val));
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (lane == 0) wmax[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? wmax[lane] : 0.f;
#pragma unroll
        for (int o = 4; o; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (lane == 0) {
            const float sc = fmaxf(t / 448.0f, 1e-12f);
            scales[row] = sc;
            wmax[0] = 1.0f / sc;
        }
    }
    __syncthreads();
    const float inv = wmax[0];
    const int base = lane & ~3, t = lane & 3;
    for (int blk = warp; blk < nblk; blk += 8) {
        const int off = blk * 128 + 4 * lane;
        const float4 vf = *reinterpret_cast<const float4*>(sh_v + off);
        const half2 h01 = __floats2half2_rn(vf.x * inv, vf.y * inv);
        const half2 h23 = __floats2half2_rn(vf.z * inv, vf.w * inv);
        const uint32_t mine = f16x4_to_e4m3x4(*reinterpret_cast<const uint32_t*>(&h01),
                                              *reinterpret_cast<const uint32_t*>(&h23));
        const uint32_t u0 = __shfl_sync(0xffffffffu, mine, base + (t >> 1));
        const uint32_t u1 = __shfl_sync(0xffffffffu, mine, base + (t >> 1) + 2);
        const uint32_t out32 = (t & 1) ? __byte_perm(u0, u1, 0x7632) : __byte_perm(u0, u1, 0x5410);
        *reinterpret_cast<uint32_t*>(out8 + (size_t)row * K + off) = out32;
    }
}

constexpr int FP8_PBK = 64, FP8_PXS = 80, FP8_PKT = 4;

template <int MATS, int PM, int NW, bool SHX, int NT_BLK>
struct PromptCfgFP8 {
    static constexpr int MT = NT_BLK / NW, T = NW * 32;
    static constexpr int XM = SHX ? 1 : MATS;
    static constexpr int PS = 3;
    static constexpr int PWORDS_F = NT_BLK * FP8_PKT * 32;
    static constexpr uint32_t STAGE_BYTES = (uint32_t)((size_t)XM * PM * FP8_PXS + (size_t)PWORDS_F * 4);
};

template <int PM, int XM, int NT_BLK>
constexpr size_t prompt_smem_fp8() {
    const size_t st = (size_t)3 * ((size_t)XM * PM * FP8_PXS + (size_t)NT_BLK * FP8_PKT * 32 * 4);
    const size_t ep = (size_t)2 * (PM / 2) * GU_ES * 4;
    const size_t dn = (size_t)(PM / 2) * DN_ES * 4;
    return st > ep ? (st > dn ? st : dn) : (ep > dn ? ep : dn);
}

template <int MATS, int PM, int NW, bool SHX, int NBA, int NT_BLK>
struct PromptTLoadsFP8 {
    using C = PromptCfgFP8<MATS, PM, NW, SHX, NT_BLK>;
    static constexpr int XPIECES = C::XM * PM * (FP8_PBK / 16), XPT = (XPIECES + C::T - 1) / C::T;
    static constexpr int WPIECES = NT_BLK * FP8_PKT * 8, WPT = (WPIECES + C::T - 1) / C::T;
    const uint8_t* xs[XPT];
    uint32_t xd[XPT];
    int xn[XPT];
    bool xon[XPT];
    const uint32_t* ws[WPT];
    uint32_t wd[WPT];
    bool won[WPT];
    size_t wstep;

    __device__ __forceinline__ void init(const uint8_t* X0, const uint8_t* X1, const uint32_t* T0_e,
                                         const uint32_t* T1_e, const int* rows_sh, int K, int NTILES, int cb,
                                         uint32_t sbase) {
#pragma unroll
        for (int j = 0; j < XPT; ++j) {
            const int idx = (int)threadIdx.x + j * C::T;
            const bool in = idx < XPIECES;
            const int m = idx / (PM * (FP8_PBK / 16)), rem = idx % (PM * (FP8_PBK / 16)),
                      i = rem / (FP8_PBK / 16), part = rem % (FP8_PBK / 16);
            const int r = in ? rows_sh[i] : -1;
            xs[j] = (m ? X1 : X0) + (size_t)(r < 0 ? 0 : r) * K + part * 16;
            xn[j] = r >= 0 ? 16 : 0;
            xon[j] = in && i < NBA * 8;
            xd[j] = sbase + (uint32_t)((m * PM + i) * FP8_PXS + part * 16);
        }
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int idx = (int)threadIdx.x + j * C::T;
            won[j] = idx < WPIECES;
            const int q = won[j] ? idx / (FP8_PKT * 8) : 0, kk = (idx / 8) % FP8_PKT, part = idx % 8;
            int wm = 0, nt = 0;
            if constexpr (MATS == 2) {
                wm = q >> 3;
                nt = cb * 8 + (q & 7);
            } else {
                wm = 0;
                nt = cb * NT_BLK + q;
            }
            ws[j] = (wm ? T1_e : T0_e) + ((size_t)kk * NTILES + nt) * 32 + part * 4;
            wd[j] = sbase + (uint32_t)(C::XM * PM * FP8_PXS + ((q * FP8_PKT + kk) * 32 + part * 4) * 4);
        }
        wstep = (size_t)FP8_PKT * NTILES * 32;
    }

    __device__ __forceinline__ void issue(int c, uint32_t off) const {
#pragma unroll
        for (int j = 0; j < XPT; ++j)
            if (xon[j]) cp_async16s(xd[j] + off, xs[j] + (size_t)c * FP8_PBK, xn[j]);
#pragma unroll
        for (int j = 0; j < WPT; ++j)
            if (won[j]) cp_async16s(wd[j] + off, ws[j] + (size_t)c * wstep, 16);
    }
};

template <int MATS, int PM, int NW, bool SHX, int NBA, int NT_BLK>
__device__ __forceinline__ void prompt_mainloop_fp8(const uint8_t* __restrict__ X0, const uint8_t* __restrict__ X1,
                                                    const uint32_t* __restrict__ T0, const uint32_t* __restrict__ T1,
                                                    const int* rows_sh, int e, int K, int NTILES, int cb,
                                                    unsigned char* smem, float (&acc)[NT_BLK / NW][NBA][4]) {
    using C = PromptCfgFP8<MATS, PM, NW, SHX, NT_BLK>;
    constexpr int PS = C::PS;
    constexpr uint32_t SB = C::STAGE_BYTES, TB = 32 * 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mat = (MATS == 2) ? ((warp * C::MT) >> 3) : 0;
    const int KT = K >> 4, chunks = K / FP8_PBK;
    const size_t e_off = (size_t)e * KT * NTILES * 32;
    const uint32_t* T0_e = T0 + e_off;
    const uint32_t* T1_e = T1 + e_off;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

    PromptTLoadsFP8<MATS, PM, NW, SHX, NBA, NT_BLK> ld;
    ld.init(X0, X1, T0_e, T1_e, rows_sh, K, NTILES, cb, sbase);
#pragma unroll
    for (int st = 0; st < PS - 1; ++st) {
        if (st < chunks) ld.issue(st, (uint32_t)st * SB);
        cp_async_commit();
    }

#pragma unroll
    for (int i = 0; i < C::MT; ++i)
#pragma unroll
        for (int j = 0; j < NBA; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    const uint32_t xlane = (uint32_t)(((SHX ? 0 : mat * PM) + (lane & 7) + ((lane >> 4) & 1) * 8) * FP8_PXS
                                      + ((lane >> 3) & 1) * 16);
    const uint32_t wwarp = (uint32_t)(C::XM * PM * FP8_PXS + warp * C::MT * FP8_PKT * TB);
    const uint32_t wo_prev = (uint32_t)(((lane + 31) & 31) * 4);
    const uint32_t wo_curr = (uint32_t)(lane * 4);
    auto decode_f = [&](uint32_t tile0, uint32_t (&f)[4]) {
        const uint32_t tile1 = tile0 + TB;
        decode_a8_e4m3(lds32(tile0 + wo_curr), lds32(tile0 + wo_prev),
                       lds32(tile1 + wo_curr), lds32(tile1 + wo_prev), f);
    };

    cp_async_wait<PS - 2>();
    __syncthreads();
    uint32_t A[2][C::MT][4];
#pragma unroll
    for (int i = 0; i < C::MT; ++i) decode_f(sbase + wwarp + (uint32_t)(i * FP8_PKT * TB), A[0][i]);

    uint32_t sc = sbase, sn = sbase + SB;
    uint32_t fill = (uint32_t)((PS - 1) * SB);
    for (int c = 0; c < chunks; ++c) {
        cp_async_wait<PS - 3>();                       // stage c + 1 landed: its first k tile decodes during stage c
        __syncthreads();                               // all warps done reading stage c - 1 before overwriting fill
        if (c + PS - 1 < chunks) ld.issue(c + PS - 1, fill);
        cp_async_commit();
        fill = (fill + SB == (uint32_t)(PS * SB)) ? 0u : (fill + SB);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int cur = kk & 1, nxt = cur ^ 1;
            const uint32_t src = (kk == 0) ? (sc + (uint32_t)(2 * TB)) : sn;
            if (kk == 0 || c + 1 < chunks) {
#pragma unroll
                for (int i = 0; i < C::MT; ++i) decode_f(src + wwarp + (uint32_t)(i * FP8_PKT * TB), A[nxt][i]);
            }
            const uint32_t xk = sc + xlane + (uint32_t)(kk * 32);
#pragma unroll
            for (int jp = 0; jp < (NBA + 1) / 2; ++jp) {
                const uint32_t xa = xk + (uint32_t)(jp * 16 * FP8_PXS);
                if (2 * jp + 1 < NBA) {
                    uint32_t r[4];
                    ldsm_x4s(r, xa);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
#pragma unroll
                    for (int i = 0; i < C::MT; ++i) {
                        mma16832_e4m3(acc[i][2 * jp], A[cur][i], bl);
                        mma16832_e4m3(acc[i][2 * jp + 1], A[cur][i], bh);
                    }
                } else {
                    uint32_t r[2];
                    ldsm_x2s(r, xa);
#pragma unroll
                    for (int i = 0; i < C::MT; ++i) mma16832_e4m3(acc[i][2 * jp], A[cur][i], r);
                }
            }
        }
        sc = sn;
        sn = (sn + SB == sbase + (uint32_t)(PS * SB)) ? sbase : (sn + SB);
    }
    cp_async_wait<0>();
    __syncthreads();
}

// Running-scale FP8 down mainloop: full NT_BLK=16 (MT=2, 256 cols/CTA), ZERO bacc registers!
// Multiplies acc by ratio_sh[blk][row] = s[blk]/s[blk+1] after each 128-K block; epilogue scales by s[nblk-1].
template <int PM, int NW, int NBA>
__device__ __forceinline__ void prompt_mainloop_fp8_rs(const uint8_t* __restrict__ Xd8,
                                                       const uint32_t* __restrict__ Td,
                                                       const int* rows_sh, const float (&ratio_sh)[7][PM],
                                                       int e, int K, int NTILES, int cb,
                                                       unsigned char* smem, float (&acc)[16 / NW][NBA][4]) {
    using C = PromptCfgFP8<1, PM, NW, false, 16>;
    constexpr int PS = C::PS;
    constexpr uint32_t SB = C::STAGE_BYTES, TB = 32 * 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = lane & 3;
    const int KT = K >> 4, chunks = K / FP8_PBK;
    const size_t e_off = (size_t)e * KT * NTILES * 32;
    const uint32_t* Td_e = Td + e_off;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

    PromptTLoadsFP8<1, PM, NW, false, NBA, 16> ld;
    ld.init(Xd8, Xd8, Td_e, Td_e, rows_sh, K, NTILES, cb, sbase);
#pragma unroll
    for (int st = 0; st < PS - 1; ++st) {
        if (st < chunks) ld.issue(st, (uint32_t)st * SB);
        cp_async_commit();
    }

#pragma unroll
    for (int i = 0; i < C::MT; ++i)
#pragma unroll
        for (int j = 0; j < NBA; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    const uint32_t xlane = (uint32_t)(((lane & 7) + ((lane >> 4) & 1) * 8) * FP8_PXS + ((lane >> 3) & 1) * 16);
    const uint32_t wwarp = (uint32_t)(PM * FP8_PXS + warp * C::MT * FP8_PKT * TB);
    const uint32_t wo_prev = (uint32_t)(((lane + 31) & 31) * 4);
    const uint32_t wo_curr = (uint32_t)(lane * 4);
    auto decode_f = [&](uint32_t tile0, uint32_t (&f)[4]) {
        const uint32_t tile1 = tile0 + TB;
        decode_a8_e4m3(lds32(tile0 + wo_curr), lds32(tile0 + wo_prev),
                       lds32(tile1 + wo_curr), lds32(tile1 + wo_prev), f);
    };

    cp_async_wait<PS - 2>();
    __syncthreads();
    uint32_t A[2][C::MT][4];
#pragma unroll
    for (int i = 0; i < C::MT; ++i) decode_f(sbase + wwarp + (uint32_t)(i * FP8_PKT * TB), A[0][i]);

    uint32_t sc = sbase, sn = sbase + SB;
    uint32_t fill = (uint32_t)((PS - 1) * SB);
    for (int c = 0; c < chunks; ++c) {
        cp_async_wait<PS - 3>();                       // stage c + 1 landed: its first k tile decodes during stage c
        __syncthreads();                               // all warps done reading stage c - 1 before overwriting fill
        if (c + PS - 1 < chunks) ld.issue(c + PS - 1, fill);
        cp_async_commit();
        fill = (fill + SB == (uint32_t)(PS * SB)) ? 0u : (fill + SB);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int cur = kk & 1, nxt = cur ^ 1;
            const uint32_t src = (kk == 0) ? (sc + (uint32_t)(2 * TB)) : sn;
            if (kk == 0 || c + 1 < chunks) {
#pragma unroll
                for (int i = 0; i < C::MT; ++i) decode_f(src + wwarp + (uint32_t)(i * FP8_PKT * TB), A[nxt][i]);
            }
            const uint32_t xk = sc + xlane + (uint32_t)(kk * 32);
#pragma unroll
            for (int jp = 0; jp < (NBA + 1) / 2; ++jp) {
                const uint32_t xa = xk + (uint32_t)(jp * 16 * FP8_PXS);
                if (2 * jp + 1 < NBA) {
                    uint32_t r[4];
                    ldsm_x4s(r, xa);
                    const uint32_t bl[2] = {r[0], r[1]}, bh[2] = {r[2], r[3]};
#pragma unroll
                    for (int i = 0; i < C::MT; ++i) {
                        mma16832_e4m3(acc[i][2 * jp], A[cur][i], bl);
                        mma16832_e4m3(acc[i][2 * jp + 1], A[cur][i], bh);
                    }
                } else {
                    uint32_t r[2];
                    ldsm_x2s(r, xa);
#pragma unroll
                    for (int i = 0; i < C::MT; ++i) mma16832_e4m3(acc[i][2 * jp], A[cur][i], r);
                }
            }
        }
        if ((c & 1) == 1 && c + 1 < chunks) {
            const int blk = c >> 1;
#pragma unroll
            for (int j = 0; j < NBA; ++j) {
                const float r0 = ratio_sh[blk][j * 8 + 2 * t];
                const float r1 = ratio_sh[blk][j * 8 + 2 * t + 1];
#pragma unroll
                for (int i = 0; i < C::MT; ++i) {
                    acc[i][j][0] *= r0;
                    acc[i][j][1] *= r1;
                    acc[i][j][2] *= r0;
                    acc[i][j][3] *= r1;
                }
            }
        }
        sc = sn;
        sn = (sn + SB == sbase + (uint32_t)(PS * SB)) ? sbase : (sn + SB);
    }
    cp_async_wait<0>();
    __syncthreads();
}

template <int PM, int NW, bool OUT_FP8, int NBA>
__device__ __forceinline__ void prompt_gateup_fp8_n(
    const uint8_t* __restrict__ Xh8, const float* __restrict__ xh_sc, const uint32_t* __restrict__ Tg,
    const uint32_t* __restrict__ Tu, const half* __restrict__ svh_g, const half* __restrict__ svh_u,
    const half* __restrict__ suh_d, void* __restrict__ xd_out, float* __restrict__ xd_sc,
    int K, int N, float limit, unsigned char* smem_raw, const int* rows_sh, const int* xrows_sh,
    int cb, int e, int cnt) {
    constexpr int MT = 16 / NW, PH = PM / 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = lane & ~3, t = lane & 3;
    float acc[MT][NBA][4];
    prompt_mainloop_fp8<2, PM, NW, true, NBA, 16>(Xh8, Xh8, Tg, Tu, xrows_sh, e, K, N >> 4, cb, smem_raw, acc);
    float* Eg = reinterpret_cast<float*>(smem_raw);
    float* Eu = Eg + PH * GU_ES;
    const int mat = (warp * MT) >> 3;
    const int col0 = ((warp * MT) & 7) * 16;
    for (int hf = 0; hf < 2 && hf * PH < cnt; ++hf) {
        if (hf) __syncthreads();
        prompt_spill<MT, PM, NBA>(mat ? Eu : Eg, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < PH && hf * PH + i < cnt; i += NW) {
            const int p = rows_sh[hf * PH + i];
            const int r = xrows_sh[hf * PH + i];
            const float sc_row = __ldg(xh_sc + r);
            const int n = cb * 128 + 4 * lane;
            float gv[4], uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gv[j] = Eg[(size_t)i * GU_ES + 4 * lane + j] * sc_row;
                uv[j] = Eu[(size_t)i * GU_ES + 4 * lane + j] * sc_row;
            }
            fwht128f(gv, lane);
            fwht128f(uv, lane);
            const uint2 sg = __ldg(reinterpret_cast<const uint2*>(svh_g + (size_t)e * N + n));
            const uint2 su = __ldg(reinterpret_cast<const uint2*>(svh_u + (size_t)e * N + n));
            const uint2 sd = __ldg(reinterpret_cast<const uint2*>(suh_d + (size_t)e * N + n));
            const half2 sg01 = *reinterpret_cast<const half2*>(&sg.x), sg23 = *reinterpret_cast<const half2*>(&sg.y);
            const half2 su01 = *reinterpret_cast<const half2*>(&su.x), su23 = *reinterpret_cast<const half2*>(&su.y);
            const half2 sd01 = *reinterpret_cast<const half2*>(&sd.x), sd23 = *reinterpret_cast<const half2*>(&sd.y);
            const float sgf[4] = {__low2float(sg01), __high2float(sg01), __low2float(sg23), __high2float(sg23)};
            const float suf[4] = {__low2float(su01), __high2float(su01), __low2float(su23), __high2float(su23)};
            const float sdf[4] = {__low2float(sd01), __high2float(sd01), __low2float(sd23), __high2float(sd23)};
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = fminf(bf16r(gv[j] * HAD_SCALE * sgf[j]), limit);
                float uu = fminf(fmaxf(bf16r(uv[j] * HAD_SCALE * suf[j]), -limit), limit);
                float act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
                v[j] = act * sdf[j];
            }
            fwht128f(v, lane);
            if constexpr (OUT_FP8) {
                float amax = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) { v[j] *= HAD_SCALE; amax = fmaxf(amax, fabsf(v[j])); }
#pragma unroll
                for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                const float sc_d = fmaxf(amax / 448.0f, 1e-8f);
                if (lane == 0) xd_sc[(size_t)p * (N >> 7) + cb] = sc_d;
                const float inv_d = 1.0f / sc_d;
                const half2 h01 = __floats2half2_rn(v[0] * inv_d, v[1] * inv_d);
                const half2 h23 = __floats2half2_rn(v[2] * inv_d, v[3] * inv_d);
                const uint32_t mine = f16x4_to_e4m3x4(*reinterpret_cast<const uint32_t*>(&h01),
                                                      *reinterpret_cast<const uint32_t*>(&h23));
                const uint32_t u0 = __shfl_sync(0xffffffffu, mine, base + (t >> 1));
                const uint32_t u1 = __shfl_sync(0xffffffffu, mine, base + (t >> 1) + 2);
                const uint32_t out32 = (t & 1) ? __byte_perm(u0, u1, 0x7632) : __byte_perm(u0, u1, 0x5410);
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(xd_out) + (size_t)p * N + n) = out32;
            } else {
                const half2 o01 = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
                const half2 o23 = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
                uint2 packed;
                packed.x = *reinterpret_cast<const uint32_t*>(&o01);
                packed.y = *reinterpret_cast<const uint32_t*>(&o23);
                *reinterpret_cast<uint2*>(reinterpret_cast<half*>(xd_out) + (size_t)p * N + n) = packed;
            }
        }
    }
}

template <int PM, int NW, bool OUT_FP8>
__global__ void __launch_bounds__(NW * 32, 16 / NW) prompt_gateup_fp8_kernel(
    const uint8_t* __restrict__ Xh8, const float* __restrict__ xh_sc, const uint32_t* __restrict__ Tg,
    const uint32_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
    const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u,
    const half* __restrict__ suh_d, void* __restrict__ xd_out, float* __restrict__ xd_sc, int K, int N, int E,
    float limit, int slots, const int* __restrict__ order) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[PM];
    __shared__ int xrows_sh[PM];
    const int cb = blockIdx.x;
    if ((int)blockIdx.y >= counts[0]) return;
    const int item = order ? order[blockIdx.y] : blockIdx.y;
    if (item < 0) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (e >= E) return;
    if (threadIdx.x < PM) {
        const int p = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
        rows_sh[threadIdx.x] = p;
        xrows_sh[threadIdx.x] = p < 0 ? -1 : p / slots;
    }
    __syncthreads();
    if constexpr (PM == 64) {
#define CALL_GU8(NBA_) prompt_gateup_fp8_n<64, NW, OUT_FP8, NBA_>(Xh8, xh_sc, Tg, Tu, svh_g, svh_u, suh_d, xd_out, xd_sc, K, N, limit, smem_raw, rows_sh, xrows_sh, cb, e, cnt)
        TF_EXL3_PROMPT_NBA64(cnt, CALL_GU8)
#undef CALL_GU8
    } else {
        prompt_gateup_fp8_n<PM, NW, OUT_FP8, PM / 8>(Xh8, xh_sc, Tg, Tu, svh_g, svh_u, suh_d, xd_out, xd_sc, K, N, limit, smem_raw, rows_sh, xrows_sh, cb, e, cnt);
    }
}

template <int PM, int NW, bool Y16, bool FUSE_COMB, int NBA>
__device__ __forceinline__ void prompt_down_fp8_n(
    const uint8_t* __restrict__ Xd8, const uint32_t* __restrict__ Td, const half* __restrict__ svh_d,
    void* __restrict__ yv, const float* __restrict__ wts, int slots, int K, int D, unsigned char* smem_raw,
    const int* rows_sh, const float (&ratio_sh)[7][PM], const float (&last_sc_sh)[PM], int cb, int e, int cnt) {
    float* y = reinterpret_cast<float*>(yv);
    constexpr int MT = 16 / NW, PH = PM / 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[MT][NBA][4];
    prompt_mainloop_fp8_rs<PM, NW, NBA>(Xd8, Td, rows_sh, ratio_sh, e, K, D >> 4, cb, smem_raw, acc);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    for (int hf = 0; hf < 2 && hf * PH < cnt; ++hf) {
        if (hf) __syncthreads();
        prompt_spill<MT, PM, NBA>(Ed, DN_ES, warp * MT * 16, acc, hf);
        __syncthreads();
        for (int i = warp; i < PH && hf * PH + i < cnt; i += NW) {
            const int p = rows_sh[hf * PH + i];
            const float hsc = HAD_SCALE * last_sc_sh[hf * PH + i];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int n = cb * 256 + blk * 128 + 4 * lane;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = Ed[(size_t)i * DN_ES + blk * 128 + 4 * lane + j];
                fwht128f(v, lane);
                const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n));
                const half2 s01 = *reinterpret_cast<const half2*>(&sv.x), s23 = *reinterpret_cast<const half2*>(&sv.y);
                const float4 o = make_float4(v[0] * hsc * __low2float(s01), v[1] * hsc * __high2float(s01),
                                             v[2] * hsc * __low2float(s23), v[3] * hsc * __high2float(s23));
                if constexpr (FUSE_COMB) {
                    const float w = __ldg(wts + p);
                    const int r = p / slots;
                    red_add_v4_f32(y + (size_t)r * D + n, o.x * w, o.y * w, o.z * w, o.w * w);
                } else if constexpr (Y16) {
                    const __nv_bfloat162 a01 = __floats2bfloat162_rn(o.x, o.y), a23 = __floats2bfloat162_rn(o.z, o.w);
                    uint2 packed;
                    packed.x = *reinterpret_cast<const uint32_t*>(&a01);
                    packed.y = *reinterpret_cast<const uint32_t*>(&a23);
                    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(yv) + (size_t)p * D + n) = packed;
                } else {
                    *reinterpret_cast<float4*>(y + (size_t)p * D + n) = o;
                }
            }
        }
    }
}

template <int PM, int NW, bool Y16, bool FUSE_COMB>
__global__ void __launch_bounds__(NW * 32, 16 / NW) prompt_down_fp8_kernel(
    const uint8_t* __restrict__ Xd8, const float* __restrict__ xd_sc, const uint32_t* __restrict__ Td,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    const half* __restrict__ svh_d, void* __restrict__ yv, const float* __restrict__ wts, int slots, int K, int D,
    int E, const int* __restrict__ order) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[PM];
    __shared__ float ratio_sh[7][PM];
    __shared__ float last_sc_sh[PM];
    // When FUSE_COMB=true, grid is (max_items, D/256) so each cb (6.3 MB of sy) stays 100% resident in L2!
    const int cb = FUSE_COMB ? (int)blockIdx.y : (int)blockIdx.x;
    const int ib = FUSE_COMB ? (int)blockIdx.x : (int)blockIdx.y;
    if (ib >= counts[0]) return;
    const int item = order ? order[ib] : ib;
    if (item < 0) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (e >= E) return;
    const int nblk = K >> 7;
    if (threadIdx.x < PM) {
        const int p = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
        rows_sh[threadIdx.x] = p;
        float s_prev = 1.f;
        for (int b = 0; b < nblk; ++b) {
            const float sb = (p >= 0) ? xd_sc[(size_t)p * nblk + b] : 1.f;
            if (b > 0) ratio_sh[b - 1][threadIdx.x] = s_prev / sb;
            s_prev = sb;
        }
        last_sc_sh[threadIdx.x] = (p >= 0) ? s_prev : 0.f;
    }
    __syncthreads();
    if constexpr (PM == 64) {
#define CALL_DN8(NBA_) prompt_down_fp8_n<64, NW, Y16, FUSE_COMB, NBA_>(Xd8, Td, svh_d, yv, wts, slots, K, D, smem_raw, rows_sh, ratio_sh, last_sc_sh, cb, e, cnt)
        TF_EXL3_PROMPT_NBA64(cnt, CALL_DN8)
#undef CALL_DN8
    } else {
        prompt_down_fp8_n<PM, NW, Y16, FUSE_COMB, PM / 8>(Xd8, Td, svh_d, yv, wts, slots, K, D, smem_raw, rows_sh, ratio_sh, last_sc_sh, cb, e, cnt);
    }
}

template <int PM, int NW, bool Y16, bool FUSE_COMB, int NBA>
__device__ __forceinline__ void prompt_down_n(
    const half* __restrict__ Xd, const uint32_t* __restrict__ Td, const half* __restrict__ svh_d,
    void* __restrict__ yv, const float* __restrict__ wts, int slots, int K, int D, unsigned char* smem_raw,
    const int* rows_sh, int cb, int e, int cnt) {
    float* y = reinterpret_cast<float*>(yv);
    constexpr int MT = 16 / NW, PH = PM / 2;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[MT][NBA][4];
    prompt_mainloop<1, PM, NW, false, NBA>(Xd, Xd, Td, Td, rows_sh, e, K, D >> 4, cb, smem_raw, acc);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    for (int hf = 0; hf < 2 && hf * PH < cnt; ++hf) {
        if (hf) __syncthreads();
        prompt_spill<MT, PM, NBA>(Ed, DN_ES, warp * MT * 16, acc, hf);
        __syncthreads();
        for (int i = warp; i < PH && hf * PH + i < cnt; i += NW) {
            const int p = rows_sh[hf * PH + i];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int n = cb * 256 + blk * 128 + 4 * lane;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = Ed[(size_t)i * DN_ES + blk * 128 + 4 * lane + j];
                fwht128f(v, lane);
                const uint2 sv = __ldg(reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n));
                const half2 s01 = *reinterpret_cast<const half2*>(&sv.x), s23 = *reinterpret_cast<const half2*>(&sv.y);
                const float4 o = make_float4(v[0] * HAD_SCALE * __low2float(s01), v[1] * HAD_SCALE * __high2float(s01),
                                             v[2] * HAD_SCALE * __low2float(s23), v[3] * HAD_SCALE * __high2float(s23));
                if constexpr (FUSE_COMB) {
                    const float w = __ldg(wts + p);
                    const int r = p / slots;
                    red_add_v4_f32(y + (size_t)r * D + n, o.x * w, o.y * w, o.z * w, o.w * w);
                } else if constexpr (Y16) {
                    const __nv_bfloat162 a01 = __floats2bfloat162_rn(o.x, o.y), a23 = __floats2bfloat162_rn(o.z, o.w);
                    uint2 packed;
                    packed.x = *reinterpret_cast<const uint32_t*>(&a01);
                    packed.y = *reinterpret_cast<const uint32_t*>(&a23);
                    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(yv) + (size_t)p * D + n) = packed;
                } else {
                    *reinterpret_cast<float4*>(y + (size_t)p * D + n) = o;
                }
            }
        }
    }
}

// Y16 (prefill work, TF_GLM_PF_EY16, lossy, opt-in): each routed pair's output rounded to bf16 (y as bf16 [P, D])
template <int PM, int NW, bool Y16 = false, bool FUSE_COMB = false>
__global__ void __launch_bounds__(NW * 32, 16 / NW) prompt_down_kernel(
    const half* __restrict__ Xd, const uint32_t* __restrict__ Td, const int* __restrict__ items,
    const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
    void* __restrict__ yv, const float* __restrict__ wts, int slots, int K, int D, int E,
    const int* __restrict__ order) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[PM];
    const int cb = FUSE_COMB ? (int)blockIdx.y : (int)blockIdx.x;
    const int ib = FUSE_COMB ? (int)blockIdx.x : (int)blockIdx.y;
    if (ib >= counts[0]) return;
    const int item = order ? order[ib] : ib;
    if (item < 0) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (e >= E) return;
    if (threadIdx.x < PM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    if constexpr (PM == 64) {
#define CALL_DN(NBA_) prompt_down_n<64, NW, Y16, FUSE_COMB, NBA_>(Xd, Td, svh_d, yv, wts, slots, K, D, smem_raw, rows_sh, cb, e, cnt)
        TF_EXL3_PROMPT_NBA64(cnt, CALL_DN)
#undef CALL_DN
    } else {
        prompt_down_n<PM, NW, Y16, FUSE_COMB, PM / 8>(Xd, Td, svh_d, yv, wts, slots, K, D, smem_raw, rows_sh, cb, e, cnt);
    }
}

}  // namespace

// Z [mats, SK, P, N] fp32 = X_mat[each item's pairs] @ W_q(T_mat[the item's expert]) over each split.
void exl3_grouped_cuda(const at::Tensor& X0, const at::Tensor& X1, const at::Tensor& T0, const at::Tensor& T1,
                       const at::Tensor& items, const at::Tensor& counts, const at::Tensor& members, at::Tensor& Z,
                       int64_t mats, int64_t K, int64_t N, int64_t P, int64_t SK, int64_t max_items, int64_t nt,
                       int64_t warps, int64_t E, bool nfirst, bool pf, bool seq) {
    TORCH_CHECK(K % (16 * SK * warps) == 0 && N % (16 * nt) == 0, "K and N must split evenly");
    TORCH_CHECK(!seq || nfirst, "SEQ runs with the prompt launch order");
    const unsigned zdim = (unsigned)(seq ? mats : mats * SK);
    dim3 grid = nfirst ? dim3((unsigned)(N / (16 * nt)), (unsigned)max_items, zdim)
                       : dim3((unsigned)max_items, (unsigned)(N / (16 * nt)), zdim);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto x0 = reinterpret_cast<const half*>(X0.data_ptr());
    auto x1 = reinterpret_cast<const half*>(X1.data_ptr());
    auto t0 = reinterpret_cast<const uint32_t*>(T0.data_ptr());
    auto t1 = reinterpret_cast<const uint32_t*>(T1.data_ptr());
#define LAUNCH(NT_, W_)                                                                                          \
    do {                                                                                                         \
        auto fn = seq ? (pf ? grouped_kernel<NT_, W_, true, true, true> : grouped_kernel<NT_, W_, true, false, true>) \
            : nfirst ? (pf ? grouped_kernel<NT_, W_, true, true, false> : grouped_kernel<NT_, W_, true, false, false>) \
                     : (pf ? grouped_kernel<NT_, W_, false, true, false> : grouped_kernel<NT_, W_, false, false, false>); \
        fn<<<grid, W_ * 32, 0, stream>>>(x0, x1, t0, t1, items.data_ptr<int>(), counts.data_ptr<int>(),          \
                                         members.data_ptr<int>(), Z.data_ptr<float>(), (int)K, (int)N, (int)P,   \
                                         (int)SK, (int)E);                                                       \
    } while (0)
    if (nt == 8 && warps == 4) LAUNCH(8, 4);
    else if (nt == 4 && warps == 4) LAUNCH(4, 4);
    else if (nt == 4 && warps == 8) LAUNCH(4, 8);
    else if (nt == 2 && warps == 4) LAUNCH(2, 4);
    else if (nt == 2 && warps == 8) LAUNCH(2, 8);
    else TORCH_CHECK(false, "unsupported tile setting");
#undef LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_rot_in_cuda(const at::Tensor& x, int64_t x_stride, const at::Tensor& pick, const at::Tensor& suh0,
                      const at::Tensor& suh1, at::Tensor& out0, at::Tensor& out1, int64_t rows, int64_t K,
                      int64_t slots) {
    dim3 grid((unsigned)(rows * slots), (unsigned)(K / 128), 2);
    launch_pdl(rot_in_kernel<false>, grid, 32, 0, at::cuda::getCurrentCUDAStream(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)x_stride, pick.data_ptr<int>(),
        reinterpret_cast<const half*>(suh0.data_ptr()), reinterpret_cast<const half*>(suh1.data_ptr()),
        reinterpret_cast<half*>(out0.data_ptr()), reinterpret_cast<half*>(out1.data_ptr()), (int)K, (int)slots);
}

// Xh [rows, K] fp16 = fp16((x[row] * suh) @ H) block by block, suh [K] fp16: rot_in's arithmetic once a row.
void exl3_rot_rows_cuda(const at::Tensor& x, int64_t x_stride, const at::Tensor& suh, at::Tensor& out, int64_t rows,
                        int64_t K) {
    auto stream = at::cuda::getCurrentCUDAStream();
    auto xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto s = reinterpret_cast<const half*>(suh.data_ptr());
    auto o = reinterpret_cast<half*>(out.data_ptr());
    const bool aligned = (x_stride % 4 == 0) && ((reinterpret_cast<uintptr_t>(xp) & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(s) & 7) == 0) && ((reinterpret_cast<uintptr_t>(o) & 7) == 0);
    if (aligned) {
        if (rows > 32 && K % 512 == 0) {
            launch_pdl(rot_rows_vec_kernel<4>, dim3((unsigned)rows, (unsigned)(K / 512), 1), 128, 0, stream,
                xp, (int)x_stride, s, o, (int)K);
        } else {
            launch_pdl(rot_rows_vec_kernel<1>, dim3((unsigned)rows, (unsigned)(K / 128), 1), 32, 0, stream,
                xp, (int)x_stride, s, o, (int)K);
        }
    } else {
        dim3 grid((unsigned)rows, (unsigned)(K / 128), 1);
        launch_pdl(rot_in_kernel<true>, grid, 32, 0, stream, xp, (int)x_stride, nullptr, s, s, o, o, (int)K, 1);
    }
}

void exl3_gateup_epilogue_cuda(const at::Tensor& Z, const at::Tensor& pick, const at::Tensor& svh_g,
                               const at::Tensor& svh_u, const at::Tensor& suh_d, at::Tensor& xd, int64_t rows,
                               int64_t P, int64_t N, int64_t SK, int64_t slots, double limit) {
    dim3 grid((unsigned)(rows * slots), (unsigned)(N / 128));
    launch_pdl(gateup_epilogue_kernel, grid, 32, 0, at::cuda::getCurrentCUDAStream(),
        Z.data_ptr<float>(), pick.data_ptr<int>(), reinterpret_cast<const half*>(svh_g.data_ptr()),
        reinterpret_cast<const half*>(svh_u.data_ptr()), reinterpret_cast<const half*>(suh_d.data_ptr()),
        reinterpret_cast<half*>(xd.data_ptr()), (int)P, (int)N, (int)SK, (int)slots, (float)limit);
}

void exl3_down_epilogue_cuda(const at::Tensor& Z, const at::Tensor& pick, const at::Tensor& svh_d, at::Tensor& y,
                             int64_t rows, int64_t P, int64_t D, int64_t SK, int64_t slots) {
    dim3 grid((unsigned)(rows * slots), (unsigned)(D / 128));
    launch_pdl(down_epilogue_kernel, grid, 32, 0, at::cuda::getCurrentCUDAStream(),
        Z.data_ptr<float>(), pick.data_ptr<int>(), reinterpret_cast<const half*>(svh_d.data_ptr()),
        y.data_ptr<float>(), (int)P, (int)D, (int)SK, (int)slots);
}

// Decode windows (items of up to 16 pairs): ``dec_kernel`` with NT 8, 4 warps and K / 64 k steps a warp: gate/up K
// 4096 in 4 splits (16 steps), down K = the rank's expert width in 1 (16 steps at two ranks' 1024; 8, 10 and 12 for
// the 512 / 640 / 768 of three and four ranks: the grouped kernel's chains at that width, so the same bits as
// TF_GLM_EXL3_DEC=0). fuse 0: Z as exl3_grouped_cuda; 1: Y (down); 2: Xd (gate/up; ``done`` holds max_items * N / 128
// zeroed ints). The 16-byte loads run PD steps ahead where PD divides the steps (10 steps: at most 2).
template <int STEPS>
static void dec_launch(const at::Tensor& X0, const at::Tensor& X1, const at::Tensor& T0, const at::Tensor& T1,
                       const at::Tensor& items, const at::Tensor& counts, const at::Tensor& members, at::Tensor& Z,
                       int64_t mats, int64_t K, int64_t N, int64_t P, int64_t SK, int64_t max_items, int64_t E,
                       int64_t slots, int64_t fuse, bool xrow, const at::Tensor& sv0, const at::Tensor& sv1,
                       const at::Tensor& su2, at::Tensor& out, double limit, at::Tensor& done, int64_t ld, int swz) {
    constexpr int NT = 8, W = 4;
    constexpr int PD4 = STEPS % 4 == 0 ? 4 : 2;
    dim3 grid((unsigned)max_items, (unsigned)(N / (16 * NT)), (unsigned)(mats * SK));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto h = [](const at::Tensor& t) { return reinterpret_cast<const half*>(t.data_ptr()); };
    auto w = [](const at::Tensor& t) { return reinterpret_cast<const uint32_t*>(t.data_ptr()); };
#define DEC1S(F_, XR_, LD_, PD_, SW_)                                                                             \
    launch_pdl(dec_kernel<NT, W, STEPS, F_, XR_, LD_, PD_, SW_>, grid, W * 32, 0, stream,                         \
        h(X0), h(X1), w(T0), w(T1), items.data_ptr<int>(), counts.data_ptr<int>(), members.data_ptr<int>(),       \
        Z.data_ptr<float>(), (int)K, (int)N, (int)P, (int)SK, (int)E, (int)slots, h(sv0), h(sv1), h(su2),         \
        out.data_ptr(), (float)limit, done.data_ptr<int>())
#define DEC1(F_, XR_, LD_, PD_)                                                                                   \
    if (swz == 0) DEC1S(F_, XR_, LD_, PD_, 0);                                                                    \
    else if (swz == 1) DEC1S(F_, XR_, LD_, PD_, 1);                                                               \
    else DEC1S(F_, XR_, LD_, PD_, 2)
#define DEC(F_, XR_)                                                                                              \
    if (ld == 0) DEC1(F_, XR_, 0, 1);                                                                             \
    else if (ld == 1) DEC1(F_, XR_, 1, 1);                                                                        \
    else if (ld == 2) DEC1(F_, XR_, 1, 2);                                                                        \
    else DEC1(F_, XR_, 1, PD4)
    if constexpr (STEPS == 16) {                     // every matrix: gate/up (fuse 0 / 2, xrow) and two ranks' down
        if (fuse == 0) { if (xrow) { DEC(0, true); } else { DEC(0, false); } }
        else if (fuse == 1) { if (xrow) { DEC(1, true); } else { DEC(1, false); } }
        else { if (xrow) { DEC(2, true); } else { DEC(2, false); } }
    } else {                                         // only the down projection of 3 or 4 ranks (one matrix)
        TORCH_CHECK(mats == 1 && !xrow && fuse != 2, "decode expert kernel: ", STEPS,
                    " k steps a warp only for the down projection");
        if (fuse == 0) { DEC(0, false); } else { DEC(1, false); }
    }
#undef DEC
#undef DEC1
#undef DEC1S
}

void exl3_dec_cuda(const at::Tensor& X0, const at::Tensor& X1, const at::Tensor& T0, const at::Tensor& T1,
                   const at::Tensor& items, const at::Tensor& counts, const at::Tensor& members, at::Tensor& Z,
                   int64_t mats, int64_t K, int64_t N, int64_t P, int64_t SK, int64_t max_items, int64_t E,
                   int64_t slots, int64_t fuse, bool xrow, const at::Tensor& sv0, const at::Tensor& sv1,
                   const at::Tensor& su2, at::Tensor& out, double limit, at::Tensor& done, int64_t ld) {
    constexpr int NT = 8, W = 4;
    const int swz = (int)(ld >> 2);                      // launch order: 0 as launched, 1 / 2 a k slice's blocks together
    ld &= 3;
    TORCH_CHECK(swz >= 0 && swz <= 2, "decode expert kernel: launch order 0, 1 or 2");
    TORCH_CHECK(ld >= 0 && ld <= 3, "decode expert kernel: loads 0 (32-bit), 1 / 2 / 3 (16-byte, 1 / 2 / 4 steps ahead)");
    TORCH_CHECK(K % (16 * SK * W) == 0 && N % (16 * NT) == 0, "decode expert kernel: whole k steps a warp");
    TORCH_CHECK(fuse != 1 || (SK == 1 && mats == 1), "the fused down epilogue takes one split of one matrix");
    TORCH_CHECK(fuse != 2 || mats == 2, "the fused gate/up epilogue takes gate and up");
    const int64_t steps = K / (16 * SK * W);
#define ARGS X0, X1, T0, T1, items, counts, members, Z, mats, K, N, P, SK, max_items, E, slots, fuse, xrow, sv0, sv1, \
             su2, out, limit, done, ld, swz
    if (steps == 16) dec_launch<16>(ARGS);
    else if (steps == 12) dec_launch<12>(ARGS);
    else if (steps == 10) dec_launch<10>(ARGS);
    else if (steps == 8) dec_launch<8>(ARGS);
    else TORCH_CHECK(false, "decode expert kernel: 8, 10, 12 or 16 k steps a warp, not ", steps);
#undef ARGS
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Prompt chunks (a plan of PM-pair items, PM 64 or 128): Xd [P, N] = the gate/up epilogue of Xg/Xu's pairs;
// Y [P, D] = the down epilogue.
template <int PM, int NW>
static void prompt_launch(const at::Tensor& Xg, const at::Tensor& Xu, const at::Tensor& Tg, const at::Tensor& Tu,
                          const at::Tensor& Td, const at::Tensor& items, const at::Tensor& counts,
                          const at::Tensor& members, const at::Tensor& svh_g, const at::Tensor& svh_u,
                          const at::Tensor& suh_d, const at::Tensor& svh_d, at::Tensor& xd, at::Tensor& y, int64_t D,
                          int64_t N, int64_t E, int64_t max_items, double limit, int64_t slots, bool shx,
                          const int* order, const float* wts) {
    constexpr size_t SMEM = prompt_smem<PM, 2, 3>(), SMEM_SHX = prompt_smem<PM, 1, 4>();
    static bool once = [] {
        cudaFuncSetAttribute(prompt_gateup_kernel<PM, NW, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM);
        cudaFuncSetAttribute(prompt_gateup_kernel<PM, NW, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_SHX);
        cudaFuncSetAttribute(prompt_down_kernel<PM, NW, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_SHX);
        cudaFuncSetAttribute(prompt_down_kernel<PM, NW, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_SHX);
        cudaFuncSetAttribute(prompt_down_kernel<PM, NW, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_SHX);
        return true;
    }();
    (void)once;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto h = [](const at::Tensor& t) { return reinterpret_cast<const half*>(t.data_ptr()); };
    auto w = [](const at::Tensor& t) { return reinterpret_cast<const uint32_t*>(t.data_ptr()); };
    const dim3 gu_grid((unsigned)(N / 128), (unsigned)max_items);
    if (shx)
        prompt_gateup_kernel<PM, NW, true><<<gu_grid, NW * 32, SMEM_SHX, stream>>>(
            h(Xg), h(Xu), w(Tg), w(Tu), items.data_ptr<int>(), counts.data_ptr<int>(), members.data_ptr<int>(),
            h(svh_g), h(svh_u), h(suh_d), reinterpret_cast<half*>(xd.data_ptr()), (int)D, (int)N, (int)E,
            (float)limit, (int)slots, order);
    else
        prompt_gateup_kernel<PM, NW, false><<<gu_grid, NW * 32, SMEM, stream>>>(
            h(Xg), h(Xu), w(Tg), w(Tu), items.data_ptr<int>(), counts.data_ptr<int>(), members.data_ptr<int>(),
            h(svh_g), h(svh_u), h(suh_d), reinterpret_cast<half*>(xd.data_ptr()), (int)D, (int)N, (int)E,
            (float)limit, (int)slots, order);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (wts != nullptr) {
        prompt_down_kernel<PM, NW, false, true><<<dim3((unsigned)(D / 256), (unsigned)max_items), NW * 32, SMEM_SHX, stream>>>(
            reinterpret_cast<const half*>(xd.data_ptr()), w(Td), items.data_ptr<int>(), counts.data_ptr<int>(),
            members.data_ptr<int>(), h(svh_d), y.data_ptr(), wts, (int)slots, (int)N, (int)D, (int)E, order);
    } else {
        auto down = y.scalar_type() == at::kBFloat16 ? prompt_down_kernel<PM, NW, true, false>
                                                     : prompt_down_kernel<PM, NW, false, false>;
        down<<<dim3((unsigned)(D / 256), (unsigned)max_items), NW * 32, SMEM_SHX, stream>>>(
            reinterpret_cast<const half*>(xd.data_ptr()), w(Td), items.data_ptr<int>(), counts.data_ptr<int>(),
            members.data_ptr<int>(), h(svh_d), y.data_ptr(), nullptr, (int)slots, (int)N, (int)D, (int)E, order);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_prompt_cuda(const at::Tensor& Xg, const at::Tensor& Xu, const at::Tensor& Tg, const at::Tensor& Tu,
                      const at::Tensor& Td, const at::Tensor& items, const at::Tensor& counts,
                      const at::Tensor& members, const at::Tensor& svh_g, const at::Tensor& svh_u,
                      const at::Tensor& suh_d, const at::Tensor& svh_d, at::Tensor& xd, at::Tensor& y, int64_t D,
                      int64_t N, int64_t E, int64_t max_items, double limit, int64_t pass, int64_t slots, bool shx,
                      const c10::optional<at::Tensor>& order_buf, const c10::optional<at::Tensor>& wts_buf) {
    TORCH_CHECK(D % 256 == 0 && N % 128 == 0 && D % PBK == 0 && N % PBK == 0, "prompt experts: shapes");
    const int* order = nullptr;
    if (order_buf.has_value()) {
        TORCH_CHECK(order_buf->numel() >= max_items, "prompt experts: order buffer too small");
        int* o = order_buf->data_ptr<int>();
        prompt_order_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(items.data_ptr<int>(),
                                                                              counts.data_ptr<int>(), o,
                                                                              (int)max_items, (int)E);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        order = o;
    }
    const float* wts = wts_buf.has_value() ? wts_buf->data_ptr<float>() : nullptr;
    if (pass == 128)
        prompt_launch<128, 16>(Xg, Xu, Tg, Tu, Td, items, counts, members, svh_g, svh_u, suh_d, svh_d, xd, y, D, N,
                               E, max_items, limit, slots, shx, order, wts);
    else if (pass == 64)
        prompt_launch<64, 8>(Xg, Xu, Tg, Tu, Td, items, counts, members, svh_g, svh_u, suh_d, svh_d, xd, y, D, N, E,
                             max_items, limit, slots, shx, order, wts);
    else
        TORCH_CHECK(false, "prompt experts: passes of 64 or 128 members");
}

void exl3_rot_rows_fp8_cuda(const at::Tensor& x, int64_t x_stride, const at::Tensor& suh, at::Tensor& out8,
                            at::Tensor& scales, int64_t rows, int64_t K) {
    TORCH_CHECK(K <= 4096 && K % 128 == 0 && x_stride % 4 == 0, "rot_rows_fp8: shapes");
    rot_rows_fp8_kernel<<<dim3((unsigned)rows), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)x_stride,
        reinterpret_cast<const half*>(suh.data_ptr()), out8.data_ptr<uint8_t>(), scales.data_ptr<float>(), (int)K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void exl3_prompt_fp8_cuda(const at::Tensor& Xh8, const at::Tensor& xh_sc, const at::Tensor& Tg, const at::Tensor& Tu,
                          const at::Tensor& Td, const at::Tensor& items, const at::Tensor& counts,
                          const at::Tensor& members, const at::Tensor& svh_g, const at::Tensor& svh_u,
                          const at::Tensor& suh_d, const at::Tensor& svh_d, at::Tensor& xd, at::Tensor& xd_sc,
                          at::Tensor& y, int64_t D, int64_t N, int64_t E, int64_t max_items, double limit,
                          int64_t slots, bool down_fp8, const c10::optional<at::Tensor>& order_buf,
                          const c10::optional<at::Tensor>& wts_buf) {
    TORCH_CHECK(D % 256 == 0 && N % 128 == 0 && N <= 1024, "prompt_fp8: shapes");
    constexpr int PM = 64, NW = 8;
    constexpr size_t SMEM_GU = prompt_smem_fp8<PM, 1, 16>();
    constexpr size_t SMEM_DN8 = prompt_smem_fp8<PM, 1, 16>();
    constexpr size_t SMEM_DN16 = prompt_smem<PM, 1, 4>();
    static bool once = [] {
        cudaFuncSetAttribute(prompt_gateup_fp8_kernel<PM, NW, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_GU);
        cudaFuncSetAttribute(prompt_gateup_fp8_kernel<PM, NW, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_GU);
        cudaFuncSetAttribute(prompt_down_fp8_kernel<PM, NW, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_DN8);
        cudaFuncSetAttribute(prompt_down_fp8_kernel<PM, NW, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_DN8);
        cudaFuncSetAttribute(prompt_down_fp8_kernel<PM, NW, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_DN8);
        cudaFuncSetAttribute(prompt_down_kernel<PM, NW, false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_DN16);
        cudaFuncSetAttribute(prompt_down_kernel<PM, NW, true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_DN16);
        cudaFuncSetAttribute(prompt_down_kernel<PM, NW, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)SMEM_DN16);
        return true;
    }();
    (void)once;
    auto stream = at::cuda::getCurrentCUDAStream();
    const int* order = nullptr;
    if (order_buf.has_value()) {
        TORCH_CHECK(order_buf->numel() >= max_items, "prompt_fp8: order buffer too small");
        int* o = order_buf->data_ptr<int>();
        prompt_order_kernel<<<1, 1024, 0, stream>>>(items.data_ptr<int>(), counts.data_ptr<int>(), o,
                                                    (int)max_items, (int)E);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        order = o;
    }
    auto h = [](const at::Tensor& t) { return reinterpret_cast<const half*>(t.data_ptr()); };
    auto w = [](const at::Tensor& t) { return reinterpret_cast<const uint32_t*>(t.data_ptr()); };
    const float* wts = wts_buf.has_value() ? wts_buf->data_ptr<float>() : nullptr;
    const dim3 gu_grid((unsigned)(N / 128), (unsigned)max_items);
    if (down_fp8) {
        prompt_gateup_fp8_kernel<PM, NW, true><<<gu_grid, NW * 32, SMEM_GU, stream>>>(
            Xh8.data_ptr<uint8_t>(), xh_sc.data_ptr<float>(), w(Tg), w(Tu), items.data_ptr<int>(),
            counts.data_ptr<int>(), members.data_ptr<int>(), h(svh_g), h(svh_u), h(suh_d), xd.data_ptr(),
            xd_sc.data_ptr<float>(), (int)D, (int)N, (int)E, (float)limit, (int)slots, order);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const dim3 dn_grid = (wts != nullptr) ? dim3((unsigned)max_items, (unsigned)(D / 256))
                                              : dim3((unsigned)(D / 256), (unsigned)max_items);
        if (wts != nullptr) {
            prompt_down_fp8_kernel<PM, NW, false, true><<<dn_grid, NW * 32, SMEM_DN8, stream>>>(
                xd.data_ptr<uint8_t>(), xd_sc.data_ptr<float>(), w(Td), items.data_ptr<int>(), counts.data_ptr<int>(),
                members.data_ptr<int>(), h(svh_d), y.data_ptr(), wts, (int)slots, (int)N, (int)D, (int)E, order);
        } else if (y.scalar_type() == at::kBFloat16) {
            prompt_down_fp8_kernel<PM, NW, true, false><<<dn_grid, NW * 32, SMEM_DN8, stream>>>(
                xd.data_ptr<uint8_t>(), xd_sc.data_ptr<float>(), w(Td), items.data_ptr<int>(), counts.data_ptr<int>(),
                members.data_ptr<int>(), h(svh_d), y.data_ptr(), nullptr, (int)slots, (int)N, (int)D, (int)E, order);
        } else {
            prompt_down_fp8_kernel<PM, NW, false, false><<<dn_grid, NW * 32, SMEM_DN8, stream>>>(
                xd.data_ptr<uint8_t>(), xd_sc.data_ptr<float>(), w(Td), items.data_ptr<int>(), counts.data_ptr<int>(),
                members.data_ptr<int>(), h(svh_d), y.data_ptr(), nullptr, (int)slots, (int)N, (int)D, (int)E, order);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        prompt_gateup_fp8_kernel<PM, NW, false><<<gu_grid, NW * 32, SMEM_GU, stream>>>(
            Xh8.data_ptr<uint8_t>(), xh_sc.data_ptr<float>(), w(Tg), w(Tu), items.data_ptr<int>(),
            counts.data_ptr<int>(), members.data_ptr<int>(), h(svh_g), h(svh_u), h(suh_d), xd.data_ptr(),
            xd_sc.data_ptr<float>(), (int)D, (int)N, (int)E, (float)limit, (int)slots, order);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        if (wts != nullptr) {
            prompt_down_kernel<PM, NW, false, true><<<dim3((unsigned)max_items, (unsigned)(D / 256)), NW * 32, SMEM_DN16, stream>>>(
                reinterpret_cast<const half*>(xd.data_ptr()), w(Td), items.data_ptr<int>(), counts.data_ptr<int>(),
                members.data_ptr<int>(), h(svh_d), y.data_ptr(), wts, (int)slots, (int)N, (int)D, (int)E, order);
        } else {
            auto down = y.scalar_type() == at::kBFloat16 ? prompt_down_kernel<PM, NW, true, false>
                                                         : prompt_down_kernel<PM, NW, false, false>;
            down<<<dim3((unsigned)(D / 256), (unsigned)max_items), NW * 32, SMEM_DN16, stream>>>(
                reinterpret_cast<const half*>(xd.data_ptr()), w(Td), items.data_ptr<int>(), counts.data_ptr<int>(),
                members.data_ptr<int>(), h(svh_d), y.data_ptr(), nullptr, (int)slots, (int)N, (int)D, (int)E, order);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
