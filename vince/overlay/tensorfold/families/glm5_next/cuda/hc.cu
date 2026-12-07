// GLM-5.3-Flash's hyper-connection mixing dots for decode rows (hc_pre's first half) with more blocks than
// glue._hc_partial, reproducing its bits: that Triton kernel (4 warps, a [32, 128] bf16 tile in the blocked layout
// sizePerThread [1, 8], threadsPerWarp [2, 16]) sums, for each of 8 steps of 128 inputs, a row's 8 products per
// thread in input order (products of bf16 values are exact in fp32, so fused or not), then across the 16 lanes of
// the row with butterflies 8, 4, 2, 1, and adds the steps to a zero accumulator in order; the sum of squares keeps
// one input per thread (4 warps x 32 lanes), adds the 8 steps' squares to zero in order, then butterflies 16 .. 1
// within each warp and (w0 + w2) + (w1 + w3) across the warps. PART [rows, 16 blocks, 32]: the 24 dots, then the sum.

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdlib.h>

namespace {

static bool hc_pdl_enabled() {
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

constexpr int WIDE = 16384, NB = 16, KB = WIDE / NB, SUB = 128, STEPS = KB / SUB, ROWS = 24;

__device__ __forceinline__ void unpack8(const uint4 v, float (&f)[8]) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

// Block (K block, part, row group): warps 0..7 the dots of mixing rows 8 part .. 8 part + 7 (their weights read once
// for up to RPB rows), warp 8 of part 0 the squares.
constexpr int RPB = 4;

__global__ void __launch_bounds__(288) hc_partial_kernel(const __nv_bfloat16* X,
                                                        const __nv_bfloat16* __restrict__ FN, float* __restrict__ part,
                                                        int rows) {
    const int b = blockIdx.x, p = blockIdx.y, r0 = blockIdx.z * RPB;
    const int r1 = min(r0 + RPB, rows);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 8) {
        const int m = p * 8 + warp;
        const int h = lane >> 4, l = lane & 15;
        const __nv_bfloat16* wr = FN + (size_t)m * WIDE + b * KB;
        float wf[4][8];
#pragma unroll
        for (int i = 0; i < 4; ++i)                    // steps 2 i + h, inputs 8 l .. 8 l + 7 of the step
            unpack8(__ldg(reinterpret_cast<const uint4*>(wr + (2 * i + h) * SUB + 8 * l)), wf[i]);
        pdl_wait();
        pdl_launch();
        for (int r = r0; r < r1; ++r) {
            const __nv_bfloat16* xr = X + (size_t)r * WIDE + b * KB;
            uint4 xv[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) xv[i] = *reinterpret_cast<const uint4*>(xr + (2 * i + h) * SUB + 8 * l);
            float s[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float xf[8];
                unpack8(xv[i], xf);
                float a = __fmul_rn(wf[i][0], xf[0]);
#pragma unroll
                for (int j = 1; j < 8; ++j) a = __fmaf_rn(wf[i][j], xf[j], a);
#pragma unroll
                for (int o = 8; o; o >>= 1) a = __fadd_rn(a, __shfl_xor_sync(0xffffffffu, a, o));
                s[i] = a;
            }
            float acc = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc = __fadd_rn(acc, s[i]);                                      // step 2 i (half 0)
                acc = __fadd_rn(acc, __shfl_sync(0xffffffffu, s[i], 16));       // step 2 i + 1 (half 1)
            }
            if (lane == 0) part[((size_t)r * NB + b) * 32 + m] = acc;
        }
    } else {
        pdl_wait();
        pdl_launch();
        if (p == 0) {
        for (int r = r0; r < r1; ++r) {
            const __nv_bfloat16* xr = X + (size_t)r * WIDE + b * KB;
            float w[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {              // the Triton kernel's warp j: input 32 j + lane of each step
                float ss = 0.f;
#pragma unroll
                for (int t = 0; t < STEPS; ++t) {
                    const float x = __bfloat162float(xr[t * SUB + 32 * j + lane]);
                    ss = __fmaf_rn(x, x, ss);
                }
#pragma unroll
                for (int o = 16; o; o >>= 1) ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
                w[j] = ss;
            }
            if (lane == 0) part[((size_t)r * NB + b) * 32 + ROWS] = __fadd_rn(__fadd_rn(w[0], w[2]), __fadd_rn(w[1], w[3]));
        }
        }
    }
}


__device__ __forceinline__ float bf16r(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

template <typename Kernel, typename... Args>
static void launch_hc_pdl(Kernel k, dim3 grid, unsigned threads, cudaStream_t stream, Args... args) {
    if (hc_pdl_enabled()) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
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

// Native CUDA replacement for Triton _hc_finish (D=4096, S=4, NB=16), PDL-enabled.
// 1 CTA (256 threads = 8 warps) per row.
__global__ void __launch_bounds__(256) hc_finish_kernel(
    const __nv_bfloat16* X, const float* PART, const float* __restrict__ BASE, const float* __restrict__ SCALE,
    const __nv_bfloat16* __restrict__ NW, __nv_bfloat16* __restrict__ OUT, float* __restrict__ XS,
    float* __restrict__ POST, float* __restrict__ COMB, float eps_norm, float hc_eps, int iters) {
    constexpr int D = 4096, S = 4;
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // Preload static BASE / SCALE before PDL wait
    const float s_pre = SCALE[0], s_post = SCALE[1], s_comb = SCALE[2];
    const float base_m = (warp == 0 && lane < 24) ? BASE[lane] : 0.f;
    pdl_wait();
    pdl_launch();

    __shared__ float pre_sh[4];
    __shared__ float wsum[8];

    if (warp == 0) {
        float mix = 0.f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            mix += PART[((size_t)r * NB + b) * 32 + lane];
        }
        const float ss = __shfl_sync(0xffffffffu, mix, 24);
        const float rinv = 1.0f / sqrtf(ss / (float)(S * D) + eps_norm);
        mix *= rinv;
        if (lane < 4) {
            const float pre = 1.0f / (1.0f + expf(-(mix * s_pre + base_m))) + hc_eps;
            pre_sh[lane] = pre;
        } else if (lane < 8) {
            const float post = 2.0f / (1.0f + expf(-(mix * s_post + base_m)));
            POST[(size_t)r * 4 + (lane - 4)] = post;
        }
        // 4x4 Sinkhorn in lanes 0..15 (row = lane >> 2, col = lane & 3)
        float cl = __shfl_sync(0xffffffffu, mix * s_comb + base_m, 8 + (lane & 15));
        float rmax = fmaxf(cl, __shfl_xor_sync(0xffffffffu, cl, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
        float v = expf(cl - rmax);
        float rsum = v + __shfl_xor_sync(0xffffffffu, v, 1);
        rsum = rsum + __shfl_xor_sync(0xffffffffu, rsum, 2);
        v = v / rsum + hc_eps;
        float csum = v + __shfl_xor_sync(0xffffffffu, v, 4);
        csum = csum + __shfl_xor_sync(0xffffffffu, csum, 8);
        v = v / (csum + hc_eps);
        for (int it = 1; it < iters; ++it) {
            rsum = v + __shfl_xor_sync(0xffffffffu, v, 1);
            rsum = rsum + __shfl_xor_sync(0xffffffffu, rsum, 2);
            v = v / (rsum + hc_eps);
            csum = v + __shfl_xor_sync(0xffffffffu, v, 4);
            csum = csum + __shfl_xor_sync(0xffffffffu, csum, 8);
            v = v / (csum + hc_eps);
        }
        if (lane < 16) COMB[(size_t)r * 16 + lane] = v;
    }
    __syncthreads();

    const float p0 = pre_sh[0], p1 = pre_sh[1], p2 = pre_sh[2], p3 = pre_sh[3];
    const __nv_bfloat16* xrow = X + (size_t)r * (S * D);
    float c[2][8];
    float ss_loc = 0.f;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int d = pass * 2048 + tid * 8;
        float x0[8], x1[8], x2[8], x3[8];
        unpack8(*reinterpret_cast<const uint4*>(xrow + 0 * D + d), x0);
        unpack8(*reinterpret_cast<const uint4*>(xrow + 1 * D + d), x1);
        unpack8(*reinterpret_cast<const uint4*>(xrow + 2 * D + d), x2);
        unpack8(*reinterpret_cast<const uint4*>(xrow + 3 * D + d), x3);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float s01 = __fadd_rn(__fmul_rn(p0, x0[j]), __fmul_rn(p1, x1[j]));
            float s012 = __fadd_rn(s01, __fmul_rn(p2, x2[j]));
            float cv = bf16r(__fadd_rn(s012, __fmul_rn(p3, x3[j])));
            c[pass][j] = cv;
            ss_loc += cv * cv;
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss_loc += __shfl_xor_sync(0xffffffffu, ss_loc, o);
    if (lane == 0) wsum[warp] = ss_loc;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? wsum[lane] : 0.f;
#pragma unroll
        for (int o = 4; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) wsum[0] = 1.0f / sqrtf(t / (float)D + eps_norm);
    }
    __syncthreads();
    const float rinv2 = wsum[0];

#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int d = pass * 2048 + tid * 8;
        float nw[8];
        unpack8(__ldg(reinterpret_cast<const uint4*>(NW + d)), nw);
        float yf[8];
        float gs = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = bf16r(nw[j] * bf16r(c[pass][j] * rinv2));
            yf[j] = v;
            gs += v;
        }
        const __nv_bfloat162 o0 = __floats2bfloat162_rn(yf[0], yf[1]);
        const __nv_bfloat162 o1 = __floats2bfloat162_rn(yf[2], yf[3]);
        const __nv_bfloat162 o2 = __floats2bfloat162_rn(yf[4], yf[5]);
        const __nv_bfloat162 o3 = __floats2bfloat162_rn(yf[6], yf[7]);
        uint4 pk;
        pk.x = *reinterpret_cast<const uint32_t*>(&o0);
        pk.y = *reinterpret_cast<const uint32_t*>(&o1);
        pk.z = *reinterpret_cast<const uint32_t*>(&o2);
        pk.w = *reinterpret_cast<const uint32_t*>(&o3);
        *reinterpret_cast<uint4*>(OUT + (size_t)r * D + d) = pk;
        // 8 consecutive threads cover one 64-element group
        gs += __shfl_xor_sync(0xffffffffu, gs, 1);
        gs += __shfl_xor_sync(0xffffffffu, gs, 2);
        gs += __shfl_xor_sync(0xffffffffu, gs, 4);
        if ((tid & 7) == 0) XS[(size_t)r * (D / 64) + pass * 32 + (tid >> 3)] = gs;
    }
}

// Fused _router_sum + _topk for NE=256 experts, PDL-enabled. 1 CTA (256 threads = 1/expert) per row.
__global__ void __launch_bounds__(256) router_sum_topk_kernel(
    const float* PART, const float* __restrict__ BIAS, int* __restrict__ PICK, float* __restrict__ WTS,
    int rows, int ks, float scale, int top_k, int norm) {
    constexpr int NE = 256;
    const int r = blockIdx.x, e = threadIdx.x, warp = e >> 5, lane = e & 31;
    const float bias_e = __ldg(BIAS + e);
    pdl_wait();
    pdl_launch();

    float lg = 0.f;
    for (int k = 0; k < ks; ++k) lg += PART[((size_t)k * rows + r) * NE + e];
    const float score = 1.0f / (1.0f + expf(-lg));
    float choice = score + bias_e;

    __shared__ float sc_sh[NE];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int pick_sh[16];
    __shared__ float wt_sh[16];
    __shared__ int best_sh;
    __shared__ float total_sh;

    sc_sh[e] = score;
    if (e == 0) total_sh = 0.f;
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float v = choice;
        int idx = e;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, o);
            int oi = __shfl_xor_sync(0xffffffffu, idx, o);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { wv[warp] = v; wi[warp] = idx; }
        __syncthreads();
        if (warp == 0) {
            float tv = (lane < 8) ? wv[lane] : -INFINITY;
            int ti = (lane < 8) ? wi[lane] : NE;
#pragma unroll
            for (int o = 4; o; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, tv, o);
                int oi = __shfl_xor_sync(0xffffffffu, ti, o);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
            }
            if (lane == 0) {
                best_sh = ti;
                pick_sh[k] = ti;
                float sk = sc_sh[ti];
                wt_sh[k] = sk;
                total_sh += sk;
            }
        }
        __syncthreads();
        if (e == best_sh) choice = -INFINITY;
    }

    const int slots = top_k + 1;
    if (e < top_k) {
        float w = wt_sh[e];
        if (norm) w = w / (total_sh + 1e-20f);
        PICK[(size_t)r * slots + e] = pick_sh[e];
        WTS[(size_t)r * slots + e] = w * scale;
    } else if (e == top_k) {
        PICK[(size_t)r * slots + top_k] = NE;
        WTS[(size_t)r * slots + top_k] = 1.0f;
    }
}

// Fast CUDA _combine_sy for fp32 decode path (Y [R, SLOTS, D] fp32 + SY [R, D] fp32 -> OUT [R, D] fp32), PDL-enabled.
__global__ void __launch_bounds__(256) combine_sy_f32_kernel(
    const float* Y, const float* SY, const float* WTS, float* __restrict__ OUT, int D, int slots) {
    pdl_wait();
    pdl_launch();
    const int r = blockIdx.x;
    const int d = blockIdx.y * 1024 + threadIdx.x * 4;
    if (d >= D) return;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const float* wr = WTS + (size_t)r * slots;
    for (int k = 0; k < slots - 1; ++k) {
        const float w = wr[k];
        const float4 yv = *reinterpret_cast<const float4*>(Y + ((size_t)r * slots + k) * D + d);
        acc.x += yv.x * w;
        acc.y += yv.y * w;
        acc.z += yv.z * w;
        acc.w += yv.w * w;
    }
    const float ws = wr[slots - 1];
    const float4 syv = *reinterpret_cast<const float4*>(SY + (size_t)r * D + d);
    acc.x += syv.x * ws;
    acc.y += syv.y * ws;
    acc.z += syv.z * ws;
    acc.w += syv.w * ws;
    *reinterpret_cast<float4*>(OUT + (size_t)r * D + d) = acc;
}


// PDL-enabled group-64 sums: X [M, K] bf16 (row stride x_stride) -> XS [M, K/64] fp32.
// 256 threads = 8 warps = 8 groups of 64 elements per CTA.
__global__ void __launch_bounds__(256) group_sums_f32_kernel(
    const __nv_bfloat16* X, float* __restrict__ XS, int x_stride, int K, int KG) {
    pdl_wait();
    pdl_launch();
    const int m = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.y * 8 + warp;
    if (g >= KG) return;
    const uint32_t raw = *reinterpret_cast<const uint32_t*>(X + (size_t)m * x_stride + g * 64 + lane * 2);
    float acc = __uint_as_float(raw << 16) + __uint_as_float(raw & 0xffff0000u);
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) XS[(size_t)m * KG + g] = acc;
}

// PDL-enabled SwiGLU + group-64 sums: GU [M, 2*W] bf16 -> OUT [M, W] bf16, XS [M, W/64] fp32.
// 256 threads = 8 warps = 8 groups of 64 elements per CTA.
__global__ void __launch_bounds__(256) swiglu_pdl_kernel(
    const __nv_bfloat16* GU, __nv_bfloat16* __restrict__ OUT, float* __restrict__ XS, int W, float limit) {
    pdl_wait();
    pdl_launch();
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.y * 8 + warp;
    const int WG = W >> 6;
    if (g >= WG) return;
    const int col = g * 64 + lane * 2;
    const uint32_t graw = *reinterpret_cast<const uint32_t*>(GU + (size_t)r * (2 * W) + col);
    const uint32_t uraw = *reinterpret_cast<const uint32_t*>(GU + (size_t)r * (2 * W) + W + col);
    float gf0 = fminf(__uint_as_float(graw << 16), limit);
    float gf1 = fminf(__uint_as_float(graw & 0xffff0000u), limit);
    float uf0 = fminf(fmaxf(__uint_as_float(uraw << 16), -limit), limit);
    float uf1 = fminf(fmaxf(__uint_as_float(uraw & 0xffff0000u), -limit), limit);
    float s0 = __bfloat162float(__float2bfloat16_rn(gf0 / (1.0f + expf(-gf0))));
    float s1 = __bfloat162float(__float2bfloat16_rn(gf1 / (1.0f + expf(-gf1))));
    const __nv_bfloat162 a01 = __floats2bfloat162_rn(s0 * uf0, s1 * uf1);
    *reinterpret_cast<uint32_t*>(OUT + (size_t)r * W + col) = *reinterpret_cast<const uint32_t*>(&a01);
    float acc = __low2float(a01) + __high2float(a01);
#pragma unroll
    for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) XS[(size_t)r * WG + g] = acc;
}

// Weight-first PDL RMSNorm (+ optional group-64 sums): X [M, D] bf16 -> OUT [M, D] bf16, optional XS [M, D/64] fp32.
// Supports D % 64 == 0, D <= 8192, x_stride % 8 == 0, o_stride % 8 == 0. 1 CTA (256 threads) per row.
template <int PASSES>
__global__ void __launch_bounds__(256) rmsnorm_pdl_kernel(
    const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W, __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ XS, int x_stride, int o_stride, int D, float eps) {
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float wf[PASSES][8];
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int d = p * 2048 + tid * 8;
        if (d < D) unpack8(__ldg(reinterpret_cast<const uint4*>(W + d)), wf[p]);
    }
    pdl_wait();
    pdl_launch();

    float xf[PASSES][8];
    float ss = 0.f;
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int d = p * 2048 + tid * 8;
        if (d < D) {
            const uint4 xv = *reinterpret_cast<const uint4*>(X + (size_t)r * x_stride + d);
            unpack8(xv, xf[p]);
#pragma unroll
            for (int j = 0; j < 8; ++j) ss = __fmaf_rn(xf[p][j], xf[p][j], ss);
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float ws[8];
    if (lane == 0) ws[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? ws[lane] : 0.f;
#pragma unroll
        for (int o = 4; o; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (lane == 0) ws[0] = 1.0f / sqrtf(t / (float)D + eps);
    }
    __syncthreads();
    const float rinv = ws[0];
    const int dg = D >> 6;
#pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int d = p * 2048 + tid * 8;
        float gs = 0.f;
        if (d < D) {
            float yf[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float xn = __bfloat162float(__float2bfloat16_rn(xf[p][j] * rinv));
                const float v = __bfloat162float(__float2bfloat16_rn(wf[p][j] * xn));
                yf[j] = v;
                gs += v;
            }
            const __nv_bfloat162 o0 = __floats2bfloat162_rn(yf[0], yf[1]);
            const __nv_bfloat162 o1 = __floats2bfloat162_rn(yf[2], yf[3]);
            const __nv_bfloat162 o2 = __floats2bfloat162_rn(yf[4], yf[5]);
            const __nv_bfloat162 o3 = __floats2bfloat162_rn(yf[6], yf[7]);
            uint4 pk;
            pk.x = *reinterpret_cast<const uint32_t*>(&o0);
            pk.y = *reinterpret_cast<const uint32_t*>(&o1);
            pk.z = *reinterpret_cast<const uint32_t*>(&o2);
            pk.w = *reinterpret_cast<const uint32_t*>(&o3);
            *reinterpret_cast<uint4*>(OUT + (size_t)r * o_stride + d) = pk;
        }
        if (XS != nullptr) {
            gs += __shfl_xor_sync(0xffffffffu, gs, 1);
            gs += __shfl_xor_sync(0xffffffffu, gs, 2);
            gs += __shfl_xor_sync(0xffffffffu, gs, 4);
            const int g = p * 32 + (tid >> 3);
            if ((tid & 7) == 0 && g < dg) XS[(size_t)r * dg + g] = gs;
        }
    }
}

// Weight-first PDL DFlash2 2-tap grouped dynamic convolution (+ optional residual).
// 256 threads * 2 bf16 = 512 cols/CTA.
__global__ void __launch_bounds__(256) dconv_pdl_kernel(
    const __nv_bfloat16* X, const __nv_bfloat16* DYN, const __nv_bfloat16* __restrict__ BASE,
    const __nv_bfloat16* RES, __nv_bfloat16* __restrict__ OUT, int D, int G, int GS, int branch,
    int has_res, int seg) {
    const int row = blockIdx.x;
    const int c = blockIdx.y * 512 + threadIdx.x * 2;
    if (c >= D) return;
    const uint32_t b0r = __ldg(reinterpret_cast<const uint32_t*>(BASE + (size_t)(branch * 2) * D + c));
    const uint32_t b1r = __ldg(reinterpret_cast<const uint32_t*>(BASE + (size_t)(branch * 2 + 1) * D + c));
    pdl_wait();
    pdl_launch();

    const uint32_t xr = *reinterpret_cast<const uint32_t*>(X + (size_t)row * D + c);
    const bool has_prev = (seg > 0) ? ((row % seg) != 0) : (row > 0);
    const uint32_t pr = has_prev ? *reinterpret_cast<const uint32_t*>(X + (size_t)(row - 1) * D + c) : 0u;
    const int grp = c / GS;
    const float d0 = __bfloat162float(DYN[((size_t)row * 2 + branch) * 2 * G + grp]);
    const float d1 = __bfloat162float(DYN[(((size_t)row * 2 + branch) * 2 + 1) * G + grp]);
    const float k00 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(b0r << 16) + d0));
    const float k01 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(b0r & 0xffff0000u) + d0));
    const float k10 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(b1r << 16) + d1));
    const float k11 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(b1r & 0xffff0000u) + d1));
    float y0 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(xr << 16) * k00 + __uint_as_float(pr << 16) * k10));
    float y1 = __bfloat162float(__float2bfloat16_rn(__uint_as_float(xr & 0xffff0000u) * k01 + __uint_as_float(pr & 0xffff0000u) * k11));
    if (has_res) {
        const uint32_t rr = *reinterpret_cast<const uint32_t*>(RES + (size_t)row * D + c);
        y0 = __uint_as_float(rr << 16) + y0;
        y1 = __uint_as_float(rr & 0xffff0000u) + y1;
    }
    const __nv_bfloat162 out01 = __floats2bfloat162_rn(y0, y1);
    *reinterpret_cast<uint32_t*>(OUT + (size_t)row * D + c) = *reinterpret_cast<const uint32_t*>(&out01);
}

}  // namespace

void hc_partial_cuda(const at::Tensor& x, const at::Tensor& fn, at::Tensor& part, int64_t rows) {
    dim3 grid(NB, 3, (unsigned)((rows + RPB - 1) / RPB));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (hc_pdl_enabled()) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(288);
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, hc_partial_kernel,
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(fn.data_ptr()),
            part.data_ptr<float>(), (int)rows));
    } else {
        hc_partial_kernel<<<grid, 288, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(fn.data_ptr()),
            part.data_ptr<float>(), (int)rows);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}


void hc_finish_cuda(const at::Tensor& x, const at::Tensor& part, const at::Tensor& base, const at::Tensor& scale,
                    const at::Tensor& nw, at::Tensor& out, at::Tensor& xs, at::Tensor& post, at::Tensor& comb,
                    double eps_norm, double hc_eps, int64_t iters, int64_t rows) {
    launch_hc_pdl(hc_finish_kernel, dim3((unsigned)rows), 256, at::cuda::getCurrentCUDAStream(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), part.data_ptr<float>(), base.data_ptr<float>(),
        scale.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), xs.data_ptr<float>(), post.data_ptr<float>(),
        comb.data_ptr<float>(), (float)eps_norm, (float)hc_eps, (int)iters);
}

void router_sum_topk_cuda(const at::Tensor& part, const at::Tensor& bias, at::Tensor& pick, at::Tensor& wts,
                          int64_t rows, int64_t ks, double scale, int64_t top_k, bool norm) {
    launch_hc_pdl(router_sum_topk_kernel, dim3((unsigned)rows), 256, at::cuda::getCurrentCUDAStream(),
        part.data_ptr<float>(), bias.data_ptr<float>(), pick.data_ptr<int>(), wts.data_ptr<float>(),
        (int)rows, (int)ks, (float)scale, (int)top_k, norm ? 1 : 0);
}

void combine_sy_f32_cuda(const at::Tensor& y, const at::Tensor& sy, const at::Tensor& wts, at::Tensor& out,
                         int64_t rows, int64_t D, int64_t slots) {
    launch_hc_pdl(combine_sy_f32_kernel, dim3((unsigned)rows, (unsigned)(D / 1024)), 256,
        at::cuda::getCurrentCUDAStream(),
        y.data_ptr<float>(), sy.data_ptr<float>(), wts.data_ptr<float>(), out.data_ptr<float>(), (int)D, (int)slots);
}

void group_sums_f32_cuda(const at::Tensor& x, at::Tensor& xs, int64_t rows, int64_t x_stride, int64_t K) {
    const int kg = (int)(K / 64);
    launch_hc_pdl(group_sums_f32_kernel, dim3((unsigned)rows, (unsigned)((kg + 7) / 8)), 256,
        at::cuda::getCurrentCUDAStream(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), xs.data_ptr<float>(), (int)x_stride, (int)K, kg);
}

void swiglu_pdl_cuda(const at::Tensor& gu, at::Tensor& out, at::Tensor& xs, int64_t rows, int64_t W, double limit) {
    const int wg = (int)(W / 64);
    launch_hc_pdl(swiglu_pdl_kernel, dim3((unsigned)rows, (unsigned)((wg + 7) / 8)), 256,
        at::cuda::getCurrentCUDAStream(),
        reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        xs.data_ptr<float>(), (int)W, (float)limit);
}

void rmsnorm_pdl_cuda(const at::Tensor& x, const at::Tensor& w, at::Tensor& out,
                      const c10::optional<at::Tensor>& xs, int64_t rows, int64_t x_stride, int64_t o_stride,
                      int64_t D, double eps) {
    float* xs_ptr = xs.has_value() ? xs->data_ptr<float>() : nullptr;
    auto fn = (D <= 2048) ? rmsnorm_pdl_kernel<1> : (D <= 4096) ? rmsnorm_pdl_kernel<2> : rmsnorm_pdl_kernel<4>;
    launch_hc_pdl(fn, dim3((unsigned)rows), 256, at::cuda::getCurrentCUDAStream(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), xs_ptr, (int)x_stride, (int)o_stride, (int)D, (float)eps);
}

void dconv_pdl_cuda(const at::Tensor& x, const at::Tensor& dyn, const at::Tensor& base,
                    const c10::optional<at::Tensor>& res, at::Tensor& out, int64_t rows, int64_t D, int64_t G,
                    int64_t GS, int64_t branch, int64_t seg) {
    const __nv_bfloat16* res_ptr = res.has_value() ? reinterpret_cast<const __nv_bfloat16*>(res->data_ptr()) : nullptr;
    launch_hc_pdl(dconv_pdl_kernel, dim3((unsigned)rows, (unsigned)((D + 511) / 512)), 256,
        at::cuda::getCurrentCUDAStream(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(dyn.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(base.data_ptr()), res_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)D, (int)G, (int)GS, (int)branch,
        res.has_value() ? 1 : 0, (int)seg);
}
