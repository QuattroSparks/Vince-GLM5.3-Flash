// FP8 prefill on exact e4m3 weights (4-bit words, or staged e4m3 bytes with W8): acc = fma(P, s, acc) per group,
// bias MMAs for 4-bit words, row scale; no row affects another.

#include <ATen/ATen.h>
#include <algorithm>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "qmm_frag.cuh"

namespace {

using namespace qmm_frag;

__device__ __forceinline__ void mma8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma8z(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const float z = 0.0f;
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%10, %10, %10, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}

// e4m3 of the nibbles at bits [s, s + 4) (low byte) and [16 + s, 20 + s) (high byte): f16 1024 + q, minus 1024, cvt.
__device__ __forceinline__ uint32_t e4m3_pair(uint32_t w, int s) {
    const uint32_t t = ((w >> s) & 0x000F000Fu) | 0x64006400u;
    uint32_t h;
    asm("sub.rn.f16x2 %0, %1, %2;\n" : "=r"(h) : "r"(t), "r"(0x64006400u));
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(r) : "r"(h));
    return r;
}

// One k32 step's weight fragment from a lane's word: nibble slots (0, 4, 1, 5) and (2, 6, 3, 7) as e4m3.
__device__ __forceinline__ void weights8(uint32_t w, uint32_t& b0, uint32_t& b1) {
    b0 = __byte_perm(e4m3_pair(w, 0), e4m3_pair(w, 4), 0x5410);
    b1 = __byte_perm(e4m3_pair(w, 8), e4m3_pair(w, 12), 0x5410);
}

template <int GS, int BM, int BN, int WM, int WN, int STAGES, bool W8 = false>
struct Tile {
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;
    static constexpr int NT = BN / WN / 8;
    static constexpr int KS = GS / 32;                    // k32 steps a group
    static constexpr int ROW = GS;                        // bytes of one 8-bit input row a group
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int PER128 = 128 / ROW;              // rows in 128 bytes of shared memory
    static constexpr int X = BM * ROW;
    static constexpr int W = W8 ? BN * GS : BN * GS / 2;   // e4m3 bytes, or 4-bit words
    static constexpr int S = BN * 2;
    static constexpr int STAGE = X + W + S;
    static constexpr int SMEM = STAGES * STAGE;
};

// 16-byte chunk c of row r sits at c ^ ((r / PER128) % CHUNKS): ldmatrix's eight rows cover all 32 banks
template <int CHUNKS, int PER128>
__device__ __forceinline__ int swz8(int r, int c) { return c ^ ((r / PER128) % CHUNKS); }

template <int GS, int BM, int BN, int WM, int WN, int STAGES, bool F32, bool W8, bool L64 = false>
__global__ void __launch_bounds__(WM * WN * 32, 2) prefill8_kernel(
        const uint8_t* __restrict__ x, const __nv_bfloat16* __restrict__ xs, const float* __restrict__ scale,
        const uint32_t* __restrict__ w, const __nv_bfloat16* __restrict__ scales,
        const __nv_bfloat16* __restrict__ biases, void* __restrict__ out, int M, int N, int K, int npad, int group) {
    using T = Tile<GS, BM, BN, WM, WN, STAGES, W8>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int KG = K / GS;
    const int2 at = tile_of(blockIdx.x, M, N, BM, BN, group);
    const int m0 = at.x, n0 = at.y;

    auto stage = [&](int s) { return buf + s * T::STAGE; };
    auto load = [&](int s, int g) {
        unsigned char* p = stage(s);
#pragma unroll
        for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            cp16z(p + r * T::ROW + swz8<T::CHUNKS, T::PER128>(r, ch) * 16,
                  x + static_cast<size_t>(min(m0 + r, M - 1)) * K + g * GS + ch * 16, m0 + r < M);
        }
        unsigned char* pw = p + T::X;
        constexpr int TILE_BYTES = W8 ? 64 * GS : 64 * GS / 2;
        if constexpr (L64) {   // bytes stored in 64-input fragment order: this group is half g & 1, 8 bytes a lane
#pragma unroll
            for (int c = tid; c < T::W / 8; c += T::THREADS) {
                const int t = c / 256, lane8 = c % 256;
                cp8(pw + c * 8, reinterpret_cast<const unsigned char*>(w) +
                                (static_cast<size_t>(n0 / 64 + t) * (KG / 2) + (g >> 1)) * 4096 + (lane8 * 2 + (g & 1)) * 8);
            }
        } else {
#pragma unroll
            for (int c = tid; c < T::W / 16; c += T::THREADS) {
                const int t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
                cp16(pw + c * 16, reinterpret_cast<const unsigned char*>(w) +
                                  (static_cast<size_t>(n0 / 64 + t) * KG + g) * TILE_BYTES + off * 16);
            }
        }
        unsigned char* ps = pw + T::W;
        for (int c = tid; c < T::S / 16; c += T::THREADS)
            cp16(ps + c * 16, scales + static_cast<size_t>(g) * npad + n0 + c * 8);
    };

    float acc[T::MT][T::NT][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KG) load(s, s);
        commit();
    }
    // this lane's ldmatrix row and chunk base inside a stage, per m16 tile
    int arow[T::MT];
#pragma unroll
    for (int i = 0; i < T::MT; ++i) arow[i] = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int wbase = (wn * T::NT * 32 + lane) * T::KS;
    const int scol = wn * (BN / WN) + (lane & 3) * 2;
    for (int g = 0; g < KG; ++g) {
        wait<STAGES - 2>();
        __syncthreads();
        if (g + STAGES - 1 < KG) load((g + STAGES - 1) % STAGES, g + STAGES - 1);
        commit();
        const unsigned char* p = stage(g % STAGES);
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + T::X);
        const __nv_bfloat16* ps = reinterpret_cast<const __nv_bfloat16*>(p + T::X + T::W);
        uint32_t a[T::KS][T::MT][4];
#pragma unroll
        for (int ks = 0; ks < T::KS; ++ks)
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
                ldmatrix4(a[ks][i], p + arow[i] * T::ROW +
                                        swz8<T::CHUNKS, T::PER128>(arow[i], ks * 2 + (lane >> 4)) * 16);
        // column tile j's MMAs, then the previous tile's scaled sum while they run
        float prev[T::MT][4];
#pragma unroll
        for (int j = 0; j <= T::NT; ++j) {
            float cur[T::MT][4];
            if (j < T::NT) {
#pragma unroll
                for (int ks = 0; ks < T::KS; ++ks) {
                    uint32_t b0, b1;
                    if constexpr (W8) {
                        const uint2 b = reinterpret_cast<const uint2*>(pw)[wbase + j * 32 * T::KS + ks];
                        b0 = b.x;
                        b1 = b.y;
                    } else {
                        weights8(pw[wbase + j * 32 * T::KS + ks], b0, b1);
                    }
#pragma unroll
                    for (int i = 0; i < T::MT; ++i) {
                        if (ks == 0) mma8z(cur[i], a[ks][i], b0, b1);
                        else mma8(cur[i], a[ks][i], b0, b1);
                    }
                }
            }
            if (j > 0) {
                const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(ps + scol + (j - 1) * 8);
                const float s0 = __low2float(s2), s1 = __high2float(s2);
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[i][j - 1][e] = __fmaf_rn(prev[i][e], (e & 1) ? s1 : s0, acc[i][j - 1][e]);
            }
            if (j < T::NT) {
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int e = 0; e < 4; ++e) prev[i][e] = cur[i][e];
            }
        }
    }
    wait<0>();
    // bias term: acc += xs (bf16, (M, KG)) times biases (bf16, (KG, npad)) as k16 MMAs over the groups (zeros past KG)
    if constexpr (!W8) {
        const int c = lane & 3, gr = lane >> 2;
        const unsigned short* xb = reinterpret_cast<const unsigned short*>(xs);
        const unsigned short* bb = reinterpret_cast<const unsigned short*>(biases);
        auto pair16 = [&](const unsigned short* p, size_t stride, int k) -> uint32_t {
            const uint32_t lo = k < KG ? p[static_cast<size_t>(k) * stride] : 0;
            const uint32_t hi = k + 1 < KG ? p[static_cast<size_t>(k + 1) * stride] : 0;
            return lo | (hi << 16);
        };
        for (int kb = 0; kb < KG; kb += 16) {
            uint32_t af[T::MT][4];
#pragma unroll
            for (int i = 0; i < T::MT; ++i) {
                const int r0 = min(m0 + wm * (BM / WM) + i * 16 + gr, M - 1), r1 = min(r0 + 8, M - 1);
                const unsigned short* x0 = xb + static_cast<size_t>(r0) * KG;
                const unsigned short* x1 = xb + static_cast<size_t>(r1) * KG;
                af[i][0] = pair16(x0, 1, kb + 2 * c);
                af[i][1] = pair16(x1, 1, kb + 2 * c);
                af[i][2] = pair16(x0, 1, kb + 8 + 2 * c);
                af[i][3] = pair16(x1, 1, kb + 8 + 2 * c);
            }
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const unsigned short* bn = bb + n0 + wn * (BN / WN) + j * 8 + gr;
                const uint32_t b0 = pair16(bn, npad, kb + 2 * c), b1 = pair16(bn, npad, kb + 8 + 2 * c);
#pragma unroll
                for (int i = 0; i < T::MT; ++i) mma(acc[i][j], af[i], b0, b1);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < T::MT; ++i) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
            if (row >= M) continue;
            const float a = scale[row];
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const int col = n0 + wn * (BN / WN) + j * 8 + (lane & 3) * 2;
                const float v0 = acc[i][j][2 * h] * a, v1 = acc[i][j][2 * h + 1] * a;
                if (F32) {
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
                    if (col < N) dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
                    if (col + 1 < N && (N & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else {
                        if (col < N) dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
        }
    }
}

template <int GS, int BM, int BN, int WM, int WN, int STAGES, bool F32, bool W8 = false, bool L64 = false>
void launch(const at::Tensor& x, const at::Tensor& xs, const at::Tensor& scale, const at::Tensor& w,
            const at::Tensor& scales, const at::Tensor& biases, at::Tensor& out, int N) {
    using T = Tile<GS, BM, BN, WM, WN, STAGES, W8>;
    const int M = x.size(0), K = x.size(1);
    auto kernel = prefill8_kernel<GS, BM, BN, WM, WN, STAGES, F32, W8, L64>;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, T::SMEM);
        configured = true;
    }
    const int rows_t = (M + BM - 1) / BM;
    const int group = std::max(1, std::min(rows_t, static_cast<int>((12LL << 20) / (static_cast<long long>(BM) * K))));
    kernel<<<rows_t * ((N + BN - 1) / BN), T::THREADS, T::SMEM, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t*>(x.data_ptr()),
        W8 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(xs.data_ptr()), scale.data_ptr<float>(),
        reinterpret_cast<const uint32_t*>(w.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr()),
        W8 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(biases.data_ptr()),
        out.data_ptr(), M, N, K, static_cast<int>(scales.size(1)), group);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int GS, bool F32>
void dispatch(int tile, const at::Tensor& x, const at::Tensor& xs, const at::Tensor& a, const at::Tensor& w,
              const at::Tensor& s, const at::Tensor& b, at::Tensor& out, int N) {
    switch (tile) {
        case 1: launch<GS, 64, 128, 1, 4, 4, F32>(x, xs, a, w, s, b, out, N); break;
        case 2: launch<GS, 128, 128, 2, 4, 3, F32>(x, xs, a, w, s, b, out, N); break;
        default: launch<GS, 128, 128, 2, 2, 3, F32>(x, xs, a, w, s, b, out, N); break;
    }
}

} // namespace

template <int GS, bool F32, bool L64 = false>
void dispatch_w8(int tile, const at::Tensor& x, const at::Tensor& a, const at::Tensor& w, const at::Tensor& s,
                 at::Tensor& out, int N) {
    switch (tile) {
        case 1: launch<GS, 64, 128, 1, 4, 4, F32, true, L64>(x, x, a, w, s, s, out, N); break;
        case 2: launch<GS, 128, 128, 2, 4, 3, F32, true, L64>(x, x, a, w, s, s, out, N); break;
        default: launch<GS, 128, 128, 2, 2, 3, F32, true, L64>(x, x, a, w, s, s, out, N); break;
    }
}

// ``tile`` (0: 128x128, four 64x64 warps; 1: 64x128; 2: 128x128, eight 64x32 warps) never changes a row's bits.
void qmm_prefill8_cuda(const at::Tensor& x, const at::Tensor& xs, const at::Tensor& a, const at::Tensor& w,
                       const at::Tensor& scales, const at::Tensor& biases, at::Tensor& out, int N, int gs, bool f32,
                       int tile) {
    if (gs == 64) { if (f32) dispatch<64, true>(tile, x, xs, a, w, scales, biases, out, N); else dispatch<64, false>(tile, x, xs, a, w, scales, biases, out, N); }
    else { if (f32) dispatch<32, true>(tile, x, xs, a, w, scales, biases, out, N); else dispatch<32, false>(tile, x, xs, a, w, scales, biases, out, N); }
}

// The same over e4m3 weight bytes in fragment order with a bf16 scale per (group of 32 or 64 inputs, column), no bias;
// ``l64``: 32-input groups read from bytes stored in the 64-input order (MXFP8: one copy for decode and prompts).
void qmm_prefill8w_cuda(const at::Tensor& x, const at::Tensor& a, const at::Tensor& w, const at::Tensor& scales,
                        at::Tensor& out, int N, int gs, bool f32, int tile, bool l64) {
    if (l64) { if (f32) dispatch_w8<32, true, true>(tile, x, a, w, scales, out, N); else dispatch_w8<32, false, true>(tile, x, a, w, scales, out, N); }
    else if (gs == 32) { if (f32) dispatch_w8<32, true>(tile, x, a, w, scales, out, N); else dispatch_w8<32, false>(tile, x, a, w, scales, out, N); }
    else { if (f32) dispatch_w8<64, true>(tile, x, a, w, scales, out, N); else dispatch_w8<64, false>(tile, x, a, w, scales, out, N); }
}

namespace {

__device__ __forceinline__ float bf16_amax_u4(uint4 v) {
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
    const __nv_bfloat162 c = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
    const __nv_bfloat162 d = *reinterpret_cast<const __nv_bfloat162*>(&v.w);
    float m = fmaxf(fabsf(__low2float(a)), fabsf(__high2float(a)));
    m = fmaxf(m, fmaxf(fabsf(__low2float(b)), fabsf(__high2float(b))));
    m = fmaxf(m, fmaxf(fabsf(__low2float(c)), fabsf(__high2float(c))));
    m = fmaxf(m, fmaxf(fabsf(__low2float(d)), fabsf(__high2float(d))));
    return m;
}

// Convert 4 bf16 values (lo={v0,v1}, hi={v8,v9}) / a to 4 e4m3 bytes packed in uint32; return the two pair sums
// (p0 = v0+v1, p1 = v8+v9) so group reduction matches Triton tl.sum's exact top-down butterfly order (16->8->4->2->1).
__device__ __forceinline__ uint32_t cvt_e4m3x4(uint32_t b_lo, uint32_t b_hi, float a, float& p0, float& p1) {
    const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&b_lo);
    const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&b_hi);
    const float v0 = __low2float(h0), v1 = __high2float(h0);
    const float v2 = __low2float(h1), v3 = __high2float(h1);
    p0 = v0 + v1;
    p1 = v2 + v3;
    const float f0 = __fdividef(v0, a), f1 = __fdividef(v1, a);
    const float f2 = __fdividef(v2, a), f3 = __fdividef(v3, a);
    uint16_t e01, e23;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e01) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e23) : "f"(f2), "f"(f3));
    return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

template <int GS>
__device__ __forceinline__ float reduce_triton_group(float (&p)[8]) {
    // Each thread holds 16 consecutive fragment-ordered elements = 8 pairs p[0..7]:
    //   p[0]=(m0+m1), p[1]=(m2+m3), ..., p[7]=(m14+m15).
    // Triton's tl.sum (BK=256, num_warps=4, 2 elems/thread) reduces top-down:
    //   GS=64: xor 16 (distance 32 in m -> lane^2), xor 8 (dist 16 -> lane^1), xor 4 (p[k]+p[k+4]), xor 2, xor 1.
    //   GS=32: xor 8 (lane^1), xor 4, xor 2, xor 1.
    if constexpr (GS == 64) {
#pragma unroll
        for (int k = 0; k < 8; ++k) p[k] += __shfl_xor_sync(0xffffffffu, p[k], 2);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) p[k] += __shfl_xor_sync(0xffffffffu, p[k], 1);
    const float q0 = p[0] + p[4], q1 = p[1] + p[5], q2 = p[2] + p[6], q3 = p[3] + p[7];
    return (q0 + q2) + (q1 + q3);
}

template <int NT>
__device__ __forceinline__ float block_max(float v) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if constexpr (NT > 32) {
        __shared__ float sm[NT / 32];
        if (lane == 0) sm[warp] = v;
        __syncthreads();
        if (warp == 0) {
            float w = lane < (NT / 32) ? sm[lane] : 0.f;
#pragma unroll
            for (int off = (NT / 32) >> 1; off > 0; off >>= 1)
                w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, off));
            if (lane == 0) sm[0] = w;
        }
        __syncthreads();
        return sm[0];
    } else {
        return v;
    }
}

// Single-pass quantize_rows for K <= NT * MAX_IT * 16: reads each row once into registers, writes fragment-order e4m3
// bytes (16B coalesced uint4 stores), optional group sums XS, and row scale A.
template <int GS, int NT, int MAX_IT, bool WANT_XS, bool ROW_MAJOR = false>
__global__ void __launch_bounds__(NT) quantize_rows_1p_kernel(
    const __nv_bfloat16* __restrict__ X, uint8_t* __restrict__ X8, __nv_bfloat16* __restrict__ XS,
    float* __restrict__ A, int ldx, int K) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int nchunks = K >> 4;
    const uint4* xr = reinterpret_cast<const uint4*>(X + static_cast<size_t>(row) * ldx);
    uint4* x8r = reinterpret_cast<uint4*>(X8 + static_cast<size_t>(row) * K);

    uint4 lo[MAX_IT], hi[MAX_IT];
    float amax = 0.f;
#pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int c = it * NT + tid;
        if (c < nchunks) {
            lo[it] = xr[2 * c];
            hi[it] = xr[2 * c + 1];
            amax = fmaxf(amax, fmaxf(bf16_amax_u4(lo[it]), bf16_amax_u4(hi[it])));
        }
    }
    const float top = block_max<NT>(amax);
    const float a = top > 0.f ? __fdividef(top, 448.f) : 1.f;
    if (tid == 0) A[row] = a;

    __nv_bfloat16* xsr = WANT_XS ? (XS + static_cast<size_t>(row) * (K / GS)) : nullptr;
#pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int c = it * NT + tid;
        float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (c < nchunks) {
            uint4 out;
            if constexpr (ROW_MAJOR) {
                out.x = cvt_e4m3x4(lo[it].x, lo[it].y, a, p[0], p[1]);
                out.y = cvt_e4m3x4(lo[it].z, lo[it].w, a, p[2], p[3]);
                out.z = cvt_e4m3x4(hi[it].x, hi[it].y, a, p[4], p[5]);
                out.w = cvt_e4m3x4(hi[it].z, hi[it].w, a, p[6], p[7]);
            } else {
                out.x = cvt_e4m3x4(lo[it].x, hi[it].x, a, p[0], p[1]);
                out.y = cvt_e4m3x4(lo[it].y, hi[it].y, a, p[2], p[3]);
                out.z = cvt_e4m3x4(lo[it].z, hi[it].z, a, p[4], p[5]);
                out.w = cvt_e4m3x4(lo[it].w, hi[it].w, a, p[6], p[7]);
            }
            x8r[c] = out;
        }
        if constexpr (WANT_XS) {
            const float tsum = reduce_triton_group<GS>(p);
            if constexpr (GS == 64) {
                if ((tid & 3) == 0 && c < nchunks)
                    xsr[c >> 2] = __float2bfloat16_rn(__fdividef(tsum, a));
            } else {
                if ((tid & 1) == 0 && c < nchunks)
                    xsr[c >> 1] = __float2bfloat16_rn(__fdividef(tsum, a));
            }
        }
    }
}

// 2-pass fallback for K > 4096 (any K divisible by GS and 32).
template <int GS, bool WANT_XS, bool ROW_MAJOR = false>
__global__ void __launch_bounds__(256) quantize_rows_2p_kernel(
    const __nv_bfloat16* __restrict__ X, uint8_t* __restrict__ X8, __nv_bfloat16* __restrict__ XS,
    float* __restrict__ A, int ldx, int K) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int nchunks = K >> 4;
    const uint4* xr = reinterpret_cast<const uint4*>(X + static_cast<size_t>(row) * ldx);
    uint4* x8r = reinterpret_cast<uint4*>(X8 + static_cast<size_t>(row) * K);

    float amax = 0.f;
    for (int c = tid; c < nchunks; c += 256) {
        const uint4 l = xr[2 * c], h = xr[2 * c + 1];
        amax = fmaxf(amax, fmaxf(bf16_amax_u4(l), bf16_amax_u4(h)));
    }
    const float top = block_max<256>(amax);
    const float a = top > 0.f ? __fdividef(top, 448.f) : 1.f;
    if (tid == 0) A[row] = a;

    __nv_bfloat16* xsr = WANT_XS ? (XS + static_cast<size_t>(row) * (K / GS)) : nullptr;
    const int nsteps = (nchunks + 255) >> 8;
    for (int it = 0; it < nsteps; ++it) {
        const int c = it * 256 + tid;
        float p[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (c < nchunks) {
            const uint4 l = xr[2 * c], h = xr[2 * c + 1];
            uint4 out;
            if constexpr (ROW_MAJOR) {
                out.x = cvt_e4m3x4(l.x, l.y, a, p[0], p[1]);
                out.y = cvt_e4m3x4(l.z, l.w, a, p[2], p[3]);
                out.z = cvt_e4m3x4(h.x, h.y, a, p[4], p[5]);
                out.w = cvt_e4m3x4(h.z, h.w, a, p[6], p[7]);
            } else {
                out.x = cvt_e4m3x4(l.x, h.x, a, p[0], p[1]);
                out.y = cvt_e4m3x4(l.y, h.y, a, p[2], p[3]);
                out.z = cvt_e4m3x4(l.z, h.z, a, p[4], p[5]);
                out.w = cvt_e4m3x4(l.w, h.w, a, p[6], p[7]);
            }
            x8r[c] = out;
        }
        if constexpr (WANT_XS) {
            const float tsum = reduce_triton_group<GS>(p);
            if constexpr (GS == 64) {
                if ((tid & 3) == 0 && c < nchunks)
                    xsr[c >> 2] = __float2bfloat16_rn(__fdividef(tsum, a));
            } else {
                if ((tid & 1) == 0 && c < nchunks)
                    xsr[c >> 1] = __float2bfloat16_rn(__fdividef(tsum, a));
            }
        }
    }
}

template <int GS, bool WANT_XS, bool ROW_MAJOR = false>
void launch_quantize_rows(const __nv_bfloat16* xp, uint8_t* x8p, __nv_bfloat16* xsp, float* ap, int M, int K, int ldx) {
    auto stream = at::cuda::getCurrentCUDAStream();
    if (K <= 512) {
        quantize_rows_1p_kernel<GS, 32, 1, WANT_XS, ROW_MAJOR><<<(unsigned)M, 32, 0, stream>>>(xp, x8p, xsp, ap, ldx, K);
    } else if (K <= 2048) {
        quantize_rows_1p_kernel<GS, 128, 1, WANT_XS, ROW_MAJOR><<<(unsigned)M, 128, 0, stream>>>(xp, x8p, xsp, ap, ldx, K);
    } else if (K <= 4096) {
        quantize_rows_1p_kernel<GS, 256, 1, WANT_XS, ROW_MAJOR><<<(unsigned)M, 256, 0, stream>>>(xp, x8p, xsp, ap, ldx, K);
    } else {
        quantize_rows_2p_kernel<GS, WANT_XS, ROW_MAJOR><<<(unsigned)M, 256, 0, stream>>>(xp, x8p, xsp, ap, ldx, K);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

void qmm_quantize_rows_cuda(const at::Tensor& x, at::Tensor& x8, const c10::optional<at::Tensor>& xs, at::Tensor& a,
                            int gs) {
    const int M = static_cast<int>(x.size(0)), K = static_cast<int>(x.size(1)), ldx = static_cast<int>(x.stride(0));
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto* x8p = reinterpret_cast<uint8_t*>(x8.data_ptr());
    auto* xsp = xs.has_value() ? reinterpret_cast<__nv_bfloat16*>(xs->data_ptr()) : nullptr;
    auto* ap = a.data_ptr<float>();
    if (gs == 64) {
        if (xsp) launch_quantize_rows<64, true>(xp, x8p, xsp, ap, M, K, ldx);
        else launch_quantize_rows<64, false>(xp, x8p, xsp, ap, M, K, ldx);
    } else {
        if (xsp) launch_quantize_rows<32, true>(xp, x8p, xsp, ap, M, K, ldx);
        else launch_quantize_rows<32, false>(xp, x8p, xsp, ap, M, K, ldx);
    }
}

void qmm_quantize_rows_rm_cuda(const at::Tensor& x, at::Tensor& x8, at::Tensor& a) {
    const int M = static_cast<int>(x.size(0)), K = static_cast<int>(x.size(1)), ldx = static_cast<int>(x.stride(0));
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto* x8p = reinterpret_cast<uint8_t*>(x8.data_ptr());
    auto* ap = a.data_ptr<float>();
    launch_quantize_rows<64, false, true>(xp, x8p, nullptr, ap, M, K, ldx);
}
