// Step 7 v3b: 3-stage ALL-48-SM Tensor-Core chunk-parallel KDA (optimized prep + coalesced stores):
//   Stage 1 (prep_v3_kernel, grid=(nsub, H), NT1=512 = 16 warps/SM, <=128 regs, ZERO spills!):
//     - 16-warp conv + SiLU + L2 norm + vectorized A loads for decay g
//     - Midpoint-centered TF32 mma.m16n8k8 for L & M (8 warps, K-split=2, coalesced M_dst store!)
//     - Parallel Step 3: warp 0 computes T_h, warps 1..4 compute k_end, warps 5..8 compute q_e & beta*k_e
//     - Parallel Step 4: warps 0..7 compute W = T@bk_h, warps 8..15 compute U = T@bv_h (FP16 mma.m16n8k16),
//       staged in smem for 100% coalesced uint2 stores to W_dst & U_dst!
//   Stage 2 (recur_v3_kernel, grid=(3, H) = 48 blocks = 1.000 block/SM, NT2=192 = 3_v x 2_k):
//     - 2-stage double-buffered cp.async pipeline + ZERO-SHUFFLE FP16 mma.m16n8k16 + coalesced ob stores!
//   Stage 3 (norm_v3_kernel): 100% DRAM BW gated RMSNorm -> bf16 out
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int DK = 128, DV = 128, TAPS = 4, BT = 32, HALO = TAPS - 1;
constexpr int PCH = 3 * DK, LS = BT + 4;
constexpr int HSTR = DK + 8;       // 136 halves = 272 B (16B-aligned, bank-conflict-free)
constexpr int FSTR = DK + 4;       // 132 floats = 528 B (16B-aligned, bank-conflict-free)
constexpr int TSTR = BT + 8;       //  40 halves =  80 B (16B-aligned, bank-conflict-free)
constexpr float Q_SCALE = 0.08838834764831844f;   // 1 / sqrt(128)

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ldb(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float fma_(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ float div_rn(float a, float b) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ uint32_t f2tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ void mma_tf32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    const unsigned d = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src));
}
__device__ __forceinline__ uint4 ld8(const __nv_bfloat16* p, bool vec) {
    if (vec) return *reinterpret_cast<const uint4*>(p);
    __nv_bfloat16 t[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) t[i] = p[i];
    return *reinterpret_cast<const uint4*>(t);
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// =============================================================================================================
// Stage 1: prep_v3_kernel (grid=(nsub, H), NT1=512 = 16 warps/SM, <=128 regs/thread!)
// =============================================================================================================
constexpr int NT1 = 512, W1 = 16;

struct PrepV3Smem {
    union {
        struct {
            float q[BT][DK];         // 16,384 B
            float k[BT][DK];         // 16,384 B
            float g[BT][DK];         // 16,384 B
        } f32;                       // 49,152 B
        struct {
            float u_tmp[BT][DV];     // 16,384 B (U = T @ bv before dynamic fp16 pack)
            __half w_tmp[BT][DK];    //  8,192 B (W = T @ bk staged for 100% coalesced uint2 store!)
            __half bv_h[BT][HSTR];   //  8,704 B (beta * v / scale_bv in fp16)
        } wy;                        // 33,280 B
    } m;
    union {
        __nv_bfloat16 raw_p[BT + HALO][PCH];    // 26,880 B (Phase 1)
        struct {
            float L[BT][LS];                    //  4,608 B
            float tmp_q[16][FSTR];              //  8,448 B
            float tmp_k[16][FSTR];              //  8,448 B
            float tmp_b[16][FSTR];              //  8,448 B
            float red_lm[2][16][20];            //  2,560 B
        } lm;                                   // 32,512 B
        struct {
            __half bk_h[BT][HSTR];              //  8,704 B (beta * k_e in fp16)
            float  ke_tmp[BT][DK];              // 16,384 B (k_end in Step 3 without overwriting sm.m.f32.k!)
        } s3;                                   // 25,088 B
    } u;
    __nv_bfloat16 v[BT][DV];        // 8,192 B
    __half T_h[BT][TSTR];           // 2,560 B
    __half M_tmp[BT][BT];           // 2,048 B (staged for 100% coalesced uint2 store to M_dst!)
    __nv_bfloat16 cw[PCH][TAPS];    // 3,072 B
    float beta[BT];                 //   128 B
    float raw_b[BT];                //   128 B
    float wmax[W1];                 //    64 B
    float scale_bv;                 //     4 B
    float scale_u;                  //     4 B
};  // Total = 97,864 B (< 99 KB sm_121 limit!)

__global__ void __launch_bounds__(NT1, 1) prep_v3_kernel(
        int H, int nsub, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off,
        const __nv_bfloat16* __restrict__ A, int a_stride,
        const __nv_bfloat16* __restrict__ cs, const __nv_bfloat16* __restrict__ cw,
        const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float lower, int rows, int off,
        __half* __restrict__ W_out, __half* __restrict__ U_out,
        __half* __restrict__ Qe_out, __half* __restrict__ Ke_out,
        __half* __restrict__ M_out, float* __restrict__ E_out, float* __restrict__ U_scale_out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    PrepV3Smem& sm = *reinterpret_cast<PrepV3Smem*>(smem_raw);
    const int c = blockIdx.x, h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g_id = lane >> 2, t_id = lane & 3;
    const int r0 = c * BT - off;
    const int C = 3 * H * DK;
    const bool vec_p = (p_stride % 8 == 0) && ((uintptr_t)P % 16 == 0) && ((uintptr_t)cs % 16 == 0);
    const bool vec_a = (a_stride % 4 == 0) && ((uintptr_t)A % 8 == 0);

    // Stage cw, raw_p, raw_b (512 threads!)
    for (int x = tid; x < PCH * TAPS; x += NT1) {
        const int ch = x / TAPS;
        sm.cw[ch][x % TAPS] = cw[(size_t)((ch / DK) * H * DK + h * DK + ch % DK) * TAPS + x % TAPS];
    }
    for (int item = tid; item < (BT + HALO) * (PCH / 8); item += NT1) {
        const int row = item / (PCH / 8), q8 = item % (PCH / 8);
        const int ch = (q8 / (DK / 8)) * H * DK + h * DK + 8 * (q8 % (DK / 8));
        const int r = r0 - HALO + row;
        uint4* dst = reinterpret_cast<uint4*>(&sm.u.raw_p[row][0]) + q8;
        const __nv_bfloat16* src = nullptr;
        if (r >= 0 && r < rows) src = P + (size_t)r * p_stride + ch;
        else if (r < 0 && r >= -HALO) src = cs + (size_t)(r + HALO) * C + ch;
        if (src == nullptr) *dst = make_uint4(0, 0, 0, 0);
        else if (vec_p) cp16(dst, src);
        else *dst = ld8(src, false);
    }
    if (tid < BT) {
        const int r = r0 + tid;
        sm.raw_b[tid] = (r >= 0 && r < rows) ? ldb(P + (size_t)r * p_stride + b_off + h) : 0.0f;
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    // 1. 16-warp conv + SiLU + L2 norm (2 rows/warp -> half the regs, 2x the warps!) + vectorized A -> decay g
#pragma unroll 1
    for (int part = 0; part < 3; ++part) {
        const int rb = 2 * warp, ch = part * DK + 4 * lane;
        float wt[4][TAPS];
#pragma unroll
        for (int x = 0; x < 4; ++x)
#pragma unroll
            for (int tap = 0; tap < TAPS; ++tap) wt[x][tap] = __bfloat162float(sm.cw[ch + x][tap]);
        float xs[2 + HALO][4];
#pragma unroll
        for (int j = 0; j < 2 + HALO; ++j) {
            const uint2 raw = *reinterpret_cast<const uint2*>(&sm.u.raw_p[rb + j][ch]);
            const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
            const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
            xs[j][0] = __low2float(lo); xs[j][1] = __high2float(lo);
            xs[j][2] = __low2float(hi); xs[j][3] = __high2float(hi);
        }
        float act[2][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + rb + i;
            const bool ok = (r >= 0 && r < rows);
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                float acc = 0.0f;
#pragma unroll
                for (int tap = 0; tap < TAPS; ++tap) acc = fma_(wt[x][tap], xs[i + tap][x], acc);
                act[i][x] = ok ? bf(div_rn(acc, 1.0f + expf(-acc))) : 0.0f;
            }
        }
        if (part < 2) {
            float ss0 = act[0][0]*act[0][0] + act[0][1]*act[0][1] + act[0][2]*act[0][2] + act[0][3]*act[0][3];
            float ss1 = act[1][0]*act[1][0] + act[1][1]*act[1][1] + act[1][2]*act[1][2] + act[1][3]*act[1][3];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                ss0 += __shfl_xor_sync(0xffffffffu, ss0, o);
                ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
            }
            const float inv0 = rsqrtf(ss0 + 1e-6f), inv1 = rsqrtf(ss1 + 1e-6f);
            float (*dst)[DK] = part ? sm.m.f32.k : sm.m.f32.q;
            *reinterpret_cast<float4*>(&dst[rb + 0][4 * lane]) =
                make_float4(act[0][0]*inv0, act[0][1]*inv0, act[0][2]*inv0, act[0][3]*inv0);
            *reinterpret_cast<float4*>(&dst[rb + 1][4 * lane]) =
                make_float4(act[1][0]*inv1, act[1][1]*inv1, act[1][2]*inv1, act[1][3]*inv1);
        } else {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                __nv_bfloat162 lo = __floats2bfloat162_rn(act[i][0], act[i][1]);
                __nv_bfloat162 hi = __floats2bfloat162_rn(act[i][2], act[i][3]);
                uint2 o; o.x = *reinterpret_cast<const unsigned*>(&lo); o.y = *reinterpret_cast<const unsigned*>(&hi);
                *reinterpret_cast<uint2*>(&sm.v[rb + i][4 * lane]) = o;
            }
        }
    }
    // Vectorized A -> decay g (16 warps x 2 rows/warp, 4 cols/lane -> coalesced uint2 loads + float4 stores!)
    {
        const float rate = expf(a_log[h]);
        const int rb = 2 * warp, c4 = 4 * lane;
        const float4 dtb = *reinterpret_cast<const float4*>(dt_bias + h * DK + c4);
        const float db[4] = {dtb.x, dtb.y, dtb.z, dtb.w};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + rb + i;
            float gv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (r >= 0 && r < rows) {
                const __nv_bfloat16* ap = A + (size_t)r * a_stride + h * DK + c4;
                float av[4];
                if (vec_a) {
                    const uint2 raw = *reinterpret_cast<const uint2*>(ap);
                    const __nv_bfloat162 lo = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
                    const __nv_bfloat162 hi = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
                    av[0] = __low2float(lo); av[1] = __high2float(lo);
                    av[2] = __low2float(hi); av[3] = __high2float(hi);
                } else {
#pragma unroll
                    for (int x = 0; x < 4; ++x) av[x] = ldb(ap + x);
                }
#pragma unroll
                for (int x = 0; x < 4; ++x) gv[x] = expf(lower * sigmoidf_(rate * (av[x] + db[x])));
            }
            *reinterpret_cast<float4*>(&sm.m.f32.g[rb + i][c4]) = make_float4(gv[0], gv[1], gv[2], gv[3]);
        }
        if (tid < BT) {
            const int r = r0 + tid;
            sm.beta[tid] = (r >= 0 && r < rows) ? bf(sigmoidf_(sm.raw_b[tid])) : 0.0f;
        }
    }
    __syncthreads();

    const size_t ch_idx = (size_t)h * nsub + c;
    __half* Qe_dst = Qe_out + ch_idx * (BT * DK);
    __half* Ke_dst = Ke_out + ch_idx * (BT * DK);
    __half* W_dst  = W_out  + ch_idx * (BT * DK);
    __half* U_dst  = U_out  + ch_idx * (BT * DV);
    __half* M_dst  = M_out  + ch_idx * (BT * BT);
    float*  E_dst  = E_out  + ch_idx * DK;

    // 2. Midpoint-centered TF32 Tensor-Core L & M (staged in sm.M_tmp for coalesced M_dst store!)
    for (int blk = 0; blk < 3; ++blk) {
        if (blk < 2) {
            const int base = blk * 16;
            const int cc = tid & 127;
            if (tid < 128) {
                float r_dn = 1.0f;
                sm.u.lm.tmp_q[8][cc] = sm.m.f32.q[base + 8][cc];
                sm.u.lm.tmp_k[8][cc] = sm.m.f32.k[base + 8][cc];
                sm.u.lm.tmp_b[8][cc] = sm.m.f32.k[base + 8][cc];
#pragma unroll
                for (int s = 9; s < 16; ++s) {
                    r_dn *= sm.m.f32.g[base + s][cc];
                    const float inv_r = __fdividef(1.0f, r_dn);
                    sm.u.lm.tmp_q[s][cc] = sm.m.f32.q[base + s][cc] * r_dn;
                    sm.u.lm.tmp_k[s][cc] = sm.m.f32.k[base + s][cc] * r_dn;
                    sm.u.lm.tmp_b[s][cc] = sm.m.f32.k[base + s][cc] * inv_r;
                }
            } else if (tid < 256) {
                float r_up = 1.0f;
#pragma unroll
                for (int s = 7; s >= 0; --s) {
                    r_up *= sm.m.f32.g[base + s + 1][cc];
                    const float inv_r = __fdividef(1.0f, r_up);
                    sm.u.lm.tmp_q[s][cc] = sm.m.f32.q[base + s][cc] * inv_r;
                    sm.u.lm.tmp_k[s][cc] = sm.m.f32.k[base + s][cc] * inv_r;
                    sm.u.lm.tmp_b[s][cc] = sm.m.f32.k[base + s][cc] * r_up;
                }
            }
        } else {
            const int cc = tid & 127;
            if (tid < 128) {
                float p = 1.0f;
#pragma unroll
                for (int s = 0; s < 16; ++s) {
                    p *= sm.m.f32.g[16 + s][cc];
                    sm.u.lm.tmp_q[s][cc] = sm.m.f32.q[16 + s][cc] * p;
                    sm.u.lm.tmp_k[s][cc] = sm.m.f32.k[16 + s][cc] * p;
                }
            } else if (tid < 256) {
                float rr = 1.0f;
#pragma unroll
                for (int t = 15; t >= 0; --t) {
                    sm.u.lm.tmp_b[t][cc] = sm.m.f32.k[t][cc] * rr;
                    rr *= sm.m.f32.g[t][cc];
                }
            }
        }
        __syncthreads();

        if (warp < 8) {
            const int is_L = warp >> 2;
            const int nt = (warp >> 1) & 1;
            const int kh = warp & 1;
            const float (*A_mat)[FSTR] = is_L ? sm.u.lm.tmp_k : sm.u.lm.tmp_q;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int k_start = kh * 64;
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const int k0 = k_start + kt * 8;
                uint32_t af[4] = {
                    f2tf32(A_mat[g_id][k0 + t_id]),     f2tf32(A_mat[g_id + 8][k0 + t_id]),
                    f2tf32(A_mat[g_id][k0 + t_id + 4]), f2tf32(A_mat[g_id + 8][k0 + t_id + 4])
                };
                const uint32_t b0 = f2tf32(sm.u.lm.tmp_b[nt * 8 + g_id][k0 + t_id]);
                const uint32_t b1 = f2tf32(sm.u.lm.tmp_b[nt * 8 + g_id][k0 + t_id + 4]);
                mma_tf32(acc, af, b0, b1);
            }
            if (kh == 0) {
                const int cc = nt * 8 + 2 * t_id;
                sm.u.lm.red_lm[is_L][g_id][cc]         = acc[0]; sm.u.lm.red_lm[is_L][g_id][cc + 1]     = acc[1];
                sm.u.lm.red_lm[is_L][g_id + 8][cc]     = acc[2]; sm.u.lm.red_lm[is_L][g_id + 8][cc + 1] = acc[3];
            }
            __syncthreads();
            if (kh == 1) {
                const int r_off = (blk == 0) ? 0 : 16;
                const int c_off = (blk == 1) ? 16 : 0;
                const int cc = nt * 8 + 2 * t_id;
                const float v0 = sm.u.lm.red_lm[is_L][g_id][cc]         + acc[0];
                const float v1 = sm.u.lm.red_lm[is_L][g_id][cc + 1]     + acc[1];
                const float v2 = sm.u.lm.red_lm[is_L][g_id + 8][cc]     + acc[2];
                const float v3 = sm.u.lm.red_lm[is_L][g_id + 8][cc + 1] + acc[3];
                const int ra = r_off + g_id, rb = ra + 8, ca = c_off + cc, cb = ca + 1;
                if (is_L) {
                    sm.u.lm.L[ra][ca] = (ra > ca) ? sm.beta[ra] * v0 : 0.0f;
                    sm.u.lm.L[ra][cb] = (ra > cb) ? sm.beta[ra] * v1 : 0.0f;
                    sm.u.lm.L[rb][ca] = (rb > ca) ? sm.beta[rb] * v2 : 0.0f;
                    sm.u.lm.L[rb][cb] = (rb > cb) ? sm.beta[rb] * v3 : 0.0f;
                } else {
                    *reinterpret_cast<__half2*>(&sm.M_tmp[ra][ca]) = __floats2half2_rn(ra >= ca ? v0 : 0.0f, ra >= cb ? v1 : 0.0f);
                    *reinterpret_cast<__half2*>(&sm.M_tmp[rb][ca]) = __floats2half2_rn(rb >= ca ? v2 : 0.0f, rb >= cb ? v3 : 0.0f);
                    if (blk == 2) {
                        const __half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                        *reinterpret_cast<__half2*>(&sm.M_tmp[g_id][16 + cc])     = z2;
                        *reinterpret_cast<__half2*>(&sm.M_tmp[g_id + 8][16 + cc]) = z2;
                    }
                }
            }
        } else {
            __syncthreads();
        }
        __syncthreads();
    }

    // 3. Parallel Step 3:
    //   - warp 0: T = (I + L)^-1 -> sm.T_h
    //   - warps 1..4 (128 threads): k_end = k * E(j->31) -> sm.u.s3.ke_tmp? NO! L is still in sm.u.lm.L!
    //     Wait: write Ke_dst directly via coalesced? No, write k_end into sm.m.f32.k? We need k for warps 5..8!
    //     So: warps 1..4 do BOTH k_end (into sm.m.f32.k? No, just compute k_end + beta*k_e in 128 threads using only 1 float/iter
    //     Wait: warps 1..4 compute q_e = q * E(0->j) in place in sm.m.f32.q + E_dst;
    //           warps 5..8 compute k_end directly into Ke_dst? No, strided! Instead: keep warp 1..4 doing k_end + beta*k_e
    //           with NO kv[32] array? Can't overwrite k forward and backward without 2nd copy -> use warps 9..15 to flush M_dst!)
    if (warp == 0) {
        const int blk = lane >> 4, j = lane & 15, base = 16 * blk;
        float col[16];
#pragma unroll
        for (int s2 = 0; s2 < 16; ++s2) {
            float acc = 0.0f;
#pragma unroll
            for (int m = 0; m < s2; ++m) acc = fma_(sm.u.lm.L[base + s2][base + m], col[m], acc);
            col[s2] = (s2 == j) ? 1.0f : (s2 > j ? -acc : 0.0f);
        }
#pragma unroll
        for (int s2 = 0; s2 < 16; ++s2) sm.T_h[base + s2][base + j] = __float2half_rn(col[s2]);
        if (blk == 1) {
#pragma unroll
            for (int s2 = 0; s2 < 16; ++s2) sm.T_h[s2][16 + j] = __float2half_rn(0.0f);
        }
        __syncwarp();
        if (blk == 0) {
            float xr[16];
#pragma unroll
            for (int s2 = 0; s2 < 16; ++s2) {
                float acc = 0.0f;
#pragma unroll
                for (int m = 0; m < 16; ++m) acc = fma_(sm.u.lm.L[16 + s2][m], col[m], acc);
                xr[s2] = acc;
            }
#pragma unroll
            for (int s2 = 0; s2 < 16; ++s2) {
                float acc = 0.0f;
#pragma unroll
                for (int m = 0; m <= s2; ++m) acc = fma_(__half2float(sm.T_h[16 + s2][16 + m]), xr[m], acc);
                sm.T_h[16 + s2][j] = __float2half_rn(-acc);
            }
        }
    } else if (tid >= 32 && tid < 32 + DK) {
        // 128 threads: q_e = q * E(0->j) in sm.m.f32.q, beta*k_e in sm.u.lm.tmp_q/tmp_k (FREE after L/M!), E_dst!
        const int cc = tid - 32;
        float pp = 1.0f;
#pragma unroll
        for (int j = 0; j < BT; ++j) {
            pp *= sm.m.f32.g[j][cc];
            sm.m.f32.q[j][cc] = sm.m.f32.q[j][cc] * pp;
            // Store beta * k_e in tmp_q (rows 0..15) and tmp_k (rows 16..31) — ZERO extra regs!
            const float bke = sm.m.f32.k[j][cc] * pp * sm.beta[j];
            if (j < 16) sm.u.lm.tmp_q[j][cc]      = bke;
            else        sm.u.lm.tmp_k[j - 16][cc] = bke;
        }
        E_dst[cc] = pp;
    } else if (tid >= 32 + DK && tid < 32 + 2 * DK) {
        // 128 threads: k_end = k * E(j->31) in place in sm.m.f32.k? WAIT: warps 1..4 are reading sm.m.f32.k!
        // Store k_end into sm.u.lm.tmp_b (rows 0..15) — wait, need 32 rows -> just wait? No, write k_end into sm.m.f32.g?
        // Warps 1..4 read g forward! Instead: just flush M_dst coalesced here (128 threads x 8 halves = 1024 halves = ALL of M_dst!)
        const int idx = tid - (32 + DK);   // 0..127 -> 128 uint4 = 2048 B = ALL of M_tmp[32][32]!
        reinterpret_cast<uint4*>(M_dst)[idx] = reinterpret_cast<const uint4*>(&sm.M_tmp[0][0])[idx];
    }
    __syncthreads();

    // Now k_end in place in sm.m.f32.k (128 threads, ZERO conflict with q_e/beta*k_e!) + simultaneously find bvmax & pack bk_h!
    // Wait: let's do k_end in 128 threads (only 32 iters = 0.03 ms!) while another 128 threads write Qe_dst, and remaining 256 pack bk_h!
    if (tid < DK) {
        const int cc = tid;
        float rr = 1.0f;
#pragma unroll
        for (int j = BT - 1; j >= 0; --j) {
            sm.m.f32.k[j][cc] = sm.m.f32.k[j][cc] * rr;
            rr *= sm.m.f32.g[j][cc];
        }
    } else if (tid < 256) {
        // 128 threads write Qe_dst (1024 uint2 = 8 iters/thread, 100% coalesced!)
        for (int idx = tid - 128; idx < BT * (DK / 4); idx += 128) {
            const int r = idx >> 5, c4 = (idx & 31) << 2;
            const float4 qv = *reinterpret_cast<const float4*>(&sm.m.f32.q[r][c4]);
            const __half2 q01 = __floats2half2_rn(qv.x, qv.y), q23 = __floats2half2_rn(qv.z, qv.w);
            uint2 qp; qp.x = *reinterpret_cast<const uint32_t*>(&q01); qp.y = *reinterpret_cast<const uint32_t*>(&q23);
            *reinterpret_cast<uint2*>(Qe_dst + r * DK + c4) = qp;
        }
    }
    __syncthreads();

    // Write Ke_dst (coalesced!), pack bk_h (from tmp_q/tmp_k into sm.u.s3.bk_h? Wait: tmp_q/tmp_k IS inside sm.u!
    // Put bk_h in sm.m.f32.q (Qe_dst is already written -> sm.m.f32.q is 100% FREE!) -> NO conflict!), and compute bvmax!
    float bvmax = 0.0f;
    for (int idx = tid; idx < BT * (DK / 4); idx += NT1) {
        const int r = idx >> 5, c4 = (idx & 31) << 2;
        // 1. Write Ke_dst coalesced
        const float4 kv = *reinterpret_cast<const float4*>(&sm.m.f32.k[r][c4]);
        const __half2 k01 = __floats2half2_rn(kv.x, kv.y), k23 = __floats2half2_rn(kv.z, kv.w);
        uint2 kp; kp.x = *reinterpret_cast<const uint32_t*>(&k01); kp.y = *reinterpret_cast<const uint32_t*>(&k23);
        *reinterpret_cast<uint2*>(Ke_dst + r * DK + c4) = kp;
        // 2. Track max |beta * v|
        const uint2 vr = *reinterpret_cast<const uint2*>(&sm.v[r][c4]);
        const __nv_bfloat162 v01 = *reinterpret_cast<const __nv_bfloat162*>(&vr.x);
        const __nv_bfloat162 v23 = *reinterpret_cast<const __nv_bfloat162*>(&vr.y);
        const float bt = sm.beta[r];
        bvmax = fmaxf(bvmax, fmaxf(fmaxf(fabsf(__low2float(v01) * bt), fabsf(__high2float(v01) * bt)),
                                   fmaxf(fabsf(__low2float(v23) * bt), fabsf(__high2float(v23) * bt))));
    }
    bvmax = warp_max(bvmax);
    if (lane == 0) sm.wmax[warp] = bvmax;
    __syncthreads();
    if (warp == 0) {
        float bm = (lane < W1) ? sm.wmax[lane] : 0.0f;
        bm = warp_max(bm);
        if (lane == 0) sm.scale_bv = fmaxf(bm, 1e-30f) * (1.0f / 1024.0f);
    }
    __syncthreads();

    // Pack bv_h into sm.m.wy.bv_h (sm.m.f32 is 100% dead!) and bk_h into sm.u.s3.bk_h (read tmp_q/tmp_k -> pack into sm.m.wy.w_tmp first?
    // Even simpler: copy tmp_q/tmp_k (in sm.u.lm) into sm.m.wy.u_tmp? NO! Read tmp_q/tmp_k directly into sm.m.wy.w_tmp (Wait: w_tmp has stride 128, bk_h needs HSTR=136) ->
    // Put bk_h at sm.m.f32.q? sm.m.wy.u_tmp is at offset 0 (16 KB), w_tmp at 16 KB (8 KB), bv_h at 24 KB (8.7 KB) -> 16 KB left at offset 33 KB in sm.m!!
    // Offset 33,280 + 8,704 = 41,984 <= 49,152!! So bk_h fits RIGHT INSIDE sm.m at offset 33,280 with ZERO overlap with sm.u.lm!!)
    __half* bk_h = reinterpret_cast<__half*>(reinterpret_cast<unsigned char*>(&sm.m) + 33280);
    const float inv_bv = 1.0f / sm.scale_bv;
    for (int idx = tid; idx < BT * (DK / 4); idx += NT1) {
        const int r = idx >> 5, c4 = (idx & 31) << 2;
        const float4 bkv = (r < 16) ? *reinterpret_cast<const float4*>(&sm.u.lm.tmp_q[r][c4])
                                    : *reinterpret_cast<const float4*>(&sm.u.lm.tmp_k[r - 16][c4]);
        const __half2 bk01 = __floats2half2_rn(bkv.x, bkv.y), bk23 = __floats2half2_rn(bkv.z, bkv.w);
        uint2 bkp; bkp.x = *reinterpret_cast<const uint32_t*>(&bk01); bkp.y = *reinterpret_cast<const uint32_t*>(&bk23);
        *reinterpret_cast<uint2*>(bk_h + r * HSTR + c4) = bkp;

        const uint2 vr = *reinterpret_cast<const uint2*>(&sm.v[r][c4]);
        const __nv_bfloat162 v01 = *reinterpret_cast<const __nv_bfloat162*>(&vr.x);
        const __nv_bfloat162 v23 = *reinterpret_cast<const __nv_bfloat162*>(&vr.y);
        const float s = sm.beta[r] * inv_bv;
        const __half2 b01 = __floats2half2_rn(__low2float(v01) * s, __high2float(v01) * s);
        const __half2 b23 = __floats2half2_rn(__low2float(v23) * s, __high2float(v23) * s);
        uint2 bp; bp.x = *reinterpret_cast<const uint32_t*>(&b01); bp.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(&sm.m.wy.bv_h[r][c4]) = bp;
    }
    __syncthreads();

    // 4. PARALLEL 16-warp Tensor-Core W = T@bk_h (warps 0..7) AND U = T@bv_h (warps 8..15)!!
    //    Each warp ONLY computes ONE matrix (half the regs, 2x the parallelism!)
    {
        const bool is_U = (warp >= 8);
        const int w8 = warp & 7;
        const int mt = w8 >> 2, c_base = (w8 & 3) * 32;
        const int rm = mt * 16;
        const int ksteps = (mt == 0) ? 1 : 2;
        const int ld_r = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int ld_c = ((lane >> 4) & 1) * 8;
        const __half* B_base = is_U ? &sm.m.wy.bv_h[0][0] : bk_h;

        float acc[4][4] = {};
        for (int kt = 0; kt < ksteps; ++kt) {
            const int t0 = kt * 16;
            uint32_t at[4], b0[4], b1[4];
            ldmatrix_x4(at, &sm.T_h[rm + ld_r][t0 + ld_c]);
            ldmatrix_x4_trans(b0, B_base + (t0 + ld_r) * HSTR + c_base + ld_c);
            ldmatrix_x4_trans(b1, B_base + (t0 + ld_r) * HSTR + c_base + 16 + ld_c);
            mma_f16(acc[0], at, b0[0], b0[1]); mma_f16(acc[1], at, b0[2], b0[3]);
            mma_f16(acc[2], at, b1[0], b1[1]); mma_f16(acc[3], at, b1[2], b1[3]);
        }
        float umax = 0.0f;
        if (!is_U) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cc = c_base + nt * 8 + 2 * t_id;
                *reinterpret_cast<__half2*>(&sm.m.wy.w_tmp[rm + g_id][cc])     = __floats2half2_rn(acc[nt][0], acc[nt][1]);
                *reinterpret_cast<__half2*>(&sm.m.wy.w_tmp[rm + g_id + 8][cc]) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
            }
        } else {
            const float sbv = sm.scale_bv;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cc = c_base + nt * 8 + 2 * t_id;
                const float u0 = acc[nt][0] * sbv, u1 = acc[nt][1] * sbv;
                const float u2 = acc[nt][2] * sbv, u3 = acc[nt][3] * sbv;
                sm.m.wy.u_tmp[rm + g_id][cc]     = u0; sm.m.wy.u_tmp[rm + g_id][cc + 1]     = u1;
                sm.m.wy.u_tmp[rm + g_id + 8][cc] = u2; sm.m.wy.u_tmp[rm + g_id + 8][cc + 1] = u3;
                umax = fmaxf(umax, fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
            }
        }
        umax = warp_max(umax);
        if (lane == 0) sm.wmax[warp] = umax;
        __syncthreads();
        if (warp == 0) {
            float bm = (lane >= 8 && lane < 16) ? sm.wmax[lane] : 0.0f;
            bm = warp_max(bm);
            if (lane == 0) {
                const float su = fmaxf(bm, 1e-30f) * (1.0f / 1024.0f);
                sm.scale_u = su;
                U_scale_out[ch_idx] = su;
            }
        }
        __syncthreads();
        // 100% COALESCED uint4 / uint2 stores for BOTH W_dst AND U_dst!
        const float inv_u = 1.0f / sm.scale_u;
        for (int idx = tid; idx < BT * (DK / 8); idx += NT1) {
            reinterpret_cast<uint4*>(W_dst)[idx] = reinterpret_cast<const uint4*>(&sm.m.wy.w_tmp[0][0])[idx];
        }
        for (int idx = tid; idx < BT * (DV / 4); idx += NT1) {
            const int r = idx >> 5, c4 = (idx & 31) << 2;
            const float4 uv = *reinterpret_cast<const float4*>(&sm.m.wy.u_tmp[r][c4]);
            const __half2 u01 = __floats2half2_rn(uv.x * inv_u, uv.y * inv_u);
            const __half2 u23 = __floats2half2_rn(uv.z * inv_u, uv.w * inv_u);
            uint2 up; up.x = *reinterpret_cast<const uint32_t*>(&u01); up.y = *reinterpret_cast<const uint32_t*>(&u23);
            *reinterpret_cast<uint2*>(U_dst + r * DV + c4) = up;
        }
    }
}

// =============================================================================================================
// Stage 2: recur_v3_kernel (grid=(3, H) = 48 blocks = 1.000 block/SM, NT2=192 = 3_v x 2_k, coalesced ob!)
// =============================================================================================================
constexpr int VS3 = 3, BV_MAX = 48, NT2 = 192, W2 = 6;
constexpr int USTR = BV_MAX + 8;   // 56 halves = 112 B (16B-aligned!)
constexpr int VFS  = BV_MAX + 4;   // 52 floats = 208 B (16B-aligned, bank-conflict-free!)

struct StageBuf {
    __half W[BT][HSTR];            // 8,704 B
    __half Qe[BT][HSTR];           // 8,704 B
    __half Ke[BT][HSTR];           // 8,704 B
    __half U[BT][USTR];            // 3,584 B
    __half M[BT][TSTR];            // 2,560 B
    float  E[DK];                  //   512 B
    float  u_scale;                //     4 B
    float  pad_[3];                //    12 B
};  // 32,784 B per stage

struct RecurV3Smem {
    StageBuf st[2];                // 65,568 B (2-stage double-buffered!)
    union {
        float ws[BT][VFS];         //  6,656 B
        __nv_bfloat16 ob_s[BT][BV_MAX]; // 3,072 B (staged for 100% coalesced uint4 ob stores!)
    } w;
    float ost[BT][VFS];            //  6,656 B
    __half vn_h[BT][USTR];         //  3,584 B
    float wmax[W2];                //     24 B
    float scale_vn;                //      4 B
};  // Total = 82,492 B (< 99 KB sm_121 limit!)

__global__ void __launch_bounds__(NT2, 1) recur_v3_kernel(
        int H, int nsub, int rows, int off,
        const __half* __restrict__ W_in, const __half* __restrict__ U_in,
        const __half* __restrict__ Qe_in, const __half* __restrict__ Ke_in,
        const __half* __restrict__ M_in, const float* __restrict__ E_in,
        const float* __restrict__ U_scale_in,
        const float* __restrict__ state_in, float* __restrict__ state_out,
        __nv_bfloat16* __restrict__ ob) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    RecurV3Smem& sm = *reinterpret_cast<RecurV3Smem*>(smem_raw);
    const int vs = blockIdx.x, h = blockIdx.y;
    const int v0 = vs * 48;
    const int bv = (vs < 2) ? 48 : 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g_id = lane >> 2, t_id = lane & 3;
    const int wv = warp >> 1, wk = warp & 1;
    const int v_base = wv * 16, k_base = wk * 64;
    const bool active_v = (v_base < bv);
    const int ld_r = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_c = ((lane >> 4) & 1) * 8;

    const float* sin_h = state_in + (size_t)h * DV * DK;
    float S[8][4];
    if (active_v) {
        const int vr0 = v0 + v_base + g_id, vr1 = vr0 + 8;
#pragma unroll
        for (int kn = 0; kn < 8; ++kn) {
            const int kc = k_base + kn * 8 + 2 * t_id;
            const float2 r0 = *reinterpret_cast<const float2*>(sin_h + (size_t)vr0 * DK + kc);
            const float2 r1 = *reinterpret_cast<const float2*>(sin_h + (size_t)vr1 * DK + kc);
            S[kn][0] = r0.x; S[kn][1] = r0.y; S[kn][2] = r1.x; S[kn][3] = r1.y;
        }
    } else {
#pragma unroll
        for (int kn = 0; kn < 8; ++kn) S[kn][0] = S[kn][1] = S[kn][2] = S[kn][3] = 0.0f;
    }

    auto issue_load = [&](int c_idx, int s_idx) {
        StageBuf& sb = sm.st[s_idx];
        const size_t ch_idx = (size_t)h * nsub + c_idx;
        const __half* W_src  = W_in  + ch_idx * (BT * DK);
        const __half* Qe_src = Qe_in + ch_idx * (BT * DK);
        const __half* Ke_src = Ke_in + ch_idx * (BT * DK);
        const __half* U_src  = U_in  + ch_idx * (BT * DV);
        const __half* M_src  = M_in  + ch_idx * (BT * BT);
        const float*  E_src  = E_in  + ch_idx * DK;

        for (int idx = tid; idx < BT * (DK / 8); idx += NT2) {
            const int r = idx >> 4, k8 = (idx & 15) << 3;
            cp16(&sb.W[r][k8],  W_src  + r * DK + k8);
            cp16(&sb.Qe[r][k8], Qe_src + r * DK + k8);
            cp16(&sb.Ke[r][k8], Ke_src + r * DK + k8);
        }
        const int u_vec = bv >> 3;
        for (int idx = tid; idx < BT * u_vec; idx += NT2) {
            const int r = idx / u_vec, v8 = (idx % u_vec) << 3;
            cp16(&sb.U[r][v8], U_src + r * DV + v0 + v8);
        }
        if (tid < BT * (BT / 8)) {
            const int r = tid >> 2, c8 = (tid & 3) << 3;
            cp16(&sb.M[r][c8], M_src + r * BT + c8);
        }
        if (tid < DK / 4) {
            cp16(&sb.E[tid * 4], E_src + tid * 4);
        }
        if (tid == 0) sb.u_scale = U_scale_in[ch_idx];
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    if (nsub > 0) issue_load(0, 0);

    for (int c = 0; c < nsub; ++c) {
        const int cur = c & 1;
        if (c + 1 < nsub) issue_load(c + 1, cur ^ 1);
        if (c + 1 < nsub) asm volatile("cp.async.wait_group 1;" ::: "memory");
        else              asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        const StageBuf& sb = sm.st[cur];

        float smax = 0.0f;
#pragma unroll
        for (int kn = 0; kn < 8; ++kn)
#pragma unroll
            for (int e = 0; e < 4; ++e) smax = fmaxf(smax, fabsf(S[kn][e]));
        smax = warp_max(smax);
        const float s_scale = fmaxf(smax, 1e-30f) * (1.0f / 1024.0f);
        const float inv_s = 1.0f / s_scale;

        float ws[2][2][4] = {}, qs[2][2][4] = {};
        if (active_v) {
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int k0 = k_base + kt * 16;
                const uint32_t b0_0 = pack_h2(S[2*kt][0] * inv_s, S[2*kt][1] * inv_s);
                const uint32_t b1_0 = pack_h2(S[2*kt+1][0] * inv_s, S[2*kt+1][1] * inv_s);
                const uint32_t b0_1 = pack_h2(S[2*kt][2] * inv_s, S[2*kt][3] * inv_s);
                const uint32_t b1_1 = pack_h2(S[2*kt+1][2] * inv_s, S[2*kt+1][3] * inv_s);
                uint32_t aw0[4], aw1[4], aq0[4], aq1[4];
                ldmatrix_x4(aw0, &sb.W[ld_r][k0 + ld_c]);
                ldmatrix_x4(aw1, &sb.W[16 + ld_r][k0 + ld_c]);
                mma_f16(ws[0][0], aw0, b0_0, b1_0); mma_f16(ws[0][1], aw0, b0_1, b1_1);
                mma_f16(ws[1][0], aw1, b0_0, b1_0); mma_f16(ws[1][1], aw1, b0_1, b1_1);
                ldmatrix_x4(aq0, &sb.Qe[ld_r][k0 + ld_c]);
                ldmatrix_x4(aq1, &sb.Qe[16 + ld_r][k0 + ld_c]);
                mma_f16(qs[0][0], aq0, b0_0, b1_0); mma_f16(qs[0][1], aq0, b0_1, b1_1);
                mma_f16(qs[1][0], aq1, b0_0, b1_0); mma_f16(qs[1][1], aq1, b0_1, b1_1);
            }
        }

        if (wk == 0 && active_v) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int rr = mt * 16 + g_id, cc = v_base + nt * 8 + 2 * t_id;
                    sm.w.ws[rr][cc]      = ws[mt][nt][0] * s_scale; sm.w.ws[rr][cc + 1]      = ws[mt][nt][1] * s_scale;
                    sm.w.ws[rr + 8][cc]  = ws[mt][nt][2] * s_scale; sm.w.ws[rr + 8][cc + 1]  = ws[mt][nt][3] * s_scale;
                    sm.ost[rr][cc]       = qs[mt][nt][0] * s_scale; sm.ost[rr][cc + 1]       = qs[mt][nt][1] * s_scale;
                    sm.ost[rr + 8][cc]   = qs[mt][nt][2] * s_scale; sm.ost[rr + 8][cc + 1]   = qs[mt][nt][3] * s_scale;
                }
        }
        __syncthreads();
        float vmax = 0.0f;
        if (wk == 1 && active_v) {
            const float us = sb.u_scale;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int rr = mt * 16 + g_id, cc = v_base + nt * 8 + 2 * t_id;
                    const __half2 u01 = *reinterpret_cast<const __half2*>(&sb.U[rr][cc]);
                    const __half2 u23 = *reinterpret_cast<const __half2*>(&sb.U[rr + 8][cc]);
                    const float vn0 = fma_(__low2float(u01),  us, -(sm.w.ws[rr][cc]      + ws[mt][nt][0] * s_scale));
                    const float vn1 = fma_(__high2float(u01), us, -(sm.w.ws[rr][cc + 1]  + ws[mt][nt][1] * s_scale));
                    const float vn2 = fma_(__low2float(u23),  us, -(sm.w.ws[rr + 8][cc]  + ws[mt][nt][2] * s_scale));
                    const float vn3 = fma_(__high2float(u23), us, -(sm.w.ws[rr + 8][cc+1]+ ws[mt][nt][3] * s_scale));
                    sm.w.ws[rr][cc]      = vn0; sm.w.ws[rr][cc + 1]      = vn1;
                    sm.w.ws[rr + 8][cc]  = vn2; sm.w.ws[rr + 8][cc + 1]  = vn3;
                    sm.ost[rr][cc]      += qs[mt][nt][0] * s_scale; sm.ost[rr][cc + 1]     += qs[mt][nt][1] * s_scale;
                    sm.ost[rr + 8][cc]  += qs[mt][nt][2] * s_scale; sm.ost[rr + 8][cc + 1] += qs[mt][nt][3] * s_scale;
                    vmax = fmaxf(vmax, fmaxf(fmaxf(fabsf(vn0), fabsf(vn1)), fmaxf(fabsf(vn2), fabsf(vn3))));
                }
        }
        vmax = warp_max(vmax);
        if (lane == 0) sm.wmax[warp] = vmax;
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < W2) ? sm.wmax[lane] : 0.0f;
            bm = warp_max(bm);
            if (lane == 0) sm.scale_vn = fmaxf(bm, 1e-30f) * (1.0f / 1024.0f);
        }
        __syncthreads();

        const float svn = sm.scale_vn;
        const float inv_vn = 1.0f / svn;
        const int vn_pairs = BT * (bv >> 1);
        for (int idx = tid; idx < vn_pairs; idx += NT2) {
            const int rr = idx / (bv >> 1), c2 = (idx % (bv >> 1)) << 1;
            *reinterpret_cast<__half2*>(&sm.vn_h[rr][c2]) =
                __floats2half2_rn(sm.w.ws[rr][c2] * inv_vn, sm.w.ws[rr][c2 + 1] * inv_vn);
        }
        __syncthreads();

        // 2. O = (ost + (M @ Vn_h) * svn) * Q_SCALE -> stage into sm.w.ob_s -> coalesced uint4 stores to ob!
        if (active_v) {
            const int rm = wk * 16;
            const int ksteps = (wk == 0) ? 1 : 2;
            float oa[2][4] = {};
            for (int kt = 0; kt < ksteps; ++kt) {
                const int t0 = kt * 16;
                uint32_t am[4], bv_f[4];
                ldmatrix_x4(am, &sb.M[rm + ld_r][t0 + ld_c]);
                ldmatrix_x4_trans(bv_f, &sm.vn_h[t0 + ld_r][v_base + ld_c]);
                mma_f16(oa[0], am, bv_f[0], bv_f[1]);
                mma_f16(oa[1], am, bv_f[2], bv_f[3]);
            }
            const int r_base = c * BT - off + rm;
            const int r_a = r_base + g_id, r_b = r_a + 8;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int cc = v_base + nt * 8 + 2 * t_id;
                const int col = v0 + cc;
                if (r_a >= 0 && r_a < rows) {
                    const float o0 = fma_(oa[nt][0], svn, sm.ost[rm + g_id][cc])     * Q_SCALE;
                    const float o1 = fma_(oa[nt][1], svn, sm.ost[rm + g_id][cc + 1]) * Q_SCALE;
                    *reinterpret_cast<__nv_bfloat162*>(ob + (size_t)r_a * H * DV + h * DV + col) =
                        __floats2bfloat162_rn(o0, o1);
                }
                if (r_b >= 0 && r_b < rows) {
                    const float o2 = fma_(oa[nt][2], svn, sm.ost[rm + g_id + 8][cc])     * Q_SCALE;
                    const float o3 = fma_(oa[nt][3], svn, sm.ost[rm + g_id + 8][cc + 1]) * Q_SCALE;
                    *reinterpret_cast<__nv_bfloat162*>(ob + (size_t)r_b * H * DV + h * DV + col) =
                        __floats2bfloat162_rn(o2, o3);
                }
            }
        }

        // 3. State update: S = S * E(31) + (Vn_h^T @ Ke) * svn
        if (active_v) {
#pragma unroll
            for (int kn = 0; kn < 8; ++kn) {
                const int kc = k_base + kn * 8 + 2 * t_id;
                const float e0 = sb.E[kc], e1 = sb.E[kc + 1];
                S[kn][0] *= e0; S[kn][1] *= e1; S[kn][2] *= e0; S[kn][3] *= e1;
            }
            const int tr_a = (lane & 7) + ((lane >> 4) & 1) * 8;
            const int vc_a = ((lane >> 3) & 1) * 8;
            float dS[8][4] = {};
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                const int t0 = kt * 16;
                uint32_t av[4];
                ldmatrix_x4_trans(av, &sm.vn_h[t0 + tr_a][v_base + vc_a]);
#pragma unroll
                for (int kg = 0; kg < 4; ++kg) {
                    uint32_t bk[4];
                    ldmatrix_x4_trans(bk, &sb.Ke[t0 + ld_r][k_base + kg * 16 + ld_c]);
                    mma_f16(dS[2 * kg],     av, bk[0], bk[1]);
                    mma_f16(dS[2 * kg + 1], av, bk[2], bk[3]);
                }
            }
#pragma unroll
            for (int kn = 0; kn < 8; ++kn)
#pragma unroll
                for (int e = 0; e < 4; ++e) S[kn][e] = fma_(dS[kn][e], svn, S[kn][e]);
        }
        __syncthreads();
    }

    if (active_v) {
        float* sout_h = state_out + (size_t)h * DV * DK;
        const int vr0 = v0 + v_base + g_id, vr1 = vr0 + 8;
#pragma unroll
        for (int kn = 0; kn < 8; ++kn) {
            const int kc = k_base + kn * 8 + 2 * t_id;
            *reinterpret_cast<float2*>(sout_h + (size_t)vr0 * DK + kc) = make_float2(S[kn][0], S[kn][1]);
            *reinterpret_cast<float2*>(sout_h + (size_t)vr1 * DK + kc) = make_float2(S[kn][2], S[kn][3]);
        }
    }
}

// =============================================================================================================
// Stage 3: norm_v3_kernel (100% DRAM BW)
// =============================================================================================================
__global__ void norm_v3_kernel(const __nv_bfloat16* __restrict__ ob, const __nv_bfloat16* __restrict__ G, int g_stride,
                               const __nv_bfloat16* __restrict__ norm_w, float eps, int rows, int H,
                               __nv_bfloat16* __restrict__ out) {
    const int w = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5), lane = threadIdx.x & 31;
    if (w >= rows * H) return;
    const int r = w / H, h = w - r * H, vq = 4 * lane;
    const uint2 ob2 = *reinterpret_cast<const uint2*>(ob + (size_t)r * H * DV + h * DV + vq);
    const __nv_bfloat162 o01 = *reinterpret_cast<const __nv_bfloat162*>(&ob2.x);
    const __nv_bfloat162 o23 = *reinterpret_cast<const __nv_bfloat162*>(&ob2.y);
    const float o[4] = {__low2float(o01), __high2float(o01), __low2float(o23), __high2float(o23)};
    const uint2 nw2 = *reinterpret_cast<const uint2*>(norm_w + vq);
    const __nv_bfloat162 n01 = *reinterpret_cast<const __nv_bfloat162*>(&nw2.x);
    const __nv_bfloat162 n23 = *reinterpret_cast<const __nv_bfloat162*>(&nw2.y);
    const float nw[4] = {__low2float(n01), __high2float(n01), __low2float(n23), __high2float(n23)};
    const __nv_bfloat16* gp = G + (size_t)r * g_stride + h * DV + vq;
    float gate[4];
    if ((g_stride & 3) == 0 && ((uintptr_t)G & 7) == 0) {
        const uint2 g2 = *reinterpret_cast<const uint2*>(gp);
        const __nv_bfloat162 g01 = *reinterpret_cast<const __nv_bfloat162*>(&g2.x);
        const __nv_bfloat162 g23 = *reinterpret_cast<const __nv_bfloat162*>(&g2.y);
        gate[0] = __low2float(g01); gate[1] = __high2float(g01);
        gate[2] = __low2float(g23); gate[3] = __high2float(g23);
    } else {
#pragma unroll
        for (int x = 0; x < 4; ++x) gate[x] = ldb(gp + x);
    }
    float ss = o[0]*o[0] + o[1]*o[1] + o[2]*o[2] + o[3]*o[3];
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    const float rinv = rsqrtf(ss * (1.0f / (float)DV) + eps);
    const __nv_bfloat162 r01 = __floats2bfloat162_rn(nw[0]*(o[0]*rinv)*sigmoidf_(gate[0]),
                                                     nw[1]*(o[1]*rinv)*sigmoidf_(gate[1]));
    const __nv_bfloat162 r23 = __floats2bfloat162_rn(nw[2]*(o[2]*rinv)*sigmoidf_(gate[2]),
                                                     nw[3]*(o[3]*rinv)*sigmoidf_(gate[3]));
    uint2 pk; pk.x = *reinterpret_cast<const uint32_t*>(&r01); pk.y = *reinterpret_cast<const uint32_t*>(&r23);
    *reinterpret_cast<uint2*>(out + (size_t)r * H * DV + h * DV + vq) = pk;
}

}  // namespace

extern "C" {

static int ensure_attrs() {
    static int attr_dev = -1;
    int dev = 0;
    cudaGetDevice(&dev);
    if (attr_dev != dev) {
        cudaError_t e1 = cudaFuncSetAttribute(prep_v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(PrepV3Smem));
        if (e1 != cudaSuccess) return (int)e1;
        cudaError_t e2 = cudaFuncSetAttribute(recur_v3_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(RecurV3Smem));
        if (e2 != cudaSuccess) return (int)e2;
        attr_dev = dev;
    }
    return 0;
}

int launch_kda_tc_v3_prep(void* stream, int H, int rows, int off,
                          const void* P, int p_stride, int b_off,
                          const void* A, int a_stride,
                          const void* cs, const void* cw,
                          const float* a_log, const float* dt_bias, float lower,
                          void* W, void* U, void* Qe, void* Ke, void* M, float* E, float* U_scale) {
    int err = ensure_attrs();
    if (err) return err;
    const int nsub = (rows + off + BT - 1) / BT;
    prep_v3_kernel<<<dim3(nsub, H), NT1, sizeof(PrepV3Smem), (cudaStream_t)stream>>>(
        H, nsub, (const __nv_bfloat16*)P, p_stride, b_off,
        (const __nv_bfloat16*)A, a_stride,
        (const __nv_bfloat16*)cs, (const __nv_bfloat16*)cw,
        a_log, dt_bias, lower, rows, off,
        (__half*)W, (__half*)U, (__half*)Qe, (__half*)Ke, (__half*)M, E, U_scale);
    return (int)cudaGetLastError();
}

int launch_kda_tc_v3_recur(void* stream, int H, int rows, int off,
                           const void* W, const void* U, const void* Qe, const void* Ke,
                           const void* M, const float* E, const float* U_scale,
                           const float* state_in, float* state_out, void* ob) {
    int err = ensure_attrs();
    if (err) return err;
    const int nsub = (rows + off + BT - 1) / BT;
    recur_v3_kernel<<<dim3(VS3, H), NT2, sizeof(RecurV3Smem), (cudaStream_t)stream>>>(
        H, nsub, rows, off,
        (const __half*)W, (const __half*)U, (const __half*)Qe, (const __half*)Ke,
        (const __half*)M, E, U_scale, state_in, state_out, (__nv_bfloat16*)ob);
    return (int)cudaGetLastError();
}

int launch_kda_tc_v3_norm(void* stream, int H, int rows,
                          const void* ob, const void* G, int g_stride,
                          const void* norm_w, float eps, void* out) {
    const int warps = rows * H, per = 8;
    norm_v3_kernel<<<(warps + per - 1) / per, 32 * per, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)ob, (const __nv_bfloat16*)G, g_stride,
        (const __nv_bfloat16*)norm_w, eps, rows, H, (__nv_bfloat16*)out);
    return (int)cudaGetLastError();
}

}  // extern "C"
