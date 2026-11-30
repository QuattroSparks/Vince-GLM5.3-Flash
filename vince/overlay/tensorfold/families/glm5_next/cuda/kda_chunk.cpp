#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void kda_chunk_cuda(const at::Tensor&, int64_t, int64_t, const at::Tensor&, int64_t, const at::Tensor&, int64_t,
                    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                    const at::Tensor&, double, double, int64_t, int64_t, at::Tensor&, at::Tensor&, int64_t);
#include <ATen/cuda/CUDAContext.h>
extern "C" {
int launch_kda_tc_v3_prep(void*, int, int, int, const void*, int, int, const void*, int, const void*, const void*,
                          const float*, const float*, float, void*, void*, void*, void*, void*, float*, float*);
int launch_kda_tc_v3_recur(void*, int, int, int, const void*, const void*, const void*, const void*, const void*,
                           const float*, const float*, const float*, float*, void*);
int launch_kda_tc_v3_norm(void*, int, int, const void*, const void*, int, const void*, float, void*);
}

static void check(const at::Tensor& x, at::ScalarType t, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == t, name, ": expected a CUDA tensor of the right dtype");
}

// A prompt chunk of ``rows`` rows whose first row sits ``off`` rows into its 32-row sub-chunk (kda_chunk.cu).
void chain(const at::Tensor& P, int64_t p_stride, int64_t b_off, const at::Tensor& A, int64_t a_stride,
           const at::Tensor& G, int64_t g_stride, const at::Tensor& cs, const at::Tensor& cw,
           const at::Tensor& state_in, const at::Tensor& a_log, const at::Tensor& dt_bias, const at::Tensor& norm_w,
           double eps, double lower, int64_t rows, int64_t off, at::Tensor out, at::Tensor state_out, int64_t vsplit) {
    check(P, at::kBFloat16, "P");
    check(A, at::kBFloat16, "A");
    check(G, at::kBFloat16, "G");
    check(cs, at::kBFloat16, "conv state");
    check(cw, at::kBFloat16, "conv weight");
    check(state_in, at::kFloat, "state");
    check(state_out, at::kFloat, "state out");
    check(a_log, at::kFloat, "A_log");
    check(dt_bias, at::kFloat, "dt_bias");
    check(norm_w, at::kBFloat16, "norm");
    check(out, at::kBFloat16, "out");
    TORCH_CHECK(cs.is_contiguous() && cw.is_contiguous() && state_in.is_contiguous() && state_out.is_contiguous() &&
                out.is_contiguous() && a_log.is_contiguous() && dt_bias.is_contiguous() && norm_w.is_contiguous(),
                "conv state, conv weight, states, out and the per-head weights must be contiguous");
    TORCH_CHECK(P.stride(1) == 1 && A.stride(1) == 1 && G.stride(1) == 1, "rows must be contiguous along channels");
    const int64_t H = a_log.numel();
    TORCH_CHECK(dt_bias.numel() == H * 128 && norm_w.numel() == 128, "dt_bias [H*128], norm [128]");
    TORCH_CHECK(cw.size(0) == 3 * H * 128 && cw.size(1) == 4 && cs.size(0) == 3 && cs.size(1) == 3 * H * 128,
                "4-tap convolutions of 3 x H x 128 channels");
    TORCH_CHECK(state_in.numel() == H * 128 * 128 && state_out.numel() == H * 128 * 128, "states [H, 128, 128]");
    TORCH_CHECK(state_in.data_ptr() != state_out.data_ptr(), "state_out must not alias state_in");
    TORCH_CHECK(rows >= 1 && P.size(0) >= rows && A.size(0) >= rows && G.size(0) >= rows && out.size(0) >= rows,
                "rows");
    TORCH_CHECK(off >= 0 && off < 32, "off");
    c10::cuda::CUDAGuard guard(P.device());
    kda_chunk_cuda(P, p_stride, b_off, A, a_stride, G, g_stride, cs, cw, state_in, a_log, dt_bias, norm_w, eps, lower,
                   rows, off, out, state_out, vsplit);
}

#ifdef KDA_PROF
void kda_chunk_prof(at::Tensor&);
void prof(at::Tensor out) { kda_chunk_prof(out); }
#endif

void chain_tc(const at::Tensor& P, int64_t p_stride, int64_t b_off, const at::Tensor& A, int64_t a_stride,
              const at::Tensor& G, int64_t g_stride, const at::Tensor& cs, const at::Tensor& cw,
              const at::Tensor& state_in, const at::Tensor& a_log, const at::Tensor& dt_bias, const at::Tensor& norm_w,
              double eps, double lower, int64_t rows, int64_t off, at::Tensor out, at::Tensor state_out,
              at::Tensor W, at::Tensor U, at::Tensor Qe, at::Tensor Ke, at::Tensor M, at::Tensor E,
              at::Tensor U_scale, at::Tensor ob) {
    check(P, at::kBFloat16, "P");
    check(A, at::kBFloat16, "A");
    check(G, at::kBFloat16, "G");
    check(cs, at::kBFloat16, "conv state");
    check(cw, at::kBFloat16, "conv weight");
    check(state_in, at::kFloat, "state");
    check(state_out, at::kFloat, "state out");
    check(a_log, at::kFloat, "A_log");
    check(dt_bias, at::kFloat, "dt_bias");
    check(norm_w, at::kBFloat16, "norm");
    check(out, at::kBFloat16, "out");
    TORCH_CHECK(cs.is_contiguous() && cw.is_contiguous() && state_in.is_contiguous() && state_out.is_contiguous() &&
                out.is_contiguous() && a_log.is_contiguous() && dt_bias.is_contiguous() && norm_w.is_contiguous(),
                "conv state, conv weight, states, out and per-head weights must be contiguous");
    TORCH_CHECK(P.stride(1) == 1 && A.stride(1) == 1 && G.stride(1) == 1, "rows must be contiguous along channels");
    const int64_t H = a_log.numel();
    TORCH_CHECK(dt_bias.numel() == H * 128 && norm_w.numel() == 128, "dt_bias [H*128], norm [128]");
    TORCH_CHECK(cw.size(0) == 3 * H * 128 && cw.size(1) == 4 && cs.size(0) == 3 && cs.size(1) == 3 * H * 128,
                "4-tap convolutions of 3 x H x 128 channels");
    TORCH_CHECK(state_in.numel() == H * 128 * 128 && state_out.numel() == H * 128 * 128, "states [H, 128, 128]");
    TORCH_CHECK(state_in.data_ptr() != state_out.data_ptr(), "state_out must not alias state_in");
    TORCH_CHECK(rows >= 1 && P.size(0) >= rows && A.size(0) >= rows && G.size(0) >= rows && out.size(0) >= rows, "rows");
    TORCH_CHECK(off >= 0 && off < 32, "off");
    c10::cuda::CUDAGuard guard(P.device());
    auto s = at::cuda::getCurrentCUDAStream().stream();
    int err = launch_kda_tc_v3_prep(s, (int)H, (int)rows, (int)off, P.data_ptr(), (int)p_stride, (int)b_off,
                                    A.data_ptr(), (int)a_stride, cs.data_ptr(), cw.data_ptr(), a_log.data_ptr<float>(),
                                    dt_bias.data_ptr<float>(), (float)lower, W.data_ptr(), U.data_ptr(), Qe.data_ptr(),
                                    Ke.data_ptr(), M.data_ptr(), E.data_ptr<float>(), U_scale.data_ptr<float>());
    TORCH_CHECK(err == 0, "kda_tc_prep CUDA error: ", err);
    err = launch_kda_tc_v3_recur(s, (int)H, (int)rows, (int)off, W.data_ptr(), U.data_ptr(), Qe.data_ptr(), Ke.data_ptr(),
                                 M.data_ptr(), E.data_ptr<float>(), U_scale.data_ptr<float>(),
                                 state_in.data_ptr<float>(), state_out.data_ptr<float>(), ob.data_ptr());
    TORCH_CHECK(err == 0, "kda_tc_recur CUDA error: ", err);
    err = launch_kda_tc_v3_norm(s, (int)H, (int)rows, ob.data_ptr(), G.data_ptr(), (int)g_stride,
                                norm_w.data_ptr(), (float)eps, out.data_ptr());
    TORCH_CHECK(err == 0, "kda_tc_norm CUDA error: ", err);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("chain", &chain);
    m.def("chain_tc", &chain_tc);
#ifdef KDA_PROF
    m.def("prof", &prof);
#endif
}
