#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void hc_partial_cuda(const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t);
void hc_finish_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                    at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, double, double, int64_t, int64_t);
void router_sum_topk_cuda(const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, double,
                          int64_t, bool);
void combine_sy_f32_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, int64_t, int64_t,
                         int64_t);
void group_sums_f32_cuda(const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t);
void swiglu_pdl_cuda(const at::Tensor&, at::Tensor&, at::Tensor&, int64_t, int64_t, double);
void rmsnorm_pdl_cuda(const at::Tensor&, const at::Tensor&, at::Tensor&, const c10::optional<at::Tensor>&, int64_t,
                      int64_t, int64_t, int64_t, double);
void dconv_pdl_cuda(const at::Tensor&, const at::Tensor&, const at::Tensor&, const c10::optional<at::Tensor>&,
                    at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);

void hc_partial(const at::Tensor& x, const at::Tensor& fn, at::Tensor part, int64_t rows) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.size(1) == 16384,
                "hc_partial: x [rows, 16384] bf16, contiguous");
    TORCH_CHECK(fn.is_cuda() && fn.scalar_type() == at::kBFloat16 && fn.is_contiguous() && fn.size(0) == 24 &&
                fn.size(1) == 16384, "hc_partial: fn [24, 16384] bf16");
    TORCH_CHECK(part.is_cuda() && part.scalar_type() == at::kFloat && part.is_contiguous() &&
                part.numel() >= rows * 16 * 32, "hc_partial: part [rows, 16, 32] fp32");
    TORCH_CHECK(rows >= 1 && x.size(0) >= rows, "hc_partial: rows");
    c10::cuda::CUDAGuard guard(x.device());
    hc_partial_cuda(x, fn, part, rows);
}

void hc_finish(const at::Tensor& x, const at::Tensor& part, const at::Tensor& base, const at::Tensor& scale,
               const at::Tensor& nw, at::Tensor out, at::Tensor xs, at::Tensor post, at::Tensor comb,
               double eps_norm, double hc_eps, int64_t iters, int64_t rows) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && out.is_contiguous() && xs.is_contiguous() &&
                post.is_contiguous() && comb.is_contiguous() && part.is_contiguous(), "hc_finish: contiguous");
    c10::cuda::CUDAGuard guard(x.device());
    hc_finish_cuda(x, part, base, scale, nw, out, xs, post, comb, eps_norm, hc_eps, iters, rows);
}

void router_sum_topk(const at::Tensor& part, const at::Tensor& bias, at::Tensor pick, at::Tensor wts,
                     int64_t rows, int64_t ks, double scale, int64_t top_k, bool norm) {
    TORCH_CHECK(part.is_cuda() && part.is_contiguous() && bias.is_contiguous() && pick.is_contiguous() &&
                wts.is_contiguous(), "router_sum_topk: contiguous");
    c10::cuda::CUDAGuard guard(part.device());
    router_sum_topk_cuda(part, bias, pick, wts, rows, ks, scale, top_k, norm);
}

void combine_sy_f32(const at::Tensor& y, const at::Tensor& sy, const at::Tensor& wts, at::Tensor out,
                    int64_t rows, int64_t D, int64_t slots) {
    TORCH_CHECK(y.is_cuda() && y.is_contiguous() && sy.is_contiguous() && wts.is_contiguous() && out.is_contiguous(),
                "combine_sy_f32: contiguous");
    c10::cuda::CUDAGuard guard(y.device());
    combine_sy_f32_cuda(y, sy, wts, out, rows, D, slots);
}

void group_sums_f32(const at::Tensor& x, at::Tensor xs, int64_t rows, int64_t x_stride, int64_t K) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && xs.is_contiguous() && K % 64 == 0,
                "group_sums_f32: shapes");
    c10::cuda::CUDAGuard guard(x.device());
    group_sums_f32_cuda(x, xs, rows, x_stride, K);
}

void swiglu_pdl(const at::Tensor& gu, at::Tensor out, at::Tensor xs, int64_t rows, int64_t W, double limit) {
    TORCH_CHECK(gu.is_cuda() && gu.is_contiguous() && out.is_contiguous() && xs.is_contiguous() && W % 64 == 0,
                "swiglu_pdl: shapes");
    c10::cuda::CUDAGuard guard(gu.device());
    swiglu_pdl_cuda(gu, out, xs, rows, W, limit);
}

void rmsnorm_pdl(const at::Tensor& x, const at::Tensor& w, at::Tensor out, const c10::optional<at::Tensor>& xs,
                 int64_t rows, int64_t x_stride, int64_t o_stride, int64_t D, double eps) {
    TORCH_CHECK(x.is_cuda() && w.is_contiguous() && D % 64 == 0 && D <= 8192 && x_stride % 8 == 0 && o_stride % 8 == 0,
                "rmsnorm_pdl: shapes");
    c10::cuda::CUDAGuard guard(x.device());
    rmsnorm_pdl_cuda(x, w, out, xs, rows, x_stride, o_stride, D, eps);
}

void dconv_pdl(const at::Tensor& x, const at::Tensor& dyn, const at::Tensor& base,
               const c10::optional<at::Tensor>& res, at::Tensor out, int64_t rows, int64_t D, int64_t G,
               int64_t GS, int64_t branch, int64_t seg) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && dyn.is_contiguous() && base.is_contiguous() && out.is_contiguous()
                && D % 2 == 0, "dconv_pdl: shapes");
    c10::cuda::CUDAGuard guard(x.device());
    dconv_pdl_cuda(x, dyn, base, res, out, rows, D, G, GS, branch, seg);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hc_partial", &hc_partial);
    m.def("hc_finish", &hc_finish);
    m.def("router_sum_topk", &router_sum_topk);
    m.def("combine_sy_f32", &combine_sy_f32);
    m.def("group_sums_f32", &group_sums_f32);
    m.def("swiglu_pdl", &swiglu_pdl);
    m.def("rmsnorm_pdl", &rmsnorm_pdl);
    m.def("dconv_pdl", &dconv_pdl);
}
