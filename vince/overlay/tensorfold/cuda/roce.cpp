#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>

void roce_gather_cuda(const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                      int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                      int64_t, int64_t);
void roce_gather_hc_post_cuda(const at::Tensor&, at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t,
                              int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                              int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
void roce_gather_sum_bf16_cuda(const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                               int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                               int64_t, int64_t, int64_t);

void roce_gather_hc_post_bf16_cuda(const at::Tensor&, at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t,
                                   int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                   int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                   int64_t);
void roce_gather_sum_bf16_in16_cuda(const at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t, int64_t, int64_t,
                                    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                                    int64_t, int64_t, int64_t, int64_t, int64_t);

void gather(const at::Tensor& in, at::Tensor out, int64_t shard_packs, int64_t nbytes, int64_t row_packs,
            int64_t recv_base, int64_t flag_base, int64_t send_base, int64_t ctrl, int64_t slot_bytes, int64_t epoch,
            int64_t stage_ctr, int64_t tail_ctr, int64_t poison, int64_t spin_limit, int64_t world, int64_t rank,
            int64_t slots, int64_t flag_stride, int64_t n_hca, int64_t grid, int64_t threads) {
    TORCH_CHECK(in.is_cuda() && out.is_cuda() && in.is_contiguous() && out.is_contiguous(),
                "roce gather: contiguous CUDA tensors");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(in.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "roce gather: 16-byte aligned tensors");
    const at::cuda::CUDAGuard guard(in.device());
    roce_gather_cuda(in, out, shard_packs, nbytes, row_packs, recv_base, flag_base, send_base, ctrl, slot_bytes, epoch,
                     stage_ctr, tail_ctr, poison, spin_limit, world, rank, slots, flag_stride, n_hca, grid, threads);
}

void gather_hc_post(const at::Tensor& in, at::Tensor x, const at::Tensor& post, const at::Tensor& comb,
                    int64_t shard_packs, int64_t nbytes, int64_t d_packs, int64_t recv_base, int64_t flag_base,
                    int64_t send_base, int64_t ctrl, int64_t slot_bytes, int64_t epoch, int64_t stage_ctr,
                    int64_t tail_ctr, int64_t poison, int64_t spin_limit, int64_t world, int64_t rank, int64_t slots,
                    int64_t flag_stride, int64_t n_hca, int64_t grid, int64_t threads) {
    TORCH_CHECK(in.is_cuda() && x.is_cuda() && post.is_cuda() && comb.is_cuda() &&
                in.is_contiguous() && x.is_contiguous() && post.is_contiguous() && comb.is_contiguous(),
                "roce gather_hc_post: contiguous CUDA tensors");
    TORCH_CHECK(in.scalar_type() == at::kFloat && x.scalar_type() == at::kBFloat16 &&
                post.scalar_type() == at::kFloat && comb.scalar_type() == at::kFloat,
                "roce gather_hc_post: fp32 in/post/comb, bf16 x");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(in.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(x.data_ptr()) % 8 == 0, "roce gather_hc_post: alignment");
    const at::cuda::CUDAGuard guard(in.device());
    roce_gather_hc_post_cuda(in, x, post, comb, shard_packs, nbytes, d_packs, recv_base, flag_base, send_base, ctrl,
                             slot_bytes, epoch, stage_ctr, tail_ctr, poison, spin_limit, world, rank, slots,
                             flag_stride, n_hca, grid, threads);
}

void gather_sum_bf16(const at::Tensor& in, at::Tensor out, int64_t shard_packs, int64_t nbytes, int64_t recv_base,
                     int64_t flag_base, int64_t send_base, int64_t ctrl, int64_t slot_bytes, int64_t epoch,
                     int64_t stage_ctr, int64_t tail_ctr, int64_t poison, int64_t spin_limit, int64_t world,
                     int64_t rank, int64_t slots, int64_t flag_stride, int64_t n_hca, int64_t grid, int64_t threads) {
    TORCH_CHECK(in.is_cuda() && out.is_cuda() && in.is_contiguous() && out.is_contiguous(),
                "roce gather_sum_bf16: contiguous CUDA tensors");
    TORCH_CHECK(in.scalar_type() == at::kFloat && out.scalar_type() == at::kBFloat16,
                "roce gather_sum_bf16: fp32 in, bf16 out");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(in.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(out.data_ptr()) % 8 == 0, "roce gather_sum_bf16: alignment");
    const at::cuda::CUDAGuard guard(in.device());
    roce_gather_sum_bf16_cuda(in, out, shard_packs, nbytes, recv_base, flag_base, send_base, ctrl, slot_bytes, epoch,
                              stage_ctr, tail_ctr, poison, spin_limit, world, rank, slots, flag_stride, n_hca, grid,
                              threads);
}


void gather_hc_post_bf16(const at::Tensor& in, at::Tensor x, const at::Tensor& post, const at::Tensor& comb,
                         int64_t wire_packs, int64_t wire_bytes, int64_t d_wp, int64_t recv_base, int64_t flag_base,
                         int64_t send_base, int64_t ctrl, int64_t slot_bytes, int64_t epoch, int64_t stage_ctr,
                         int64_t tail_ctr, int64_t poison, int64_t spin_limit, int64_t world, int64_t rank,
                         int64_t slots, int64_t flag_stride, int64_t n_hca, int64_t grid, int64_t threads) {
    TORCH_CHECK(in.is_cuda() && x.is_cuda() && post.is_cuda() && comb.is_cuda() &&
                in.is_contiguous() && x.is_contiguous() && post.is_contiguous() && comb.is_contiguous(),
                "roce gather_hc_post_bf16: contiguous CUDA tensors");
    TORCH_CHECK(in.scalar_type() == at::kFloat && x.scalar_type() == at::kBFloat16 &&
                post.scalar_type() == at::kFloat && comb.scalar_type() == at::kFloat,
                "roce gather_hc_post_bf16: fp32 in/post/comb, bf16 x");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(in.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "roce gather_hc_post_bf16: 16B alignment");
    const at::cuda::CUDAGuard guard(in.device());
    roce_gather_hc_post_bf16_cuda(in, x, post, comb, wire_packs, wire_bytes, d_wp, recv_base, flag_base, send_base,
                                  ctrl, slot_bytes, epoch, stage_ctr, tail_ctr, poison, spin_limit, world, rank, slots,
                                  flag_stride, n_hca, grid, threads);
}

void gather_sum_bf16_in16(const at::Tensor& in, at::Tensor out, int64_t wire_packs, int64_t wire_bytes,
                          int64_t recv_base, int64_t flag_base, int64_t send_base, int64_t ctrl, int64_t slot_bytes,
                          int64_t epoch, int64_t stage_ctr, int64_t tail_ctr, int64_t poison, int64_t spin_limit,
                          int64_t world, int64_t rank, int64_t slots, int64_t flag_stride, int64_t n_hca, int64_t grid,
                          int64_t threads) {
    TORCH_CHECK(in.is_cuda() && out.is_cuda() && in.is_contiguous() && out.is_contiguous(),
                "roce gather_sum_bf16_in16: contiguous CUDA tensors");
    TORCH_CHECK(in.scalar_type() == at::kFloat && out.scalar_type() == at::kBFloat16,
                "roce gather_sum_bf16_in16: fp32 in, bf16 out");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(in.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "roce gather_sum_bf16_in16: 16B alignment");
    const at::cuda::CUDAGuard guard(in.device());
    roce_gather_sum_bf16_in16_cuda(in, out, wire_packs, wire_bytes, recv_base, flag_base, send_base, ctrl, slot_bytes,
                                   epoch, stage_ctr, tail_ctr, poison, spin_limit, world, rank, slots, flag_stride,
                                   n_hca, grid, threads);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gather", &gather, "one-shot RoCE all-gather (b12x's RoCEnante protocol)");
    m.def("gather_hc_post", &gather_hc_post, "fused one-shot RoCE all-gather + mHC hc_post");
    m.def("gather_sum_bf16", &gather_sum_bf16, "fused one-shot RoCE all-gather + rank-ordered fp32 sum -> bf16");
    m.def("gather_hc_post_bf16", &gather_hc_post_bf16, "bf16-wire one-shot RoCE all-gather + mHC hc_post");
    m.def("gather_sum_bf16_in16", &gather_sum_bf16_in16, "bf16-wire one-shot RoCE all-gather + sum -> bf16");
}
