#include <ATen/native/cuda/fused_adamw_impl.cuh>

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <ATen/native/ForeachUtils.h>
#include <ATen/native/cuda/fused_adam_utils.cuh>
#include <curand_kernel.h>
#include <mutex>

namespace at::native {

namespace {

struct StochasticSecondMoment {
  at::PhiloxCudaState rng;

  // A tensor list can span launches. Each launch reuses the same thread IDs.
  void prepare_launch() {
    auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
        std::nullopt, at::cuda::detail::getDefaultCUDAGenerator());
    static_assert(kChunkSize % (kBlockSize * kILP) == 0);
    std::lock_guard<std::mutex> lock(gen->mutex_);
    rng = gen->philox_cuda_state(kChunkSize / kBlockSize);
  }

  struct Rounder {
    curandStatePhilox4_32_10_t state;

    C10_DEVICE float operator()(float value) {
      // Add uniform noise to the discarded 16 bits before truncation.
      // Preserve infinities and NaNs, including NaNs with only low payload bits.
      const auto noise = curand(&state) >> 16;
      if (!std::isfinite(value)) {
        return value;
      }
      return __uint_as_float((__float_as_uint(value) + noise) & 0xffff0000u);
    }
  };

  C10_DEVICE Rounder make_rounder() const {
    auto [seed, offset] = at::cuda::philox::unpack(rng);
    Rounder rounder;
    curand_init(
        seed, blockIdx.x * blockDim.x + threadIdx.x, offset, &rounder.state);
    return rounder;
  }
};

} // namespace

// As in _fused_adamw_, the caller increments state_steps before the update.
void _fused_adamw_sr_cuda_(
    at::TensorList params,
    at::TensorList grads,
    at::TensorList exp_avgs,
    at::TensorList exp_avg_sqs,
    at::TensorList state_steps,
    double lr,
    double beta1,
    double beta2,
    double weight_decay,
    double eps,
    bool maximize) {
  TORCH_CHECK(
      !params.empty() && grads.size() == params.size() &&
          exp_avgs.size() == params.size() && exp_avg_sqs.size() == params.size() &&
          state_steps.size() == params.size(),
      "_fused_adamw_sr_ expects nonempty tensor lists of equal length");
  TORCH_CHECK(
      params[0].is_cuda() && params[0].scalar_type() == kBFloat16 &&
          check_fast_path_restrictions({params, grads, exp_avgs, exp_avg_sqs}),
      "_fused_adamw_sr_ expects dense BF16 CUDA tensors with matching "
      "devices, sizes and strides");
  for (const auto& step : state_steps) {
    TORCH_CHECK(
        step.device() == params[0].device() && step.scalar_type() == kFloat &&
            step.layout() == kStrided && step.numel() == 1,
        "_fused_adamw_sr_ expects one FP32 step per parameter on the same device");
  }

  const c10::cuda::CUDAGuard guard(params[0].device());
  std::vector<std::vector<Tensor>> lists{
      params.vec(), grads.vec(), exp_avgs.vec(), exp_avg_sqs.vec()};
  using Functor = FusedAdamMathFunctor<
      BFloat16,
      4,
      ADAM_MODE::ADAMW,
      false,
      StochasticSecondMoment>;
  multi_tensor_apply_for_fused_optimizer<4>(
      lists,
      state_steps,
      Functor{},
      static_cast<const float*>(nullptr),
      lr,
      beta1,
      beta2,
      weight_decay,
      eps,
      maximize,
      static_cast<const float*>(nullptr),
      static_cast<const float*>(nullptr));
}


void _fused_adamw_cuda_impl_(
    at::TensorList params,
    at::TensorList grads,
    at::TensorList exp_avgs,
    at::TensorList exp_avg_sqs,
    at::TensorList state_steps,
    const double lr,
    const double beta1,
    const double beta2,
    const double weight_decay,
    const double eps,
    const bool maximize,
    const std::optional<at::Tensor>& grad_scale,
    const std::optional<at::Tensor>& found_inf) {
  _fused_adam_cuda_impl_common<ADAM_MODE::ADAMW, /*amsgrad=*/false>(
      params,
      grads,
      exp_avgs,
      exp_avg_sqs,
      /*max_exp_avg_sqs=*/{},
      state_steps,
      /*lr_ptr=*/nullptr,
      lr,
      beta1,
      beta2,
      weight_decay,
      eps,
      maximize,
      grad_scale,
      found_inf);
}

// The following overload simply has a Tensor lr
void _fused_adamw_cuda_impl_(
    at::TensorList params,
    at::TensorList grads,
    at::TensorList exp_avgs,
    at::TensorList exp_avg_sqs,
    at::TensorList state_steps,
    const at::Tensor& lr,
    const double beta1,
    const double beta2,
    const double weight_decay,
    const double eps,
    const bool maximize,
    const std::optional<at::Tensor>& grad_scale,
    const std::optional<at::Tensor>& found_inf) {
  _fused_adam_cuda_impl_common<ADAM_MODE::ADAMW, /*amsgrad=*/false>(
      params,
      grads,
      exp_avgs,
      exp_avg_sqs,
      /*max_exp_avg_sqs=*/{},
      state_steps,
      /*lr_ptr=*/lr.const_data_ptr<float>(),
      /*lr=*/1.0,
      beta1,
      beta2,
      weight_decay,
      eps,
      maximize,
      grad_scale,
      found_inf);
}

} // namespace at::native
