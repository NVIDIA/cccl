// SPDX-FileCopyrightText: Copyright (c) 2011-2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#include <cub/detail/choose_offset.cuh>
#include <cub/device/device_adjacent_difference.cuh>

#include <thrust/device_vector.h>

#include <cuda/__runtime/api_wrapper.h>
#include <cuda/std/__functional/operations.h>
#include <cuda/std/limits>

#include <cstddef>
#include <cstdint>

#include <nvbench_helper.cuh>

#if !TUNE_BASE
#  include <cub/block/block_load.cuh>
#  include <cub/block/block_store.cuh>
#  include <cub/device/dispatch/tuning/tuning_adjacent_difference.cuh>
#  include <cub/thread/thread_load.cuh>

#  include <cuda/__device/compute_capability.h>
#  include <cuda/__execution/tune.h>

#  include "../verify.cuh"
#endif // !TUNE_BASE

// %RANGE% TUNE_ITEMS_PER_THREAD ipt 7:24:1
// %RANGE% TUNE_THREADS_PER_BLOCK tpb 128:1024:32

#if !TUNE_BASE
struct policy_selector_t
{
  [[nodiscard]] _CCCL_HOST_DEVICE constexpr auto operator()(cuda::compute_capability) const
    -> cub::AdjacentDifferencePolicy
  {
    return {TUNE_THREADS_PER_BLOCK,
            TUNE_ITEMS_PER_THREAD,
            cub::BLOCK_LOAD_WARP_TRANSPOSE,
            cub::LOAD_CA,
            cub::BLOCK_STORE_WARP_TRANSPOSE};
  }
};

template <class T>
struct is_correct_difference
{
  const T* in;
  const T* out;

  [[nodiscard]] _CCCL_HOST_DEVICE bool operator()(std::size_t i) const
  {
    return out[i] == (i == 0 ? in[0] : in[i] - in[i - 1]);
  }
};
#endif // !TUNE_BASE

template <class T, class OffsetT>
void left(nvbench::state& state, nvbench::type_list<T, OffsetT>)
{
  using input_it_t      = const T*;
  using output_it_t     = T*;
  using difference_op_t = ::cuda::std::minus<>;
  using offset_t        = cub::detail::choose_offset_t<OffsetT>;

  const auto elements = static_cast<std::size_t>(state.get_int64("Elements{io}"));
  // Keep signed differences representable for both the benchmark and its reference.
  constexpr T bound           = (cuda::std::numeric_limits<T>::max)() / 2;
  thrust::device_vector<T> in = generate(elements, bit_entropy::_1_000, -bound, bound);
#if TUNE_BASE
  thrust::device_vector<T> out(elements, thrust::no_init);
#else
  // Use a value outside the range of valid differences to detect unwritten elements.
  thrust::device_vector<T> out(elements, (cuda::std::numeric_limits<T>::min)());
#endif

  input_it_t d_in   = thrust::raw_pointer_cast(in.data());
  output_it_t d_out = thrust::raw_pointer_cast(out.data());

  state.add_element_count(elements);
  state.add_global_memory_reads<T>(elements);
  state.add_global_memory_writes<T>(elements);

  caching_allocator_t alloc;
  const auto run = [&](nvbench::launch& launch) {
    auto env = cub_bench_env(
      alloc,
      launch
#if !TUNE_BASE
      ,
      cuda::execution::tune(policy_selector_t{})
#endif // !TUNE_BASE
    );
    _CCCL_TRY_RUNTIME_API(
      cub::DeviceAdjacentDifference::SubtractLeftCopy,
      "SubtractLeftCopy failed",
      d_in,
      d_out,
      static_cast<offset_t>(elements),
      difference_op_t{},
      env);
  };

#if !TUNE_BASE
  verify_tuning(state, run, elements, is_correct_difference<T>{d_in, d_out});
#endif // !TUNE_BASE
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, run);
}

using types = nvbench::type_list<int32_t>;

NVBENCH_BENCH_TYPES(left, NVBENCH_TYPE_AXES(types, offset_types))
  .set_name("base")
  .set_type_axes_names({"T{ct}", "OffsetT{ct}"})
  .add_int64_power_of_two_axis("Elements{io}", nvbench::range(16, 28, 4));
