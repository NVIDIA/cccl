// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#define CCCL_IGNORE_DEPRECATED_API

#include <cub/device/device_scan.cuh>

#include <thrust/iterator/transform_input_output_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>

#include <nvbench_helper.cuh>

#include "iterators.cuh"

// Inclusive sum of a counting or constant input, written through an output adaptor. transform_output_iterator only
// stores, so its base is the result buffer. transform_input_output_iterator applies plus_one on write and leaves the
// stored value unchanged when read.
struct cuda_transform_output_policy
{
  template <class ValueType, class OutIt>
  static auto wrap(OutIt out)
  {
    return cuda::make_transform_output_iterator(out, synthesizing_plus_one_t<ValueType>{});
  }
};

struct thrust_transform_output_policy
{
  template <class ValueType, class OutIt>
  static auto wrap(OutIt out)
  {
    return thrust::make_transform_output_iterator(out, synthesizing_plus_one_t<ValueType>{});
  }
};

struct cuda_transform_input_output_policy
{
  template <class ValueType, class OutIt>
  static auto wrap(OutIt out)
  {
    return cuda::make_transform_input_output_iterator(
      out, synthesizing_identity_t<ValueType>{}, synthesizing_plus_one_t<ValueType>{});
  }
};

struct thrust_transform_input_output_policy
{
  template <class ValueType, class OutIt>
  static auto wrap(OutIt out)
  {
    return thrust::make_transform_input_output_iterator(
      out, synthesizing_identity_t<ValueType>{}, synthesizing_plus_one_t<ValueType>{});
  }
};

using synthesizing_cuda_base_inputs =
  typename synthesizing_concat_inputs<synthesizing_inputs_for_t<cuda_counting_t>,
                                      synthesizing_inputs_for_t<cuda_constant_t>>::type;

using synthesizing_thrust_base_inputs =
  typename synthesizing_concat_inputs<synthesizing_inputs_for_t<thrust_counting_t>,
                                      synthesizing_inputs_for_t<thrust_constant_t>>::type;

template <class OutputPolicy, class Input>
void scan_wrapped_output(nvbench::state& state, nvbench::type_list<Input>)
try
{
  const auto elements = static_cast<std::size_t>(state.get_int64("Elements{io}"));
  auto input          = Input::make(static_cast<::cuda::std::int64_t>(elements));
  using value_t       = cub::detail::it_value_t<decltype(input)>;
  auto buffer         = synthesizing_make_output<value_t>(elements);
  auto output         = OutputPolicy::template wrap<value_t>(buffer.begin());

  state.add_element_count(elements);
  state.add_global_memory_writes<value_t>(elements);

  caching_allocator_t alloc;
  state.exec(nvbench::exec_tag::gpu | nvbench::exec_tag::no_batch, [&](nvbench::launch& launch) {
    auto env = cub_bench_env(alloc, launch);
    _CCCL_TRY_RUNTIME_API(
      cub::DeviceScan::InclusiveSum,
      "InclusiveSum failed",
      input,
      output,
      static_cast<::cuda::std::int64_t>(elements),
      env);
  });
}
catch (const std::bad_alloc&)
{
  state.skip("Skipping: out of memory.");
}

template <class Input>
void cuda_counting_constant_transform_output(nvbench::state& state, nvbench::type_list<Input> inputs)
{
  scan_wrapped_output<cuda_transform_output_policy>(state, inputs);
}

template <class Input>
void thrust_counting_constant_transform_output(nvbench::state& state, nvbench::type_list<Input> inputs)
{
  scan_wrapped_output<thrust_transform_output_policy>(state, inputs);
}

template <class Input>
void cuda_counting_constant_transform_input_output(nvbench::state& state, nvbench::type_list<Input> inputs)
{
  scan_wrapped_output<cuda_transform_input_output_policy>(state, inputs);
}

template <class Input>
void thrust_counting_constant_transform_input_output(nvbench::state& state, nvbench::type_list<Input> inputs)
{
  scan_wrapped_output<thrust_transform_input_output_policy>(state, inputs);
}

NVBENCH_BENCH_TYPES(cuda_counting_constant_transform_output, NVBENCH_TYPE_AXES(synthesizing_cuda_base_inputs))
  .set_name("cuda_transform_output")
  .set_type_axes_names({"Input{ct}"})
  .add_int64_power_of_two_axis("Elements{io}", nvbench::range(16, 28, 4));

NVBENCH_BENCH_TYPES(thrust_counting_constant_transform_output, NVBENCH_TYPE_AXES(synthesizing_thrust_base_inputs))
  .set_name("thrust_transform_output")
  .set_type_axes_names({"Input{ct}"})
  .add_int64_power_of_two_axis("Elements{io}", nvbench::range(16, 28, 4));

NVBENCH_BENCH_TYPES(cuda_counting_constant_transform_input_output, NVBENCH_TYPE_AXES(synthesizing_cuda_base_inputs))
  .set_name("cuda_transform_input_output")
  .set_type_axes_names({"Input{ct}"})
  .add_int64_power_of_two_axis("Elements{io}", nvbench::range(16, 28, 4));

NVBENCH_BENCH_TYPES(thrust_counting_constant_transform_input_output, NVBENCH_TYPE_AXES(synthesizing_thrust_base_inputs))
  .set_name("thrust_transform_input_output")
  .set_type_axes_names({"Input{ct}"})
  .add_int64_power_of_two_axis("Elements{io}", nvbench::range(16, 28, 4));
