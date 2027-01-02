// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/iterator>
#include <cuda/std/array>
#include <cuda/std/random>
#include <cuda/std/ranges>
#include <cuda/std/span>
#include <cuda/std/type_traits>

#include <cuda/experimental/mgmn/shuffle>

#include "shuffle_common.cuh"

MULTI_GPU_TEST("shuffle_copy range example", )
{
  auto comms = this->communicators();

  if (comms.size() < 2)
  {
    SKIP("The shuffle_copy documentation example requires at least two local GPUs");
  }

  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};

  //! [shuffle_copy]
  std::vector<cuda::std::array<int, 2>> host_values(comms.size());
  std::vector<cuda::device_buffer<int>> inputs;
  std::vector<cuda::device_buffer<int>> outputs;

  for (cuda::std::size_t i = 0; i < comms.size(); ++i)
  {
    const auto device = comms[i].logical_device().underlying_device();
    host_values[i]    = {static_cast<int>(2 * i), static_cast<int>(2 * i + 1)};

    inputs.emplace_back(cuda::make_device_buffer<int>(streams[i], device, host_values[i]));
    outputs.emplace_back(cuda::make_device_buffer<int>(streams[i], device, host_values[i].size(), cuda::no_init));
  }

  cuda::std::minstd_rand generator{1234};

  cudax::mgmn::shuffle_copy(
    cudax::distributed,
    comms,
    streams,
    inputs | cuda::std::views::transform(cuda::std::ranges::begin),
    inputs | cuda::std::views::transform(cuda::std::ranges::size),
    outputs | cuda::std::views::transform(cuda::std::ranges::begin),
    generator);
  //! [shuffle_copy]

  std::vector<int> actual;
  for (const auto& out : outputs)
  {
    const auto host = shuffle_test::read(out);
    actual.insert(actual.end(), host.begin(), host.end());
  }
  std::sort(actual.begin(), actual.end());
  REQUIRE(actual.size() == 2 * comms.size());
  for (cuda::std::size_t i = 0; i < actual.size(); ++i)
  {
    REQUIRE(actual[i] == static_cast<int>(i));
  }
}

MULTI_GPU_TEST("shuffle range example", )
{
  auto comms = this->communicators();

  if (comms.size() < 2)
  {
    SKIP("The shuffle documentation example requires at least two local GPUs");
  }

  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};

  //! [shuffle]
  std::vector<cuda::std::array<int, 2>> host_values(comms.size());
  std::vector<cuda::device_buffer<int>> buffers;

  for (cuda::std::size_t i = 0; i < comms.size(); ++i)
  {
    const auto device = comms[i].logical_device().underlying_device();
    host_values[i]    = {static_cast<int>(2 * i), static_cast<int>(2 * i + 1)};

    buffers.emplace_back(cuda::make_device_buffer<int>(streams[i], device, host_values[i]));
  }

  cuda::std::minstd_rand generator{1234};

  cudax::mgmn::shuffle(
    cudax::distributed,
    comms,
    streams,
    buffers | cuda::std::views::transform(cuda::std::ranges::begin),
    buffers | cuda::std::views::transform(cuda::std::ranges::size),
    generator);
  //! [shuffle]

  std::vector<int> actual;
  for (const auto& buf : buffers)
  {
    const auto host = shuffle_test::read(buf);
    actual.insert(actual.end(), host.begin(), host.end());
  }
  std::sort(actual.begin(), actual.end());
  REQUIRE(actual.size() == 2 * comms.size());
  for (cuda::std::size_t i = 0; i < actual.size(); ++i)
  {
    REQUIRE(actual[i] == static_cast<int>(i));
  }
}

MULTI_GPU_TEST("shuffle_copy range conservation and boundaries", shuffle_test::types)
{
  using T = typename c2h::get<0, TestType>;

  const auto comms              = this->communicators();
  const auto [case_name, sizes] = GENERATE_COPY(from_range(shuffle_test::size_cases(comms.size())));
  auto generator                = make_rng(C2H_SEED(2));
  CAPTURE(case_name);

  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};
  const auto data    = shuffle_test::make_unique_inputs<T>(sizes);
  auto inputs        = shuffle_test::make_device_inputs<T>(comms, streams, data.per_rank);
  auto outputs       = shuffle_test::make_device_outputs<T>(comms, streams, sizes);
  auto input_iters   = shuffle_test::guarded_data_ptrs(inputs);
  auto output_iters  = shuffle_test::guarded_data_ptrs(outputs);

  cudax::mgmn::shuffle_copy(cudax::distributed, comms, streams, input_iters, sizes, output_iters, generator);

  shuffle_test::verify_inputs_unchanged(inputs, data.per_rank);
  shuffle_test::verify_permutation(outputs, sizes, data.expected, /*check_movement=*/true);
}

MULTI_GPU_TEST("shuffle range in-place conservation and boundaries", shuffle_test::types)
{
  using T = typename c2h::get<0, TestType>;

  const auto comms              = this->communicators();
  const auto [case_name, sizes] = GENERATE_COPY(from_range(shuffle_test::size_cases(comms.size())));
  auto generator                = make_rng(C2H_SEED(2));
  CAPTURE(case_name);

  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};
  const auto data    = shuffle_test::make_unique_inputs<T>(sizes);
  auto buffers       = shuffle_test::make_device_inputs<T>(comms, streams, data.per_rank);
  auto iters         = shuffle_test::guarded_data_ptrs(buffers);

  cudax::mgmn::shuffle(cudax::distributed, comms, streams, iters, sizes, generator);

  shuffle_test::verify_permutation(buffers, sizes, data.expected, /*check_movement=*/true);
}

MULTI_GPU_TEST("shuffle_copy range duplicate values", )
{
  using T = cuda::std::int64_t;

  const auto comms = this->communicators();
  const std::vector<cuda::std::size_t> sizes(comms.size(), 1031);
  auto generator     = make_rng(C2H_SEED(2));
  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};
  const auto data    = shuffle_test::make_duplicate_inputs<T>(sizes);
  auto inputs        = shuffle_test::make_device_inputs<T>(comms, streams, data.per_rank);
  auto outputs       = shuffle_test::make_device_outputs<T>(comms, streams, sizes);
  auto input_iters   = shuffle_test::guarded_data_ptrs(inputs);
  auto output_iters  = shuffle_test::guarded_data_ptrs(outputs);

  cudax::mgmn::shuffle_copy(cudax::distributed, comms, streams, input_iters, sizes, output_iters, generator);

  shuffle_test::verify_inputs_unchanged(inputs, data.per_rank);
  shuffle_test::verify_permutation(outputs, sizes, data.expected, /*check_movement=*/false);
}

MULTI_GPU_TEST("shuffle range in-place duplicate values", )
{
  using T = cuda::std::int64_t;

  const auto comms = this->communicators();
  const std::vector<cuda::std::size_t> sizes(comms.size(), 1031);
  auto generator     = make_rng(C2H_SEED(2));
  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};
  const auto data    = shuffle_test::make_duplicate_inputs<T>(sizes);
  auto buffers       = shuffle_test::make_device_inputs<T>(comms, streams, data.per_rank);
  auto iters         = shuffle_test::guarded_data_ptrs(buffers);

  cudax::mgmn::shuffle(cudax::distributed, comms, streams, iters, sizes, generator);

  shuffle_test::verify_permutation(buffers, sizes, data.expected, /*check_movement=*/false);
}

MULTI_GPU_TEST("shuffle empty local communicator range preserves generator", )
{
  auto comms = cuda::std::span<cudax::mgmn::nccl_communicator_ref>{};
  auto envs  = cuda::std::span<cuda::stream_ref>{};
  auto iters = cuda::std::span<int*>{};
  auto sizes = cuda::std::span<cuda::std::size_t>{};
  auto generator      = make_rng(C2H_SEED(1));
  const auto original = generator;

  cudax::mgmn::shuffle(cudax::distributed, comms, envs, iters, sizes, generator);
  REQUIRE(generator == original);
}

MULTI_GPU_TEST("shuffle_copy permutation from counting iterators", )
{
  using index         = cuda::std::uint64_t;
  const auto comms    = this->communicators();
  auto generator      = make_rng(C2H_SEED(2));
  const auto original = generator;
  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};
  std::vector<index> starts;
  std::vector<cuda::std::size_t> sizes;
  index first = 0;

  for (cuda::std::size_t i = 0; i < comms.size(); ++i)
  {
    const auto n = 1031 + i;

    starts.push_back(first);
    sizes.push_back(n);
    first += n;
  }

  auto buffers = shuffle_test::make_device_outputs<index>(comms, streams, sizes);
  auto outputs = shuffle_test::guarded_data_ptrs(buffers);
  struct make_counting_it
  {
    cuda::counting_iterator<index> operator()(index start) const
    {
      return cuda::counting_iterator<index>{start};
    }
  };
  auto inputs = starts | cuda::std::views::transform(make_counting_it{});
  static_assert(
    cuda::std::is_same_v<cuda::std::ranges::range_reference_t<decltype(inputs)>, cuda::counting_iterator<index>>);

  cudax::mgmn::shuffle_copy(cudax::distributed, comms, streams, inputs, sizes, outputs, generator);
  REQUIRE(generator != original);

  std::vector<index> expected(first);
  for (index i = 0; i < first; ++i)
  {
    expected[i] = i;
  }
  shuffle_test::verify_permutation(buffers, sizes, std::move(expected), /*check_movement=*/true);
}
