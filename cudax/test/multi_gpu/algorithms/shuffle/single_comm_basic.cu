// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/std/array>
#include <cuda/std/random>

#include "shuffle_common.cuh"

MULTI_GPU_TEST("shuffle_copy single-comm example", )
{
  auto comms = this->communicators();

  if (comms.size() < 2)
  {
    SKIP("The shuffle_copy documentation example requires at least two local GPUs");
  }

  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};
  std::vector<std::vector<int>> rank_outputs(comms.size());

  run_threaded(comms.size(), [&](cuda::std::size_t i) {
    auto& communicator = comms[i];
    auto environment   = streams[i];
    const auto device  = communicator.logical_device().underlying_device();

    //! [shuffle_copy_single_range]
    const cuda::std::array<int, 2> values{static_cast<int>(2 * i), static_cast<int>(2 * i + 1)};
    auto input  = cuda::make_device_buffer<int>(environment, device, values);
    auto output = cuda::make_device_buffer<int>(environment, device, values.size(), cuda::no_init);

    // Every rank supplies a generator producing the same seed.
    cuda::std::minstd_rand generator{1234};

    cudax::mgmn::shuffle_copy(
      cudax::distributed, communicator, environment, input.begin(), input.size(), output.begin(), generator);
    //! [shuffle_copy_single_range]

    rank_outputs[i] = shuffle_test::read(output);
  });

  std::vector<int> actual;
  for (const auto& host : rank_outputs)
  {
    actual.insert(actual.end(), host.begin(), host.end());
  }
  std::sort(actual.begin(), actual.end());
  REQUIRE(actual.size() == 2 * comms.size());
  for (cuda::std::size_t i = 0; i < actual.size(); ++i)
  {
    REQUIRE(actual[i] == static_cast<int>(i));
  }
}

MULTI_GPU_TEST("shuffle single-comm example", )
{
  auto comms = this->communicators();

  if (comms.size() < 2)
  {
    SKIP("The shuffle documentation example requires at least two local GPUs");
  }

  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};
  std::vector<std::vector<int>> rank_outputs(comms.size());

  run_threaded(comms.size(), [&](cuda::std::size_t i) {
    auto& communicator = comms[i];
    auto environment   = streams[i];
    const auto device  = communicator.logical_device().underlying_device();

    //! [shuffle_single_range]
    const cuda::std::array<int, 2> values{static_cast<int>(2 * i), static_cast<int>(2 * i + 1)};
    auto buffer = cuda::make_device_buffer<int>(environment, device, values);

    // Every rank supplies a generator producing the same seed.
    cuda::std::minstd_rand generator{1234};

    cudax::mgmn::shuffle(cudax::distributed, communicator, environment, buffer.begin(), buffer.size(), generator);
    //! [shuffle_single_range]

    rank_outputs[i] = shuffle_test::read(buffer);
  });

  std::vector<int> actual;
  for (const auto& host : rank_outputs)
  {
    actual.insert(actual.end(), host.begin(), host.end());
  }
  std::sort(actual.begin(), actual.end());
  REQUIRE(actual.size() == 2 * comms.size());
  for (cuda::std::size_t i = 0; i < actual.size(); ++i)
  {
    REQUIRE(actual[i] == static_cast<int>(i));
  }
}

MULTI_GPU_TEST("shuffle_copy single-comm conservation and boundaries", shuffle_test::types)
{
  using T = typename c2h::get<0, TestType>;

  const auto comms              = this->communicators();
  const auto [case_name, sizes] = GENERATE_COPY(from_range(shuffle_test::size_cases(comms.size())));
  const auto seed               = C2H_SEED(2);
  CAPTURE(case_name);

  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};
  const auto data    = shuffle_test::make_unique_inputs<T>(sizes);
  auto inputs        = shuffle_test::make_device_inputs<T>(comms, streams, data.per_rank);
  auto outputs       = shuffle_test::make_device_outputs<T>(comms, streams, sizes);
  auto input_iters   = shuffle_test::guarded_data_ptrs(inputs);
  auto output_iters  = shuffle_test::guarded_data_ptrs(outputs);

  run_threaded(comms.size(), [&](cuda::std::size_t i) {
    auto generator = make_rng(seed);

    cudax::mgmn::shuffle_copy(
      cudax::distributed, comms[i], streams[i], input_iters[i], sizes[i], output_iters[i], generator);
  });

  shuffle_test::verify_inputs_unchanged(inputs, data.per_rank);
  shuffle_test::verify_permutation(outputs, sizes, data.expected, /*check_movement=*/true);
}

MULTI_GPU_TEST("shuffle single-comm in-place conservation and boundaries", shuffle_test::types)
{
  using T = typename c2h::get<0, TestType>;

  const auto comms              = this->communicators();
  const auto [case_name, sizes] = GENERATE_COPY(from_range(shuffle_test::size_cases(comms.size())));
  const auto seed               = C2H_SEED(2);
  CAPTURE(case_name);

  auto streams_owned = nccl_test_util::make_streams();
  auto streams       = std::vector<cuda::stream_ref>{streams_owned.begin(), streams_owned.end()};
  const auto data    = shuffle_test::make_unique_inputs<T>(sizes);
  auto buffers       = shuffle_test::make_device_inputs<T>(comms, streams, data.per_rank);
  auto iters         = shuffle_test::guarded_data_ptrs(buffers);

  run_threaded(comms.size(), [&](cuda::std::size_t i) {
    auto generator = make_rng(seed);

    cudax::mgmn::shuffle(cudax::distributed, comms[i], streams[i], iters[i], sizes[i], generator);
  });

  shuffle_test::verify_permutation(buffers, sizes, data.expected, /*check_movement=*/true);
}
