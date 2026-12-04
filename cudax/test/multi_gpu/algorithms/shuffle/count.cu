// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/launch>
#include <cuda/memory_resource>
#include <cuda/std/cstddef>
#include <cuda/std/span>
#include <cuda/stream>

#include <cuda/experimental/mgmn/__algorithm/shuffle/execute.h>

#include <vector>

#include <c2h/catch2_test_helper.h>

namespace
{
namespace shuffle = cuda::experimental::mgmn::__detail::__hashgraph_shuffle;
using index_type  = shuffle::_IndexT;
using record      = shuffle::_Record<index_type>;

[[nodiscard]] std::vector<index_type> read(const cuda::device_buffer<index_type>& buffer)
{
  std::vector<index_type> result(buffer.size());

  cuda::copy_bytes(
    buffer.stream(),
    buffer,
    cuda::std::span<index_type>{result},
    cuda::copy_configuration{buffer.stream().device(), cuda::host_memory_location, cuda::source_access_order::stream});
  buffer.stream().sync();
  return result;
}

void check_count(cuda::std::size_t size, index_type bins, bool hot, bool single_block = false)
{
  CAPTURE(size, bins, hot, single_block);
  constexpr index_type guard = 9999999;
  constexpr index_type start = (index_type{1} << 32) + 123;
  constexpr index_type width = 3;

  std::vector<record> records(size);
  std::vector<index_type> expected_counts(bins + 3, 0);
  std::vector<index_type> expected_destinations(size + 2, guard);

  expected_counts.front() = expected_counts.back() = guard;

  const auto initial_counts = expected_counts;

  for (cuda::std::size_t i = 0; i < size; ++i)
  {
    const index_type dest = hot ? bins - 1 : (i * 17) % bins;

    records[i]                   = {start + (dest * width) + (i % width), i};
    expected_destinations[i + 1] = dest;
    ++expected_counts[dest + 1];
  }

  const cuda::device_ref device{0};
  const cuda::stream stream{device};
  const auto input  = cuda::make_device_buffer<record>(stream, device, records);
  auto counts       = cuda::make_device_buffer<index_type>(stream, device, initial_counts);
  auto destinations = cuda::make_device_buffer<index_type>(stream, device, std::vector<index_type>(size + 2, guard));
  const auto kernel = shuffle::__count<index_type, shuffle::_LocalBin>;
  const shuffle::_LocalBin bin{start, width};

  if (single_block)
  {
    // Exercise repeated shared-counter batches without allocating hundreds of millions of records.
    const auto config = cuda::make_config(cuda::grid_dims(1), cuda::block_dims<shuffle::__threads_per_block>());

    cuda::launch(stream, config, kernel, input.data(), size, bin, bins, counts.data() + 1, destinations.data() + 1);
  }
  else
  {
    shuffle::__launch(stream, size, kernel, input.data(), size, bin, bins, counts.data() + 1, destinations.data() + 1);
  }

  // Compare every element, including zero-count bins, the trailing scan sentinel and both guards.
  REQUIRE(read(counts) == expected_counts);
  REQUIRE(read(destinations) == expected_destinations);
}
} // namespace

TEST_CASE("HashGraph shuffle count produces exact counts and destinations", "[shuffle][count]")
{
  const auto bins = GENERATE(index_type{1}, index_type{256}, index_type{257});

  SECTION("empty input")
  {
    check_count(0, bins, false);
  }
  SECTION("one active lane in a partial tile")
  {
    check_count(1, bins, true);
  }
  SECTION("mixed bins and a partial final block")
  {
    check_count((2 * shuffle::__threads_per_block) + 17, bins, false);
  }
}

TEST_CASE("HashGraph shuffle count accumulates a hot bin across batches", "[shuffle][count]")
{
  check_count((257 * shuffle::__threads_per_block) + 13, 256, true, true);
}
