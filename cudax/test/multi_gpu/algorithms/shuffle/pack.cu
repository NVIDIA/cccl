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
#include <cuda/experimental/mgmn/__algorithm/shuffle/kernels.h>

#include <algorithm>
#include <utility>
#include <vector>

#include <c2h/catch2_test_helper.h>

namespace
{
namespace shuffle = cuda::experimental::mgmn::__detail::__hashgraph_shuffle;
using index_type  = shuffle::_IndexT;
using record      = shuffle::_Record<index_type>;
using record_key  = std::pair<index_type, index_type>;

template <class T>
[[nodiscard]] std::vector<T> read(const cuda::device_buffer<T>& buffer)
{
  std::vector<T> result(buffer.size());
  cuda::copy_bytes(
    buffer.stream(),
    buffer,
    cuda::std::span<T>{result},
    cuda::copy_configuration{buffer.stream().device(), cuda::host_memory_location, cuda::source_access_order::stream});
  buffer.stream().sync();
  return result;
}

enum class distribution
{
  mixed,
  skewed,
  hot,
};

void check_pack(cuda::std::size_t size, index_type bins, distribution pattern, unsigned blocks = 0)
{
  CAPTURE(size, bins, static_cast<int>(pattern), blocks);
  constexpr index_type guard = 9999999;
  constexpr index_type start = (index_type{1} << 32) + 123;
  constexpr index_type width = 3;

  std::vector<record> records(size);
  std::vector<std::vector<record_key>> expected(bins);
  std::vector<index_type> expected_destinations(size + 2, guard);
  for (cuda::std::size_t i = 0; i < size; ++i)
  {
    const bool hot               = pattern == distribution::hot || (pattern == distribution::skewed && i % 32 != 0);
    const auto dest              = hot ? bins - 1 : (i * 17) % bins;
    const auto hash              = start + (dest * width) + (i % width);
    const auto value             = (index_type{1} << 40) + (i % 97);
    records[i]                   = {hash, value};
    expected_destinations[i + 1] = dest;
    expected[dest].emplace_back(hash, value);
  }

  // Build offsets independently of the device counts, leaving one guard after each bin.
  std::vector<index_type> offsets(bins + 1, 1);
  std::vector<index_type> initial_counts(bins + 3, 0);
  initial_counts.front() = initial_counts.back() = guard;
  auto expected_counts                           = initial_counts;
  for (index_type dest = 0; dest < bins; ++dest)
  {
    auto& bin                 = expected[dest];
    offsets[dest + 1]         = offsets[dest] + bin.size() + 1;
    expected_counts[dest + 1] = bin.size();
    std::sort(bin.begin(), bin.end());
  }

  const cuda::device_ref device{0};
  const cuda::stream stream{device};
  const auto input  = cuda::make_device_buffer<record>(stream, device, records);
  auto destinations = cuda::make_device_buffer<index_type>(stream, device, std::vector<index_type>(size + 2, guard));
  auto counts       = cuda::make_device_buffer<index_type>(stream, device, initial_counts);
  auto cursors      = cuda::make_device_buffer<index_type>(stream, device, initial_counts);
  const auto bin_offsets = cuda::make_device_buffer<index_type>(stream, device, offsets);
  auto output = cuda::make_device_buffer<record>(stream, device, std::vector<record>(offsets.back(), {guard, guard}));

  const auto launch = [&](auto kernel, auto... args) {
    if (blocks == 0)
    {
      shuffle::__launch(stream, size, kernel, args...);
    }
    else
    {
      const auto config = cuda::make_config(cuda::grid_dims(blocks), cuda::block_dims<shuffle::__threads_per_block>());
      cuda::launch(stream, config, kernel, args...);
    }
  };
  launch(shuffle::__count<index_type, shuffle::_LocalBin>,
         input.data(),
         size,
         shuffle::_LocalBin{start, width},
         bins,
         counts.data() + 1,
         destinations.data() + 1);
  REQUIRE(read(counts) == expected_counts);
  REQUIRE(read(destinations) == expected_destinations);

  launch(shuffle::__pack<index_type>,
         input.data(),
         output.data(),
         size,
         destinations.data() + 1,
         bin_offsets.data(),
         cursors.data() + 1,
         bins);
  REQUIRE(read(cursors) == expected_counts);
  REQUIRE(read(destinations) == expected_destinations);
  REQUIRE(read(bin_offsets) == offsets);

  const auto packed   = read(output);
  const auto is_guard = [](const record& item) {
    return item.__hash_ == guard && item.__value_ == guard;
  };
  REQUIRE(is_guard(packed.front()));
  for (index_type dest = 0; dest < bins; ++dest)
  {
    CAPTURE(dest);
    const auto end = offsets[dest + 1] - 1;
    REQUIRE(is_guard(packed[end]));
    std::vector<record_key> actual;
    actual.reserve(expected[dest].size());
    for (auto i = offsets[dest]; i < end; ++i)
    {
      actual.emplace_back(packed[i].__hash_, packed[i].__value_);
    }
    std::sort(actual.begin(), actual.end());
    REQUIRE(actual == expected[dest]);
  }
}
} // namespace

TEST_CASE("HashGraph shuffle pack preserves exact per-bin records", "[shuffle][pack]")
{
  const auto bins          = GENERATE(index_type{1}, index_type{256}, index_type{257});
  constexpr auto tile_size = shuffle::__threads_per_block;
  SECTION("empty input")
  {
    check_pack(0, bins, distribution::mixed);
    check_pack(0, bins, distribution::mixed, 1);
  }
  SECTION("one active lane in the last bin")
  {
    // Also launch blocks beyond the end of the input.
    check_pack(1, bins, distribution::hot, 3);
  }
  SECTION("mixed bins with a partial final tile")
  {
    check_pack((2 * tile_size) + 17, bins, distribution::mixed);
  }
  SECTION("skewed bins across grid-stride tiles")
  {
    check_pack((11 * tile_size) + 13, bins, distribution::skewed, 2);
  }
  SECTION("hot bin across multiple shared-counter batches")
  {
    check_pack((2 * 257 * tile_size) + 13, bins, distribution::hot, 2);
  }
}
