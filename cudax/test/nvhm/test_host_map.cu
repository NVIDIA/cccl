//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// On AArch64, host_map's SIMD kernels include <arm_neon.h>, whose ACLE types declare a global
// `bfloat16_t` that clashes with c2h's. This test does not use extended floating-point types.
#define TEST_BF_T() 0

#include <cuda/devices>
#include <cuda/iterator>
#include <cuda/std/cmath>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <cuda/experimental/__nvhm/host_map.cuh>

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <testing.cuh>

namespace cudax = cuda::experimental;

using key_types    = c2h::type_list<cuda::std::int32_t, cuda::std::int64_t>;
using mapped_types = c2h::type_list<cuda::std::int32_t, cuda::std::int64_t>;

template <class Pair>
struct iota_pair
{
  [[nodiscard]] Pair operator()(int i) const noexcept
  {
    return Pair{static_cast<typename Pair::first_type>(i), static_cast<typename Pair::second_type>(i * 3)};
  }
};

struct is_even
{
  template <class T>
  [[nodiscard]] bool operator()(T value) const noexcept
  {
    return value % 2 == 0;
  }
};

template <class Map>
[[nodiscard]] Map make_map(cuda::stream_ref stream, cuda::std::size_t capacity = 1000)
{
  using key_type    = typename Map::key_type;
  using mapped_type = typename Map::mapped_type;
  return Map{stream, capacity, cudax::empty_key{key_type{-1}}, cudax::empty_value{mapped_type{-1}}};
}

C2H_TEST("host_map constructors and sentinels", "[container]")
{
  using map_type = cudax::host_map<cuda::std::int64_t, cuda::std::int32_t>;

  const cuda::stream stream{cuda::device_ref{0}};

  const map_type map{stream, 1000, cudax::empty_key{cuda::std::int64_t{-1}}, cudax::empty_value{-2}};
  REQUIRE(map.capacity() >= 1000);
  REQUIRE(map.size(stream) == 0);
  REQUIRE(map.empty_key_sentinel() == -1);
  REQUIRE(map.empty_value_sentinel() == -2);
  REQUIRE(map.erased_key_sentinel() == -1);

  const map_type erasable{
    stream,
    1000,
    cudax::empty_key{cuda::std::int64_t{-1}},
    cudax::empty_value{-2},
    cudax::erased_key{cuda::std::int64_t{-3}}};
  REQUIRE(erasable.erased_key_sentinel() == -3);

  const map_type sized{stream, 1000, 0.5, cudax::empty_key{cuda::std::int64_t{-1}}, cudax::empty_value{-2}};
  REQUIRE(sized.capacity() >= 2000);

  for (const double load_factor : {0.0, -0.5, 1.5, cuda::std::nan("")})
  {
    REQUIRE_THROWS_AS(
      map_type(stream, 1000, load_factor, cudax::empty_key{cuda::std::int64_t{-1}}, cudax::empty_value{-2}),
      std::invalid_argument);
  }
}

C2H_TEST("host_map insert, contains and find", "[container]", key_types, mapped_types)
{
  using key_type    = c2h::get<0, TestType>;
  using mapped_type = c2h::get<1, TestType>;
  using map_type    = cudax::host_map<key_type, mapped_type>;
  using value_type  = typename map_type::value_type;

  const cuda::stream stream{cuda::device_ref{0}};

  constexpr int num_keys = 100'000;
  const auto pairs       = cuda::transform_iterator(cuda::counting_iterator<int>{0}, iota_pair<value_type>{});

  auto map = make_map<map_type>(stream);
  REQUIRE(map.size(stream) == 0);
  REQUIRE(map.insert(stream, pairs, pairs + num_keys) == num_keys);
  REQUIRE(map.size(stream) == num_keys);

  // Keys that are already present are neither re-inserted nor overwritten.
  const auto shifted = cuda::transform_iterator(cuda::counting_iterator<int>{num_keys / 2}, iota_pair<value_type>{});
  REQUIRE(map.insert(stream, shifted, shifted + num_keys) == num_keys / 2);
  REQUIRE(map.size(stream) == num_keys + (num_keys / 2));

  constexpr int num_probes = 2 * num_keys;
  const auto probes        = cuda::counting_iterator<key_type>{0};
  std::vector<char> contained(num_probes);
  std::vector<mapped_type> found(num_probes);
  map.contains(stream, probes, probes + num_probes, contained.begin());
  map.find(stream, probes, probes + num_probes, found.begin());

  const int num_present = num_keys + (num_keys / 2);
  for (int i = 0; i < num_probes; ++i)
  {
    const bool present = i < num_present;
    REQUIRE(static_cast<bool>(contained[i]) == present);
    REQUIRE(found[i] == (present ? static_cast<mapped_type>(i * 3) : map.empty_value_sentinel()));
  }
}

C2H_TEST("host_map accepts zipped and standard pair ranges", "[container]", key_types)
{
  using key_type = c2h::get<0, TestType>;
  using map_type = cudax::host_map<key_type, double>;

  const cuda::stream stream{cuda::device_ref{0}};

  std::vector<key_type> keys(1000);
  std::vector<double> values(keys.size());
  std::iota(keys.begin(), keys.end(), key_type{0});
  std::transform(keys.begin(), keys.end(), values.begin(), [](key_type k) {
    return static_cast<double>(k) / 2;
  });

  map_type map{stream, 1000, cudax::empty_key{key_type{-1}}, cudax::empty_value{-1.0}};
  const auto zipped = cuda::zip_iterator(keys.begin(), values.begin());
  REQUIRE(map.insert(stream, zipped, zipped + keys.size()) == keys.size());

  const std::vector<std::pair<key_type, double>> std_pairs{{key_type{5000}, 1.0}, {key_type{0}, 2.0}};
  REQUIRE(map.insert(stream, std_pairs.begin(), std_pairs.end()) == 1);

  std::vector<double> found(keys.size());
  map.find(stream, keys.begin(), keys.end(), found.begin());
  REQUIRE(found == values);
}

C2H_TEST("host_map insert_and_find", "[container]", key_types, mapped_types)
{
  using key_type    = c2h::get<0, TestType>;
  using mapped_type = c2h::get<1, TestType>;
  using map_type    = cudax::host_map<key_type, mapped_type>;
  using value_type  = typename map_type::value_type;

  const cuda::stream stream{cuda::device_ref{0}};

  auto map = make_map<map_type>(stream);
  const std::vector<value_type> initial{{key_type{1}, mapped_type{10}}};
  map.insert(stream, initial.begin(), initial.end());

  const std::vector<value_type> pairs{{key_type{1}, mapped_type{11}}, {key_type{2}, mapped_type{20}}};
  std::vector<mapped_type> found(pairs.size());
  std::vector<char> inserted(pairs.size());
  map.insert_and_find(stream, pairs.begin(), pairs.end(), found.begin(), inserted.begin());

  REQUIRE(found == std::vector<mapped_type>{mapped_type{10}, mapped_type{20}});
  REQUIRE(inserted == std::vector<char>{0, 1});
  REQUIRE(map.size(stream) == 2);
}

C2H_TEST("host_map insert_or_assign", "[container]", key_types, mapped_types)
{
  using key_type    = c2h::get<0, TestType>;
  using mapped_type = c2h::get<1, TestType>;
  using map_type    = cudax::host_map<key_type, mapped_type>;
  using value_type  = typename map_type::value_type;

  const cuda::stream stream{cuda::device_ref{0}};

  auto map = make_map<map_type>(stream);
  const std::vector<value_type> initial{{key_type{1}, mapped_type{10}}, {key_type{2}, mapped_type{20}}};
  map.insert(stream, initial.begin(), initial.end());

  const std::vector<value_type> updates{{key_type{2}, mapped_type{200}}, {key_type{3}, mapped_type{300}}};
  map.insert_or_assign(stream, updates.begin(), updates.end());
  REQUIRE(map.size(stream) == 3);

  const std::vector<key_type> keys{key_type{1}, key_type{2}, key_type{3}};
  std::vector<mapped_type> found(keys.size());
  map.find(stream, keys.begin(), keys.end(), found.begin());
  REQUIRE(found == std::vector<mapped_type>{mapped_type{10}, mapped_type{200}, mapped_type{300}});
}

C2H_TEST("host_map stencil operations", "[container]", key_types)
{
  using key_type   = c2h::get<0, TestType>;
  using map_type   = cudax::host_map<key_type, key_type>;
  using value_type = typename map_type::value_type;

  const cuda::stream stream{cuda::device_ref{0}};

  constexpr int num_keys = 1'000;
  const auto pairs       = cuda::transform_iterator(cuda::counting_iterator<int>{0}, iota_pair<value_type>{});
  const auto stencil     = cuda::counting_iterator<int>{0};

  auto map = make_map<map_type>(stream);
  REQUIRE(map.insert_if(stream, pairs, pairs + num_keys, stencil, is_even{}) == num_keys / 2);
  REQUIRE(map.size(stream) == num_keys / 2);

  // Query every key, but select only keys 0, 3, 6, ...: unselected keys yield false / the sentinel.
  const auto probes      = cuda::counting_iterator<key_type>{0};
  const auto every_third = [](int i) {
    return i % 3 == 0;
  };
  std::vector<char> contained(num_keys);
  std::vector<key_type> found(num_keys);
  map.contains_if(stream, probes, probes + num_keys, stencil, every_third, contained.begin());
  map.find_if(stream, probes, probes + num_keys, stencil, every_third, found.begin());
  for (int i = 0; i < num_keys; ++i)
  {
    const bool hit = i % 3 == 0 && i % 2 == 0;
    REQUIRE(static_cast<bool>(contained[i]) == hit);
    REQUIRE(found[i] == (hit ? static_cast<key_type>(i * 3) : map.empty_value_sentinel()));
  }
}

C2H_TEST("host_map erase and rehash", "[container]", key_types)
{
  using key_type   = c2h::get<0, TestType>;
  using map_type   = cudax::host_map<key_type, key_type>;
  using value_type = typename map_type::value_type;

  const cuda::stream stream{cuda::device_ref{0}};

  constexpr int num_keys = 10'000;
  const auto pairs       = cuda::transform_iterator(cuda::counting_iterator<int>{0}, iota_pair<value_type>{});

  auto map = make_map<map_type>(stream);
  map.insert(stream, pairs, pairs + num_keys);

  std::vector<key_type> even_keys;
  for (int i = 0; i < num_keys; i += 2)
  {
    even_keys.push_back(static_cast<key_type>(i));
  }
  REQUIRE(map.erase(stream, even_keys.begin(), even_keys.end()) == even_keys.size());
  REQUIRE(map.erase(stream, even_keys.begin(), even_keys.end()) == 0);
  REQUIRE(map.size(stream) == num_keys - even_keys.size());

  // Rehashing reclaims the erased slots without changing the contents or the capacity.
  const auto capacity = map.capacity();
  map.rehash(stream);
  REQUIRE(map.capacity() == capacity);
  REQUIRE(map.size(stream) == num_keys - even_keys.size());

  // A capacity outside nvHashMap's index range is rejected before the map is modified.
  REQUIRE_THROWS_AS(map.rehash(stream, cuda::std::numeric_limits<cuda::std::size_t>::max()), std::length_error);
  REQUIRE(map.capacity() == capacity);

  const auto probes = cuda::counting_iterator<key_type>{0};
  std::vector<char> contained(num_keys);
  map.contains(stream, probes, probes + num_keys, contained.begin());
  for (int i = 0; i < num_keys; ++i)
  {
    REQUIRE(static_cast<bool>(contained[i]) == (i % 2 == 1));
  }

  // Erased slots can be reused.
  REQUIRE(map.insert(stream, pairs, pairs + num_keys) == even_keys.size());
  REQUIRE(map.size(stream) == num_keys);
}

C2H_TEST("host_map for_each and retrieve_all", "[container]", key_types)
{
  using key_type   = c2h::get<0, TestType>;
  using map_type   = cudax::host_map<key_type, key_type>;
  using value_type = typename map_type::value_type;

  const cuda::stream stream{cuda::device_ref{0}};

  constexpr int num_keys = 5'000;
  const auto pairs       = cuda::transform_iterator(cuda::counting_iterator<int>{0}, iota_pair<value_type>{});

  auto map = make_map<map_type>(stream);
  map.insert(stream, pairs, pairs + num_keys);

  std::vector<key_type> keys(num_keys);
  std::vector<key_type> values(num_keys);
  const auto [keys_end, values_end] = map.retrieve_all(stream, keys.begin(), values.begin());
  REQUIRE(keys_end == keys.end());
  REQUIRE(values_end == values.end());

  std::vector<value_type> retrieved;
  retrieved.reserve(num_keys);
  for (int i = 0; i < num_keys; ++i)
  {
    retrieved.emplace_back(keys[i], values[i]);
  }
  std::sort(retrieved.begin(), retrieved.end());
  REQUIRE(std::equal(retrieved.begin(), retrieved.end(), pairs));

  // Only keys that are present are visited.
  const auto probes = cuda::counting_iterator<key_type>{num_keys - 10};
  std::vector<value_type> visited;
  map.for_each(stream, probes, probes + 20, [&](const value_type& slot) {
    visited.push_back(slot);
  });
  std::sort(visited.begin(), visited.end());
  REQUIRE(visited.size() == 10);
  REQUIRE(std::equal(visited.begin(), visited.end(), pairs + (num_keys - 10)));
}

C2H_TEST("host_map capacity grows on demand", "[container]")
{
  using map_type   = cudax::host_map<cuda::std::int64_t, cuda::std::int64_t>;
  using value_type = map_type::value_type;

  const cuda::stream stream{cuda::device_ref{0}};

  auto map                    = make_map<map_type>(stream, 1000);
  const auto initial_capacity = map.capacity();
  REQUIRE(initial_capacity >= 1000);

  const auto pairs = cuda::transform_iterator(cuda::counting_iterator<int>{0}, iota_pair<value_type>{});
  REQUIRE(map.insert(stream, pairs, pairs + 100'000) == 100'000);
  REQUIRE(map.capacity() > initial_capacity);

  map.rehash(stream, 1'000'000);
  REQUIRE(map.capacity() >= 1'000'000);
  REQUIRE(map.size(stream) == 100'000);

  // A capacity that cannot hold the contents is raised to one that can.
  map.rehash(stream, 10);
  REQUIRE(map.capacity() >= 100'000);
  REQUIRE(map.size(stream) == 100'000);

  map.clear(stream);
  REQUIRE(map.size(stream) == 0);
}

C2H_TEST("host_map does not reserve sentinel keys", "[container]")
{
  using map_type   = cudax::host_map<cuda::std::int32_t, cuda::std::int32_t>;
  using value_type = map_type::value_type;

  const cuda::stream stream{cuda::device_ref{0}};

  auto map = make_map<map_type>(stream);
  const std::vector<value_type> pairs{{map.empty_key_sentinel(), 7}};
  REQUIRE(map.insert(stream, pairs.begin(), pairs.end()) == 1);

  const std::vector<cuda::std::int32_t> keys{map.empty_key_sentinel()};
  std::vector<cuda::std::int32_t> found(1);
  map.find(stream, keys.begin(), keys.end(), found.begin());
  REQUIRE(found[0] == 7);
}

C2H_TEST("host_map asynchronous operations", "[container]", key_types)
{
  using key_type   = c2h::get<0, TestType>;
  using map_type   = cudax::host_map<key_type, key_type>;
  using value_type = typename map_type::value_type;

  const cuda::stream stream{cuda::device_ref{0}};

  constexpr int num_keys = 1'000;
  const auto pairs       = cuda::transform_iterator(cuda::counting_iterator<int>{0}, iota_pair<value_type>{});
  const auto stencil     = cuda::counting_iterator<int>{0};
  const auto probes      = cuda::counting_iterator<key_type>{0};

  auto map = make_map<map_type>(stream);
  map.insert_if_async(stream, pairs, pairs + num_keys, stencil, is_even{});
  map.insert_async(stream, pairs, pairs + num_keys);
  REQUIRE(map.size(stream) == num_keys);

  const std::vector<value_type> updates{{key_type{0}, key_type{-5}}, {key_type{num_keys}, key_type{7}}};
  map.insert_or_assign_async(stream, updates.begin(), updates.end());

  const std::vector<value_type> more{{key_type{1}, key_type{100}}, {key_type{num_keys + 1}, key_type{8}}};
  std::vector<key_type> stored(more.size());
  std::vector<char> inserted(more.size());
  map.insert_and_find_async(stream, more.begin(), more.end(), stored.begin(), inserted.begin());

  // Lookups are ordered after the insertions on the same stream.
  std::vector<char> contained(num_keys + 3);
  std::vector<char> contained_even(num_keys + 3);
  std::vector<key_type> found(num_keys + 3);
  std::vector<key_type> found_even(num_keys + 3);
  map.contains_async(stream, probes, probes + (num_keys + 3), contained.begin());
  map.contains_if_async(stream, probes, probes + (num_keys + 3), stencil, is_even{}, contained_even.begin());
  map.find_async(stream, probes, probes + (num_keys + 3), found.begin());
  map.find_if_async(stream, probes, probes + (num_keys + 3), stencil, is_even{}, found_even.begin());
  std::vector<value_type> visited;
  map.for_each_async(stream, probes, probes + 3, [&](const value_type& slot) {
    visited.push_back(slot);
  });
  stream.sync();

  REQUIRE(stored == std::vector<key_type>{key_type{3}, key_type{8}});
  REQUIRE(inserted == std::vector<char>{0, 1});
  for (int i = 0; i < num_keys + 3; ++i)
  {
    const bool present = i < num_keys + 2;
    const auto expected =
      i == 0          ? key_type{-5}
      : i == num_keys ? key_type{7}
      : i == num_keys + 1
        ? key_type{8}
        : static_cast<key_type>(i * 3);
    REQUIRE(static_cast<bool>(contained[i]) == present);
    REQUIRE(static_cast<bool>(contained_even[i]) == (present && i % 2 == 0));
    REQUIRE(found[i] == (present ? expected : map.empty_value_sentinel()));
    REQUIRE(found_even[i] == (present && i % 2 == 0 ? expected : map.empty_value_sentinel()));
  }
  std::sort(visited.begin(), visited.end());
  REQUIRE(
    visited
    == std::vector<value_type>{{key_type{0}, key_type{-5}}, {key_type{1}, key_type{3}}, {key_type{2}, key_type{6}}});

  std::vector<key_type> erased{key_type{0}, key_type{1}};
  map.erase_async(stream, erased.begin(), erased.end());
  map.rehash_async(stream);
  map.rehash_async(stream, 100'000);
  REQUIRE(map.size(stream) == num_keys);
  REQUIRE(map.capacity() >= 100'000);

  map.clear_async(stream);
  REQUIRE(map.size(stream) == 0);
}
