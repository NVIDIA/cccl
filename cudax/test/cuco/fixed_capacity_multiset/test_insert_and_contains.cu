// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/std/algorithm>
#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cuda/experimental/__cuco/capacity.cuh>
#include <cuda/experimental/__cuco/fixed_capacity_multiset.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <testing.cuh>

namespace cuco = cuda::experimental::cuco;

C2H_TEST("fixed_capacity_multiset keeps each copy across bulk inserts", "[container]")
{
  using multiset = cuco::fixed_capacity_multiset<int>;
  using probing  = cuco::double_hashing<4, cuda::hash<int, cuda::hash_algorithm::xxhash_32>>;
  static_assert(cuda::std::is_same_v<multiset::probing_scheme_type, probing>);
  static_assert(multiset::bucket_size == 2);

  const cuda::stream stream{cuda::device_ref{0}};
  auto mr           = cuda::device_default_memory_pool(stream.device());
  const auto policy = cuda::execution::gpu.with(cuda::get_stream, stream).with(cuda::mr::get_memory_resource, mr);
  multiset keys{stream, mr, cuda::std::size_t{6}, 0.5, cuco::empty_key{-1}};
  REQUIRE(keys.capacity() == cuco::make_valid_capacity<probing, 2>(cuda::std::size_t{6}, 0.5));

  const auto first = cuda::counting_iterator<int>{0};
  auto found       = cuda::make_buffer<int>(stream, mr, 4, 7);
  // Membership alone cannot tell whether the second copy was stored.
  const auto copies = [&](int key) {
    return static_cast<cuda::std::size_t>(cuda::std::count(policy, keys.data(), keys.data() + keys.capacity(), key));
  };
  keys.insert(stream, first, first);
  REQUIRE(copies(-1) == keys.capacity());
  keys.contains(stream, first, first, found.begin());
  REQUIRE(cuda::std::count(policy, found.data(), found.data() + 4, 7) == 4);

  keys.insert(stream, first, first + 3);
  REQUIRE(copies(-1) == keys.capacity() - 3);
  keys.insert_async(stream, first, first + 3);
  keys.contains_async(stream, first, first + 4, found.begin());

  for (int key = 0; key < 3; ++key)
  {
    REQUIRE(copies(key) == 2);
  }
  int results[4]{};
  cuda::copy_bytes(stream, found, cuda::std::span<int>{results});
  stream.sync();
  REQUIRE(results[0] == 1);
  REQUIRE(results[1] == 1);
  REQUIRE(results[2] == 1);
  REQUIRE(results[3] == 0);

  keys.clear_async(stream);
  keys.contains(stream, first, first + 4, found.begin());
  REQUIRE(cuda::std::count(policy, found.data(), found.data() + 4, 0) == 4);
  keys.insert(stream, first, first + 3);
  REQUIRE(copies(-1) == keys.capacity() - 3);
  REQUIRE(copies(0) == 1);
}

C2H_TEST("fixed_capacity_multiset inserts repeated keys until all slots are full", "[container]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  auto mr           = cuda::device_default_memory_pool(stream.device());
  const auto policy = cuda::execution::gpu.with(cuda::get_stream, stream).with(cuda::mr::get_memory_resource, mr);
  const auto fill   = [&](auto& keys) {
    using key_type      = typename cuda::std::decay_t<decltype(keys)>::key_type;
    const auto first    = cuda::constant_iterator<key_type>{key_type{7}};
    const auto capacity = keys.capacity();
    const auto copies   = [&](key_type key) {
      return static_cast<cuda::std::size_t>(cuda::std::count(policy, keys.data(), keys.data() + capacity, key));
    };
    keys.insert(stream, first, first + capacity + 1);
    REQUIRE(copies(7) == capacity);
    const auto extra = cuda::constant_iterator<key_type>{key_type{8}};
    keys.insert(stream, extra, extra + 1);
    REQUIRE(copies(8) == 0);
    REQUIRE(copies(7) == capacity);

    // A miss in a full table must stop after one trip through the probe sequence.
    const auto queries = cuda::counting_iterator<key_type>{7};
    auto found         = cuda::make_buffer<int>(stream, mr, 2, -1);
    keys.contains(stream, queries, queries + 2, found.begin());
    int results[2]{};
    cuda::copy_bytes(stream, found, cuda::std::span<int>{results});
    stream.sync();
    REQUIRE(results[0] == 1);
    REQUIRE(results[1] == 0);

    keys.clear(stream);
    REQUIRE(keys.capacity() == capacity);
    REQUIRE(copies(keys.empty_key_sentinel()) == capacity);
    keys.insert(stream, first, first + 2);
    REQUIRE(copies(7) == 2);
  };

  SECTION("cooperative insertion")
  {
    cuco::fixed_capacity_multiset<int> keys{stream, mr, cuda::std::size_t{101}, cuco::empty_key{-1}};
    REQUIRE(keys.capacity() >= 101);
    fill(keys);
  }

  SECTION("scalar insertion into subword slots")
  {
    using key_type       = cuda::std::uint8_t;
    using probing        = cuco::linear_probing<1, cuda::hash<key_type, cuda::hash_algorithm::xxhash_32>>;
    constexpr auto slots = cuco::make_valid_capacity<probing, 1>(cuda::std::size_t{31});
    using multiset       = cuco::
      fixed_capacity_multiset<key_type, slots, cuda::thread_scope_device, cuda::std::equal_to<key_type>, probing, 1>;
    multiset keys{stream, mr, cuco::empty_key<key_type>{255}, cuco::erased_key<key_type>{254}};
    REQUIRE(keys.ref().capacity() == slots);
    REQUIRE(keys.ref().erased_key_sentinel() == 254);
    fill(keys);
  }
}
