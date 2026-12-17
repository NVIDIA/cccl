// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cuda/buffer>
#include <cuda/devices> // IWYU pragma: keep
#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/__exception/cuda_error.h>
#include <cuda/std/algorithm>
#include <cuda/std/atomic>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/execution>
#include <cuda/std/functional>
#include <cuda/std/limits> // IWYU pragma: keep
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/stream>

#include <cuda/experimental/__cuco/detail/utility/cuda.cuh> // IWYU pragma: keep
#include <cuda/experimental/__cuco/fixed_capacity_set.cuh>
#include <cuda/experimental/__cuco/probing_scheme.cuh>
#include <cuda/experimental/__cuco/types.cuh>

#include <stdexcept> // IWYU pragma: keep

#include <testing.cuh>

#include "test_common.cuh"

// %PARAM% TEST_KEY_TYPE key 0:1:2:3

using all_key_types = c2h::type_list<cuda::std::uint8_t, cuda::std::uint16_t, cuda::std::int32_t, cuda::std::int64_t>;
using key_types     = c2h::type_list<c2h::get<TEST_KEY_TYPE, all_key_types>>;
using cg_sizes      = c2h::type_list<int_c<1>, int_c<2>>;
using bucket_sizes  = c2h::type_list<int_c<1>, int_c<2>>;
using probing_kinds = c2h::type_list<int_c<0>, int_c<1>>;

C2H_TEST("fixed_capacity_set erase", "[container][erase]", key_types, cg_sizes, bucket_sizes, probing_kinds)
{
  using key_type                              = c2h::get<0, TestType>;
  [[maybe_unused]] constexpr int cg_size      = c2h::get<1, TestType>::value;
  [[maybe_unused]] constexpr int bucket_size  = c2h::get<2, TestType>::value;
  [[maybe_unused]] constexpr int probing_kind = c2h::get<3, TestType>::value;
  using probing_type =
    cuda::std::conditional_t<probing_kind == 0,
                             cudax::cuco::linear_probing<cg_size, cuda::hash<key_type>>,
                             cudax::cuco::double_hashing<cg_size, cuda::hash<key_type>>>;
  using set_type = cudax::cuco::fixed_capacity_set<
    key_type,
    cuda::std::dynamic_extent,
    cuda::thread_scope_device,
    cuda::std::equal_to<key_type>,
    probing_type,
    bucket_size>;

  constexpr int num_keys    = 41;
  constexpr int num_queries = 2 * num_keys;
  constexpr int num_kept    = num_keys / 2;
  test_context context;
  const auto empty  = static_cast<key_type>(-1);
  const auto erased = static_cast<key_type>(-2);
  set_type set{context.stream,
               context.mr,
               cuda::std::size_t{num_keys} * 2,
               cudax::cuco::empty_key{empty},
               cudax::cuco::erased_key{erased}};
  REQUIRE(set.erased_key_sentinel() == erased);
  const auto first            = cuda::counting_iterator<key_type>{0};
  auto found                  = cuda::make_buffer<int>(context.stream, context.mr, num_queries, 7);
  auto found_keys             = cuda::make_buffer<key_type>(context.stream, context.mr, num_queries, key_type{7});
  auto retrieved              = cuda::make_buffer<key_type>(context.stream, context.mr, num_queries, cuda::no_init);
  const auto num_erased_slots = [&](const set_type& container) {
    return cuda::std::count(context.policy(), container.data(), container.data() + container.capacity(), erased);
  };
  // Whether `container` holds exactly the keys `[0, count)`.
  const auto holds_first_keys = [&](const set_type& container, int count) {
    const auto retrieved_end = container.retrieve_all(context.stream, retrieved.data());
    cuda::std::sort(context.policy(), retrieved.data(), retrieved_end);
    return retrieved_end - retrieved.data() == count
        && cuda::std::equal(context.policy(), retrieved.data(), retrieved_end, first);
  };

  REQUIRE(set.insert(context.stream, first, first + num_keys) == num_keys);

  // Empty ranges and absent keys erase nothing.
  set.erase(context.stream, first, first);
  set.erase_async(context.stream, first, first);
  set.erase(context.stream, first + num_keys, first + num_queries);
  REQUIRE(num_erased_slots(set) == 0);
  REQUIRE(holds_first_keys(set, num_keys));

  // Erased keys are neither found nor retrieved, and erasing them again has no effect.
  set.erase(context.stream, first + num_kept, first + num_keys);
  set.erase_async(context.stream, first + num_kept, first + num_queries);
  set.contains(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, num_kept));
  REQUIRE(num_erased_slots(set) == num_keys - num_kept);
  REQUIRE(holds_first_keys(set, num_kept));

  // Rehashing releases the erased slots and keeps the remaining keys.
  set.rehash(context.stream);
  REQUIRE(num_erased_slots(set) == 0);
  set.contains(context.stream, first, first + num_queries, found.begin());
  REQUIRE(context.matches(found.data(), num_queries, num_kept));

  // Duplicates within one launch erase each key once even under contention.
  const auto duplicates = cuda::transform_iterator{cuda::counting_iterator<int>{0}, duplicate_key<key_type>{}};
  set.erase(context.stream, duplicates, duplicates + 400);
  REQUIRE(num_erased_slots(set) == 17);
  // Duplicates competing for the erased slots are inserted once.
  REQUIRE(set.insert(context.stream, duplicates, duplicates + 400) == 17);
  REQUIRE(holds_first_keys(set, num_kept));

  set_type full{
    context.stream, context.mr, cuda::std::size_t{61}, cudax::cuco::empty_key{empty}, cudax::cuco::erased_key{erased}};
  const int capacity      = static_cast<int>(full.capacity());
  const int num_full_kept = capacity / 2;
  // The kept keys are inserted last, so the keys erased below occupy slots earlier in their probe sequences.
  REQUIRE(full.insert(context.stream, first + num_full_kept, first + capacity)
          == static_cast<cuda::std::size_t>(capacity - num_full_kept));
  REQUIRE(full.insert(context.stream, first, first + num_full_kept) == static_cast<cuda::std::size_t>(num_full_kept));
  full.erase(context.stream, first + num_full_kept, first + capacity);
  // A key stored behind an erased slot is not inserted again.
  REQUIRE(full.insert(context.stream, first, first + num_full_kept) == 0);
  // The set has no empty slot, so new keys are inserted into the erased slots.
  REQUIRE(full.insert(context.stream, first + num_full_kept, first + capacity)
          == static_cast<cuda::std::size_t>(capacity - num_full_kept));
  REQUIRE(num_erased_slots(full) == 0);
  REQUIRE(holds_first_keys(full, capacity));

  full.erase_async(context.stream, first + num_full_kept, first + capacity);
  // The kept keys are looked up before the erased keys compete with them for the erased slots.
  full.insert_and_find(context.stream, first, first + num_full_kept, found_keys.begin(), found.begin());
  full.insert_and_find(
    context.stream,
    first + num_full_kept,
    first + capacity,
    found_keys.begin() + num_full_kept,
    found.begin() + num_full_kept);
  REQUIRE(cuda::std::all_of(
    context.policy(),
    cuda::counting_iterator<int>{0},
    cuda::counting_iterator<int>{capacity},
    matches_insert_and_find<key_type>{found_keys.data(), found.data(), num_full_kept, capacity, empty}));
  REQUIRE(holds_first_keys(full, capacity));
}

#if TEST_KEY_TYPE == 0
C2H_TEST("fixed_capacity_set erase heterogeneous keys and custom equivalence",
         "[container][erase][heterogeneous]",
         cg_sizes,
         probing_kinds)
{
  [[maybe_unused]] constexpr int cg_size      = c2h::get<0, TestType>::value;
  [[maybe_unused]] constexpr int probing_kind = c2h::get<1, TestType>::value;
  using probing_type =
    cuda::std::conditional_t<probing_kind == 0,
                             cudax::cuco::linear_probing<cg_size, heterogeneous_hash>,
                             cudax::cuco::double_hashing<cg_size, heterogeneous_hash>>;
  using set_type = cudax::cuco::
    fixed_capacity_set<int, cuda::std::dynamic_extent, cuda::thread_scope_device, heterogeneous_equal, probing_type>;
  constexpr int num_keys = 37;
  test_context context;
  set_type set{
    context.stream,
    context.mr,
    cuda::std::size_t{100},
    cudax::cuco::empty_key{-100},
    cudax::cuco::erased_key{-102},
    {},
    probing_type{}};
  const auto first   = cuda::counting_iterator<int>{0};
  const auto input   = cuda::transform_iterator{first, make_heterogeneous_key<insert_key>{0}};
  const auto queries = cuda::transform_iterator{first, make_heterogeneous_key<query_key>{1}};
  auto found         = cuda::make_buffer<int>(context.stream, context.mr, 2 * num_keys, -1);

  // An odd query erases the stored even key.
  REQUIRE(set.insert(context.stream, input, input + num_keys) == num_keys);
  set.erase(context.stream, queries + num_keys / 2, queries + 2 * num_keys);
  set.contains(context.stream, queries, queries + 2 * num_keys, found.begin());
  REQUIRE(context.matches(found.data(), 2 * num_keys, num_keys / 2));
}

#  if _CCCL_HAS_EXCEPTIONS()
C2H_TEST("fixed_capacity_set erase reports launch failures", "[container][erase]")
{
  using key_type     = cuda::std::int32_t;
  using probing_type = cudax::cuco::linear_probing<1, cuda::hash<key_type>>;
  using set_type =
    cudax::cuco::fixed_capacity_set<key_type,
                                    cuda::std::dynamic_extent,
                                    cuda::thread_scope_device,
                                    cuda::std::equal_to<key_type>,
                                    probing_type>;
  using index_type = cuda::std::int64_t;

  const test_context context{};
  set_type set{context.stream,
               context.mr,
               cuda::std::size_t{16},
               cudax::cuco::empty_key{key_type{-1}},
               cudax::cuco::erased_key{key_type{-2}}};

  // A constant iterator describes a large range without allocating it. Its grid
  // exceeds the device limit but fits the unsigned launch dimension, so the
  // driver rejects the launch before executing any input access.
  const auto max_grid_x           = cuda::device_attributes::max_grid_dim_x(context.stream.device());
  const index_type invalid_grid_x = static_cast<index_type>(max_grid_x) + 1;
  REQUIRE(invalid_grid_x <= cuda::std::numeric_limits<unsigned>::max());
  const index_type num_inputs =
    invalid_grid_x * cudax::cuco::detail::__default_stride * cudax::cuco::detail::__default_block_size;
  REQUIRE(
    cudax::cuco::detail::__grid_size(num_inputs, set_type::cg_size) == static_cast<cuda::std::size_t>(invalid_grid_x));

  const auto first = cuda::constant_iterator<key_type, index_type>{key_type{0}};
  const auto last  = first + num_inputs;
  REQUIRE_THROWS_AS(set.erase_async(context.stream, first, last), cuda::cuda_error);
  REQUIRE_THROWS_AS(set.erase(context.stream, first, last), cuda::cuda_error);
  REQUIRE_NOTHROW(set.erase(context.stream, first, first + 1));
}

C2H_TEST("fixed_capacity_set erase requires a distinct erased key sentinel", "[container][erase]")
{
  // The sentinels of a key without operator== are compared bitwise.
  using set_type =
    cudax::cuco::fixed_capacity_set<hashed_key,
                                    cuda::std::dynamic_extent,
                                    cuda::thread_scope_device,
                                    distinct_keys,
                                    cudax::cuco::linear_probing<1, stored_hash>>;
  const test_context context{};
  const hashed_key sentinel{cuda::std::numeric_limits<cuda::std::uint32_t>::max(), -1};
  const auto first = cuda::transform_iterator{cuda::counting_iterator<cuda::std::int32_t>{0}, make_hashed_key{}};

  set_type set{context.stream, context.mr, cuda::std::size_t{16}, cudax::cuco::empty_key{sentinel}};
  REQUIRE_THROWS_AS(set.erase(context.stream, first, first + 1), std::logic_error);
  REQUIRE_THROWS_AS(set.erase_async(context.stream, first, first), std::logic_error);
  REQUIRE_THROWS_AS(
    (set_type{context.stream,
              context.mr,
              cuda::std::size_t{16},
              cudax::cuco::empty_key{sentinel},
              cudax::cuco::erased_key{sentinel}}),
    std::invalid_argument);
}
#  endif // _CCCL_HAS_EXCEPTIONS()
#endif // TEST_KEY_TYPE == 0
