// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/transform_input_output_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/memory.h>

#include <cuda/iterator>
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <unittest/unittest.h>

struct plus_one
{
  [[nodiscard]] _CCCL_HOST_DEVICE constexpr int operator()(const int val) const noexcept
  {
    return val + 1;
  }
};

using thrust_pointer = thrust::pointer<int, thrust::device_system_tag, int&>;

template <class Iter>
using transform_t = thrust::transform_iterator<plus_one, Iter>;

template <class Iter>
using cuda_transform_t = cuda::transform_iterator<plus_one, Iter>;

template <class Iter>
using transform_output_t = thrust::transform_output_iterator<plus_one, Iter>;

template <class Iter>
using transform_input_output_t = thrust::transform_input_output_iterator<plus_one, plus_one, Iter>;

// Returns the single raw pointer an iterator unwraps into
template <class Iter>
auto unwrap_single(const Iter& iter)
{
  const auto ptrs = cuda::__unwrap_iterator_adaptor(iter);
  STATIC_REQUIRE(cuda::std::tuple_size_v<decltype(ptrs)> == 1);
  return cuda::std::get<0>(ptrs);
}

template <class Iter, class Pointer>
void check_contiguous_storage()
{
  STATIC_REQUIRE(cuda::std::__has_cuda_std_to_address<Iter>);
  STATIC_REQUIRE(cuda::__is_contiguous_iterator_or_adaptor_v<Iter>);
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::__unwrapped_iterator_t<Iter>, cuda::std::tuple<Pointer>>);
  STATIC_REQUIRE(cuda::__iter_can_rebind<Iter, cuda::std::tuple<Pointer>>);
}

template <class Iter>
void check_contiguous_adaptor()
{
  STATIC_REQUIRE(cuda::__is_contiguous_iterator_or_adaptor_v<Iter>);
  STATIC_REQUIRE(cuda::__iter_can_unwrap<Iter>);
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::__unwrapped_iterator_t<Iter>, cuda::std::tuple<int*>>);
  STATIC_REQUIRE(cuda::__iter_can_rebind<Iter, cuda::std::tuple<int*>>);
}

// Output adaptors are not contiguous adaptors, but unwrap to their storage and can be rebuilt over other storage
template <class Iter>
void check_output_adaptor()
{
  STATIC_REQUIRE(!cuda::__is_contiguous_iterator_or_adaptor_v<Iter>);
  STATIC_REQUIRE(cuda::__iter_can_unwrap<Iter>);
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::__unwrapped_iterator_t<Iter>, cuda::std::tuple<int*>>);
}

TEST_CASE("contiguous iterator adaptor thrust storage", "[iterators]")
{
  // device_ptr storage cannot be rebuilt over a const pointer
  STATIC_REQUIRE(!cuda::__iter_can_rebind<thrust::device_ptr<int>, cuda::std::tuple<const int*>>);
  check_contiguous_storage<thrust_pointer, int*>();
  check_contiguous_storage<thrust::device_ptr<int>, int*>();
  check_contiguous_storage<thrust::host_vector<int>::iterator, int*>();
  check_contiguous_storage<thrust::host_vector<int>::const_iterator, const int*>();
  check_contiguous_storage<thrust::device_vector<int>::iterator, int*>();
  check_contiguous_storage<thrust::device_vector<int>::const_iterator, const int*>();

  int staged[] = {10, 20, 30, 40};

  thrust::device_vector<int> device_values(4);
  int* const storage = thrust::raw_pointer_cast(device_values.data());

  thrust_pointer pointer{storage};
  REQUIRE(unwrap_single(pointer) == storage);
  cuda::__rebind_iterator_adaptor(pointer, staged);
  REQUIRE(unwrap_single(pointer) == staged);

  thrust::device_ptr<int> device_pointer = device_values.data();
  REQUIRE(unwrap_single(device_pointer) == storage);
  cuda::__rebind_iterator_adaptor(device_pointer, staged);
  REQUIRE(unwrap_single(device_pointer) == staged);

  auto device_iter = device_values.begin();
  REQUIRE(unwrap_single(device_iter) == storage);
  cuda::__rebind_iterator_adaptor(device_iter, staged);
  REQUIRE(unwrap_single(device_iter) == staged);

  thrust::host_vector<int> host_values(4);
  auto host_iter = host_values.begin();
  REQUIRE(unwrap_single(host_iter) == host_values.data());
  cuda::__rebind_iterator_adaptor(host_iter, staged);
  REQUIRE(unwrap_single(host_iter) == staged);
}

TEST_CASE("contiguous iterator adaptor transform_iterator", "[iterators]")
{
  check_contiguous_adaptor<transform_t<int*>>();
  check_contiguous_adaptor<transform_t<thrust_pointer>>();
  check_contiguous_adaptor<transform_t<thrust::device_ptr<int>>>();
  check_contiguous_adaptor<transform_t<thrust::host_vector<int>::iterator>>();
  check_contiguous_adaptor<transform_t<thrust::device_vector<int>::iterator>>();

  int input[]  = {1, 2, 3, 4};
  int staged[] = {10, 20, 30, 40};

  auto iter = thrust::make_transform_iterator(input, plus_one{});
  REQUIRE(unwrap_single(iter + 2) == input + 2);
  REQUIRE(*iter == 2);

  cuda::__rebind_iterator_adaptor(iter, staged);
  REQUIRE(iter.base() == staged);
  REQUIRE(*iter == 11);

  // The rebuilt iterator reads the host buffer instead of device memory
  thrust::device_vector<int> device_values(4);
  auto device_iter = thrust::make_transform_iterator(device_values.begin(), plus_one{});
  REQUIRE(unwrap_single(device_iter) == thrust::raw_pointer_cast(device_values.data()));

  cuda::__rebind_iterator_adaptor(device_iter, staged);
  REQUIRE(unwrap_single(device_iter) == staged);
}

TEST_CASE("contiguous iterator adaptor nested transform_iterator", "[iterators]")
{
  check_contiguous_adaptor<transform_t<transform_t<int*>>>();
  check_contiguous_adaptor<transform_t<transform_t<thrust::device_ptr<int>>>>();
  check_contiguous_adaptor<transform_t<transform_t<thrust::host_vector<int>::iterator>>>();
  check_contiguous_adaptor<transform_t<transform_t<transform_t<int*>>>>();

  int input[]  = {1, 2, 3, 4};
  int staged[] = {10, 20, 30, 40};

  auto inner = thrust::make_transform_iterator(input, plus_one{});
  auto outer = thrust::make_transform_iterator(inner, plus_one{});
  REQUIRE(unwrap_single(outer) == input);
  REQUIRE(*outer == 3);

  cuda::__rebind_iterator_adaptor(outer, staged);
  REQUIRE(outer.base().base() == staged);
  REQUIRE(*outer == 12);

  auto outermost = thrust::make_transform_iterator(outer, plus_one{});
  REQUIRE(*outermost == 13);
  cuda::__rebind_iterator_adaptor(outermost, input);
  REQUIRE(unwrap_single(outermost) == input);
  REQUIRE(*outermost == 4);
}

TEST_CASE("contiguous iterator adaptor mixed thrust and libcu++ transform_iterator", "[iterators]")
{
  check_contiguous_adaptor<transform_t<cuda_transform_t<int*>>>();
  check_contiguous_adaptor<cuda_transform_t<transform_t<thrust::device_ptr<int>>>>();
  check_contiguous_adaptor<cuda_transform_t<transform_t<transform_t<thrust::device_ptr<int>>>>>();

  int input[]  = {1, 2, 3, 4};
  int staged[] = {10, 20, 30, 40};

  auto iter = cuda::make_transform_iterator(thrust::make_transform_iterator(input, plus_one{}), plus_one{});
  REQUIRE(unwrap_single(iter) == input);
  REQUIRE(*iter == 3);

  cuda::__rebind_iterator_adaptor(iter, staged);
  REQUIRE(iter.base().base() == staged);
  REQUIRE(*iter == 12);
}

TEST_CASE("contiguous iterator adaptor transform_iterator over non-contiguous iterators", "[iterators]")
{
  // The base of a counting iterator is its counter, so it is not unwrapped any further
  using counting = thrust::counting_iterator<int>;
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::__unwrapped_iterator_t<counting>, cuda::std::tuple<>>);
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::__unwrapped_iter_value_t<counting>, cuda::std::tuple<>>);
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::__unwrapped_iterator_t<transform_t<counting>>, cuda::std::tuple<>>);
  STATIC_REQUIRE(!cuda::__is_contiguous_iterator_or_adaptor_v<transform_t<counting>>);
  STATIC_REQUIRE(!cuda::__is_contiguous_iterator_or_adaptor_v<transform_t<cuda::counting_iterator<int>>>);
  STATIC_REQUIRE(!cuda::__iter_can_unwrap<counting>);
  STATIC_REQUIRE(!cuda::__iter_can_unwrap<transform_t<counting>>);
  STATIC_REQUIRE(!cuda::__iter_can_unwrap<transform_t<transform_t<counting>>>);

  auto iter = thrust::make_transform_iterator(counting{5}, plus_one{});
  cuda::__rebind_iterator_adaptor(iter, cuda::std::tuple<>{});
  REQUIRE(*iter == 6);

  // A reverse iterator holds a pointer, but does not traverse the storage forward
  using reverse = cuda::std::reverse_iterator<int*>;
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::__unwrapped_iterator_t<transform_t<reverse>>, cuda::std::tuple<>>);
  STATIC_REQUIRE(!cuda::__is_contiguous_iterator_or_adaptor_v<transform_t<reverse>>);
  STATIC_REQUIRE(!cuda::__iter_can_unwrap<transform_t<reverse>>);
}

TEST_CASE("contiguous iterator adaptor transform_output_iterator", "[iterators]")
{
  check_output_adaptor<transform_output_t<int*>>();
  check_output_adaptor<transform_output_t<transform_t<thrust::device_ptr<int>>>>();
  STATIC_REQUIRE(!cuda::__is_contiguous_iterator_or_adaptor_v<transform_output_t<thrust::counting_iterator<int>>>);

  int output[] = {1, 2, 3, 4};

  const auto iter = thrust::make_transform_output_iterator(output, plus_one{});
  REQUIRE(unwrap_single(iter) == output);

  const auto nested =
    thrust::make_transform_output_iterator(thrust::make_transform_iterator(output, plus_one{}), plus_one{});
  REQUIRE(unwrap_single(nested) == output);
}

TEST_CASE("contiguous iterator adaptor transform_input_output_iterator", "[iterators]")
{
  check_output_adaptor<transform_input_output_t<int*>>();
  check_output_adaptor<transform_input_output_t<thrust::host_vector<int>::iterator>>();
  STATIC_REQUIRE(
    !cuda::__is_contiguous_iterator_or_adaptor_v<transform_input_output_t<thrust::counting_iterator<int>>>);

  int values[] = {1, 2, 3, 4};

  const auto iter = thrust::make_transform_input_output_iterator(values, plus_one{}, plus_one{});
  REQUIRE(unwrap_single(iter) == values);
  REQUIRE(*iter == 2);

  thrust::host_vector<int> host_values(4);
  const auto over_vector = thrust::make_transform_input_output_iterator(host_values.begin(), plus_one{}, plus_one{});
  REQUIRE(unwrap_single(over_vector) == host_values.data());
}

TEST_CASE("contiguous iterator adaptor zip_iterator", "[iterators]")
{
  int input[]  = {1, 2, 3, 4};
  int staged[] = {10, 20, 30, 40};
  thrust::device_vector<int> device_values(4);
  const int* const storage = thrust::raw_pointer_cast(device_values.data());

  // The raw pointers of all iterators are unwrapped in depth-first order, iterators without storage are kept
  auto iter = thrust::make_zip_iterator(
    transform_t<int*>{input, plus_one{}}, thrust::counting_iterator<int>{7}, device_values.cbegin());
  using Iter = decltype(iter);
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::__unwrapped_iterator_t<Iter>, cuda::std::tuple<int*, const int*>>);
  STATIC_REQUIRE(cuda::__iter_can_unwrap<Iter>);
  REQUIRE(cuda::__unwrap_iterator_adaptor(iter + 1) == cuda::std::tuple<int*, const int*>{input + 1, storage + 1});

  // Rebind onto host storage. Only the host iterators are read, since the device iterator is now backed by host memory
  cuda::__rebind_iterator_adaptor(iter, cuda::std::tuple<int*, int*>{staged, input});
  REQUIRE(cuda::__unwrap_iterator_adaptor(iter) == cuda::std::tuple<int*, const int*>{staged, input});
  REQUIRE(cuda::std::get<0>(*iter) == 11);
  REQUIRE(cuda::std::get<1>(*iter) == 7);
}

TEST_CASE("contiguous iterator adaptor permutation_iterator", "[iterators]")
{
  // Only the index iterator is unwrapped, the permuted iterator is accessed randomly
  int values[]        = {1, 2, 3, 4};
  int indices[]       = {3, 2, 1, 0};
  int other_indices[] = {0, 1, 2, 3};

  auto iter  = thrust::make_permutation_iterator(values, indices);
  using Iter = decltype(iter);
  STATIC_REQUIRE(cuda::std::is_same_v<cuda::__unwrapped_iterator_t<Iter>, cuda::std::tuple<int*>>);
  STATIC_REQUIRE(cuda::__iter_can_unwrap<Iter>);
  REQUIRE(unwrap_single(iter) == indices);
  REQUIRE(*iter == 4);

  cuda::__rebind_iterator_adaptor(iter, other_indices);
  REQUIRE(unwrap_single(iter) == other_indices);
  REQUIRE(*iter == 1);
}
