//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/utility>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>

#include <iterator>

#ifdef UNITTESTED_FILE
#  include <cuda/std/cassert>

#  include <vector>
#endif // UNITTESTED_FILE

#ifdef UNITTESTED_FILE
#  include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#endif

#include <cuda/experimental/__stf/utility/unittest.cuh>

namespace cuda::experimental::stf::reserved
{
// NOLINTNEXTLINE(readability-avoid-unconditional-preprocessor-if)
#if 0
/**
 * @brief Implementation of a cartesian product of multiple iterators
 *
 * This is an experimental class for now, and has no user in the code yet.
 */
template <typename... Iterators>
class CartesianProduct {
public:
    CartesianProduct(Iterators... begins, Iterators... ends) : begins(begins...), ends(ends...), current(begins...) {}

    bool is_end() const { return end_reached; }

    CartesianProduct& operator++() {
        increment_helper(::cuda::std::index_sequence_for<Iterators...> {});
        end_reached = (current == ends);
        return *this;
    }

    auto operator*() const { return current; }

    bool operator==(const CartesianProduct& other) const { return current == other.current; }

    bool operator!=(const CartesianProduct& other) const { return !(*this == other); }

private:
    template <::std::size_t... Is>
    void increment_helper(::cuda::std::index_sequence<Is...>) {
        (((::std::get<Is>(current) != ::std::get<Is>(ends) &&
                  ++diagonal > ::std::distance(::std::get<Is>(begins), ::std::get<Is>(current)))
                         ? (++::std::get<Is>(current), 0)
                         : 0),
                ...);
    }

    ::std::tuple<Iterators...> begins;
    ::std::tuple<Iterators...> ends;
    ::std::tuple<Iterators...> current;
    bool end_reached = false;

    // Keep track of the total "diagonal" (sum of indices)
    size_t diagonal = 0;
};

#  ifdef UNITTESTED_FILE
// This currently fails...
UNITTEST("cartesian product") {
    ::std::vector<int> numbers { 1, 2, 3 };
    ::std::vector<char> letters { 'a', 'b', 'c' };
    ::std::vector<double> decimals { 0.1, 0.2 };

    auto product =
            CartesianProduct<::std::vector<int>::iterator, ::std::vector<char>::iterator, ::std::vector<double>::iterator>(
                    numbers.begin(), letters.begin(), decimals.begin(), numbers.end(), letters.end(), decimals.end());

    while (!product.is_end()) {
        auto tuple = *product;
        ::std::cout << "(" << *(::std::get<0>(tuple)) << ", " << *(::std::get<1>(tuple)) << ", " << *(::std::get<2>(tuple))
                  << ")" << ::'\n';

        ++product;
    }
};

#  endif // UNITTESTED_FILE

#endif

// NOLINTNEXTLINE(readability-avoid-unconditional-preprocessor-if)
#if 0
class RangeIterator {
public:
    using value_type = size_t;
    _CCCL_HOST_DEVICE explicit RangeIterator(int value) : currentValue(value) {}

    _CCCL_HOST_DEVICE int operator*() const { return currentValue; }

    _CCCL_HOST_DEVICE RangeIterator& operator++() {
        ++currentValue;
        return *this;
    }

    _CCCL_HOST_DEVICE RangeIterator operator++(int) {
        RangeIterator temp = *this;
        ++(*this);
        return temp;
    }

    _CCCL_HOST_DEVICE bool operator==(const RangeIterator& other) const { return currentValue == other.currentValue; }

    _CCCL_HOST_DEVICE bool operator!=(const RangeIterator& other) const { return !(*this == other); }

private:
    int currentValue;
};
#endif

class RangeIterator
{
public:
  using value_type        = size_t;
  using difference_type   = ptrdiff_t;
  using pointer           = const value_type*;
  using reference         = const value_type&;
  using iterator_category = ::std::random_access_iterator_tag;

  _CCCL_HOST_DEVICE_API explicit RangeIterator(int value)
      : currentValue(value)
  {}

  _CCCL_HOST_DEVICE_API value_type operator*() const
  {
    return currentValue;
  }

  _CCCL_HOST_DEVICE_API RangeIterator& operator++()
  {
    ++currentValue;
    return *this;
  }

  _CCCL_HOST_DEVICE_API RangeIterator operator++(int)
  {
    RangeIterator temp = *this;
    ++(*this);
    return temp;
  }

  _CCCL_HOST_DEVICE_API RangeIterator& operator--()
  {
    --currentValue;
    return *this;
  }

  _CCCL_HOST_DEVICE_API RangeIterator operator--(int)
  {
    RangeIterator temp = *this;
    --(*this);
    return temp;
  }

  _CCCL_HOST_DEVICE_API RangeIterator& operator+=(difference_type n)
  {
    currentValue += static_cast<int>(n);
    return *this;
  }

  _CCCL_HOST_DEVICE_API RangeIterator operator+(difference_type n) const
  {
    RangeIterator result = *this;
    result += n;
    return result;
  }

  _CCCL_HOST_DEVICE_API RangeIterator& operator-=(difference_type n)
  {
    currentValue -= static_cast<int>(n);
    return *this;
  }

  _CCCL_HOST_DEVICE_API RangeIterator operator-(difference_type n) const
  {
    RangeIterator result = *this;
    result -= n;
    return result;
  }

  _CCCL_HOST_DEVICE_API difference_type operator-(const RangeIterator& other) const
  {
    return currentValue - other.currentValue;
  }

  _CCCL_HOST_DEVICE_API value_type operator[](difference_type n) const
  {
    return *(*this + n);
  }

  _CCCL_HOST_DEVICE_API bool operator==(const RangeIterator& other) const
  {
    return currentValue == other.currentValue;
  }

  _CCCL_HOST_DEVICE_API bool operator!=(const RangeIterator& other) const
  {
    return !(*this == other);
  }

  _CCCL_HOST_DEVICE_API bool operator<(const RangeIterator& other) const
  {
    return currentValue < other.currentValue;
  }

  _CCCL_HOST_DEVICE_API bool operator>(const RangeIterator& other) const
  {
    return currentValue > other.currentValue;
  }

  _CCCL_HOST_DEVICE_API bool operator<=(const RangeIterator& other) const
  {
    return currentValue <= other.currentValue;
  }

  _CCCL_HOST_DEVICE_API bool operator>=(const RangeIterator& other) const
  {
    return currentValue >= other.currentValue;
  }

private:
  int currentValue;
};

class Range
{
public:
  using value_type      = size_t;
  using iterator        = RangeIterator;
  using difference_type = iterator::difference_type;

  _CCCL_HOST_DEVICE_API explicit Range(int n)
      : beginIterator(0)
      , endIterator(n)
  {}

  _CCCL_HOST_DEVICE_API iterator begin() const
  {
    return beginIterator;
  }

  _CCCL_HOST_DEVICE_API iterator end() const
  {
    return endIterator;
  }

  _CCCL_HOST_DEVICE_API value_type size() const
  {
    return endIterator - beginIterator;
  }

  _CCCL_HOST_DEVICE_API value_type operator[](difference_type index) const
  {
    return *(beginIterator + index);
  }

private:
  iterator beginIterator;
  iterator endIterator;
};

#ifdef UNITTESTED_FILE
namespace reserved
{
template <typename T>
__global__ static void unit_test_range_func(T n) // NOLINT(cccl-hide-from-abi)
{
  const Range range(n);
  int sum = 0;
  for (const auto i : range)
  {
    // printf("CUDA %ld\n", i);
    sum++;
  }
  assert(sum == n);
}
} // namespace reserved

UNITTEST("range")
{
  const int n = 10;
  const Range range(n);

  ::std::vector<int> check(n);

  for (const auto num : range)
  {
    // fprintf(stderr, "->%d\n", num);
    check[num] = 1;
  }

  for (int i = 0; i < n; i++)
  {
    EXPECT(check[i] == 1);
  }

  ::cuda::experimental::stf::reserved::reserved::unit_test_range_func<<<1, 1>>>(n);
  ::cuda::experimental::stf::cuda_safe_call(::cudaDeviceSynchronize());
};
#endif // UNITTESTED_FILE

class StridedRangeIterator
{
public:
  using value_type        = size_t;
  using difference_type   = ptrdiff_t;
  using pointer           = const value_type*;
  using reference         = const value_type&;
  using iterator_category = ::std::random_access_iterator_tag;

  _CCCL_HOST_DEVICE_API explicit StridedRangeIterator(value_type value, difference_type stride)
      : currentValue(value)
      , stride(stride)
  {}

  _CCCL_HOST_DEVICE_API value_type operator*() const
  {
    return currentValue;
  }

  _CCCL_HOST_DEVICE_API StridedRangeIterator& operator++()
  {
    currentValue += stride;
    return *this;
  }

  _CCCL_HOST_DEVICE_API StridedRangeIterator operator++(int)
  {
    StridedRangeIterator temp = *this;
    ++(*this);
    return temp;
  }

  _CCCL_HOST_DEVICE_API StridedRangeIterator& operator--()
  {
    currentValue -= stride;
    return *this;
  }

  _CCCL_HOST_DEVICE_API StridedRangeIterator operator--(int)
  {
    StridedRangeIterator temp = *this;
    --(*this);
    return temp;
  }

  _CCCL_HOST_DEVICE_API StridedRangeIterator& operator+=(difference_type n)
  {
    currentValue += stride * n;
    return *this;
  }

  _CCCL_HOST_DEVICE_API StridedRangeIterator& operator-=(difference_type n)
  {
    currentValue -= stride * n;
    return *this;
  }

  _CCCL_HOST_DEVICE_API StridedRangeIterator operator+(difference_type n) const
  {
    return StridedRangeIterator(currentValue + (stride * n), stride);
  }

  _CCCL_HOST_DEVICE_API StridedRangeIterator operator-(difference_type n) const
  {
    return StridedRangeIterator(currentValue - (stride * n), stride);
  }

  _CCCL_HOST_DEVICE_API difference_type operator-(const StridedRangeIterator& other) const
  {
    return static_cast<difference_type>((currentValue - other.currentValue) / stride);
  }

  _CCCL_HOST_DEVICE_API bool operator==(const StridedRangeIterator& other) const
  {
    return currentValue == other.currentValue;
  }

  _CCCL_HOST_DEVICE_API bool operator!=(const StridedRangeIterator& other) const
  {
    return currentValue != other.currentValue;
  }

  _CCCL_HOST_DEVICE_API bool operator<(const StridedRangeIterator& other) const
  {
    return currentValue < other.currentValue;
  }

  _CCCL_HOST_DEVICE_API bool operator>(const StridedRangeIterator& other) const
  {
    return currentValue > other.currentValue;
  }

  _CCCL_HOST_DEVICE_API bool operator<=(const StridedRangeIterator& other) const
  {
    return currentValue <= other.currentValue;
  }

  _CCCL_HOST_DEVICE_API bool operator>=(const StridedRangeIterator& other) const
  {
    return currentValue >= other.currentValue;
  }

private:
  value_type currentValue;
  difference_type stride;
};

class StridedRange
{
public:
  using value_type      = size_t;
  using iterator        = StridedRangeIterator;
  using difference_type = iterator::difference_type;

  _CCCL_HOST_DEVICE_API explicit StridedRange(value_type start, value_type end, difference_type stride)
      : start_(start)
      , end_(end)
      , stride_(stride)
  {
    // Adjust end to the next multiple of stride if needed
    if (start > end)
    {
      end_ = start_;
    }
    else if ((end_ - start_) % stride_ != 0)
    {
      end_ = start_ + (stride_ * (((end_ - start_) / stride_) + 1));
    }
  }

  _CCCL_HOST_DEVICE_API iterator begin() const
  {
    return iterator(start_, stride_);
  }

  _CCCL_HOST_DEVICE_API iterator end() const
  {
    return iterator(end_, stride_);
  }

private:
  value_type start_;
  value_type end_;
  difference_type stride_;
};

#ifdef UNITTESTED_FILE
UNITTEST("StridedRange")
{
  const StridedRange range(12, 1024, 17);
  size_t cnt                = 0;
  const size_t expected_cnt = (1024 - 12 + 17 - 1) / 17;

  for (auto it = range.begin(); it != range.end(); ++it)
  {
    //        ::std::cout << *it << " ";
    EXPECT(cnt < expected_cnt);
    cnt++;
  }

  //    ::std::cout << ::'\n';

  EXPECT(cnt == expected_cnt);
};

UNITTEST("StridedRange loop")
{
  const size_t nthreads = 16;
  const size_t n        = 48;
  size_t cnt            = 0;
  for (size_t tid = 0; tid < nthreads; tid++)
  {
    const StridedRange range(tid, n, static_cast<::std::ptrdiff_t>(nthreads));
    //        ::std::cout << "Proc : " << tid << "=>";
    for (auto it = range.begin(); it != range.end(); ++it)
    {
      //            ::std::cout << *it << " ";
      EXPECT(cnt < n);
      cnt++;
    }
    //        ::std::cout << ::'\n';
  }

  EXPECT(cnt == n);
};

template <typename T>
__global__ static void unit_test_strided_range_func(T n) // NOLINT(cccl-hide-from-abi)
{
  const int tid      = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
  const int nthreads = static_cast<int>(gridDim.x * blockDim.x);
  const StridedRange r(tid, n, nthreads);
  for (const auto i : r)
  {
    //    printf("CUDA %ld\n", i);
  }
}

UNITTEST("StridedRange CUDA")
{
  const size_t n = 100;
  ::cuda::experimental::stf::reserved::unit_test_strided_range_func<<<4, 2>>>(n);
  ::cuda::experimental::stf::cuda_safe_call(::cudaDeviceSynchronize());
};
#endif // UNITTESTED_FILE
} // end namespace cuda::experimental::stf::reserved
