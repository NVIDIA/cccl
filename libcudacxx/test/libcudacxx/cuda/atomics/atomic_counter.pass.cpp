//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: libcpp-has-no-threads

// The counters are only available in device code, so the test does nothing on the host.

// <cuda/atomic_counter>

// template <class T, thread_scope Scope = thread_scope_device> class atomic_counter_ref;
// template <class T, thread_scope Scope = thread_scope_device> class atomic_counter;
// template <class T> atomic_counter_ref(T&) -> atomic_counter_ref<T>;

#include <cuda/atomic_counter>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include "test_macros.h"

#if TEST_CUDA_COMPILATION()

template <class T, cuda::thread_scope Scope>
TEST_DEVICE_FUNC void test_ref(T& storage)
{
  using Ref = cuda::atomic_counter_ref<T, Scope>;
  static_assert(cuda::std::is_same_v<typename Ref::value_type, T>);
  static_assert(cuda::std::is_same_v<typename Ref::difference_type, T>);
  static_assert(cuda::std::is_nothrow_copy_constructible_v<Ref>);
  static_assert(!cuda::std::is_copy_assignable_v<Ref>);
  static_assert(!cuda::std::is_convertible_v<T&, Ref>);
  static_assert(sizeof(Ref) == sizeof(T*));
  static_assert(cuda::std::is_same_v<decltype(cuda::atomic_counter_ref{storage}), cuda::atomic_counter_ref<T>>);

  storage = T{5};
  Ref ref{storage};
  static_assert(cuda::std::is_same_v<decltype(ref.load()), T>);
  static_assert(cuda::std::is_same_v<decltype(ref.store(T{})), void>);
  static_assert(cuda::std::is_same_v<decltype(ref.fetch_add(T{})), T>);
  static_assert(cuda::std::is_same_v<decltype(ref.fetch_sub(T{})), T>);
  static_assert(noexcept(ref.load()));
  static_assert(noexcept(ref.store(T{})));
  static_assert(noexcept(ref.fetch_add(T{})));
  static_assert(cuda::std::is_same_v<decltype(ref.fetch_or(T{})), T>);
  static_assert(cuda::std::is_same_v<decltype(ref.fetch_min(T{})), T>);
  static_assert(cuda::std::is_same_v<decltype(ref.fetch_max(T{})), T>);
  static_assert(noexcept(ref.fetch_sub(T{})));
  static_assert(noexcept(ref.fetch_or(T{})));
  static_assert(noexcept(ref.fetch_min(T{})));
  static_assert(noexcept(ref.fetch_max(T{})));

  assert(ref.load() == T{5});
  ref.store(T{10});
  assert(storage == T{10});

  assert(ref.fetch_add(T{3}) == T{10});
  assert(ref.load() == T{13});
  assert(ref.fetch_sub(T{4}) == T{13});
  assert(ref.load() == T{9});

  assert(++ref == T{10});
  assert(ref++ == T{10});
  assert(ref.load() == T{11});
  assert(--ref == T{10});
  assert(ref-- == T{10});
  assert(ref.load() == T{9});

  assert((ref += T{6}) == T{15});
  assert((ref -= T{20}) == static_cast<T>(-5));
  assert(ref.load() == static_cast<T>(-5));

  // a copy refers to the same object
  Ref copy{ref};
  assert(copy.fetch_add(T{5}) == static_cast<T>(-5));
  assert(ref.load() == T{0});

  // the bitwise or keeps the bits that are already set
  ref.store(T{5});
  assert(ref.fetch_or(T{3}) == T{5});
  assert(ref.load() == T{7});
  assert(ref.fetch_or(T{0}) == T{7});
  assert(ref.fetch_or(static_cast<T>(-8)) == T{7});
  assert(ref.load() == static_cast<T>(-1));

  // the minimum and maximum only replace the value when they improve on it
  ref.store(T{7});
  assert(ref.fetch_min(T{9}) == T{7});
  assert(ref.load() == T{7});
  assert(ref.fetch_min(T{7}) == T{7});
  assert(ref.fetch_min(T{3}) == T{7});
  assert(ref.load() == T{3});
  assert(ref.fetch_max(T{2}) == T{3});
  assert(ref.load() == T{3});
  assert(ref.fetch_max(T{3}) == T{3});
  assert(ref.fetch_max(T{8}) == T{3});
  assert(ref.load() == T{8});

  // the comparison respects the signedness of the value type
  const T low  = cuda::std::numeric_limits<T>::min();
  const T high = cuda::std::numeric_limits<T>::max();
  ref.store(T{1});
  assert(ref.fetch_max(static_cast<T>(-1)) == T{1});
  assert(ref.load() == (cuda::std::is_signed_v<T> ? T{1} : high));
  ref.store(T{1});
  assert(ref.fetch_min(static_cast<T>(-1)) == T{1});
  assert(ref.load() == (cuda::std::is_signed_v<T> ? static_cast<T>(-1) : T{1}));
  ref.store(T{1});
  assert(ref.fetch_max(high) == T{1});
  assert(ref.fetch_min(low) == high);
  assert(ref.load() == low);

  // the arithmetic wraps around
  ref.store(cuda::std::numeric_limits<T>::max());
  assert(ref.fetch_add(T{1}) == cuda::std::numeric_limits<T>::max());
  assert(ref.load() == cuda::std::numeric_limits<T>::min());
  assert(ref.fetch_sub(T{1}) == cuda::std::numeric_limits<T>::min());
  assert(ref.load() == cuda::std::numeric_limits<T>::max());
}

template <class T, cuda::thread_scope Scope>
TEST_DEVICE_FUNC void test_owning(cuda::atomic_counter<T, Scope>& counter)
{
  using Counter = cuda::atomic_counter<T, Scope>;
  static_assert(cuda::std::is_same_v<typename Counter::value_type, T>);
  static_assert(cuda::std::is_same_v<typename Counter::difference_type, T>);
  static_assert(sizeof(Counter) == sizeof(T));
  static_assert(alignof(Counter) == alignof(T));
  static_assert(cuda::std::is_trivially_default_constructible_v<Counter>);
  static_assert(cuda::std::is_trivially_destructible_v<Counter>);
  static_assert(cuda::std::is_standard_layout_v<Counter>);
  static_assert(cuda::std::is_nothrow_constructible_v<Counter, T>);
  static_assert(!cuda::std::is_copy_constructible_v<Counter>);
  static_assert(!cuda::std::is_copy_assignable_v<Counter>);
  static_assert(cuda::std::is_same_v<decltype(counter.ref()), cuda::atomic_counter_ref<T, Scope>>);

  counter.store(T{10});
  assert(counter.load() == T{10});
  assert(cuda::std::as_const(counter).load() == T{10});

  assert(counter.fetch_add(T{3}) == T{10});
  assert(counter.fetch_sub(T{4}) == T{13});
  assert(++counter == T{10});
  assert(counter++ == T{10});
  assert(--counter == T{10});
  assert(counter-- == T{10});
  assert((counter += T{6}) == T{15});
  assert((counter -= T{20}) == static_cast<T>(-5));
  counter.store(T{5});
  assert(counter.fetch_min(T{2}) == T{5});
  assert(counter.fetch_max(T{9}) == T{2});
  assert(counter.fetch_or(T{6}) == T{9});
  assert(counter.load() == T{15});
  counter.store(static_cast<T>(-5));

  assert(counter.ref().fetch_add(T{5}) == static_cast<T>(-5));
  assert(counter.load() == T{0});
}

// Every named operation takes the memory orders that are valid for it as trailing argument.
template <class T, cuda::thread_scope Scope>
TEST_DEVICE_FUNC void test_orders(T& storage, cuda::atomic_counter<T, Scope>& counter)
{
  cuda::atomic_counter_ref<T, Scope> ref{storage};
  static_assert(cuda::std::is_same_v<decltype(ref.load(cuda::memory_order_acquire)), T>);
  static_assert(cuda::std::is_same_v<decltype(ref.store(T{}, cuda::memory_order_release)), void>);
  static_assert(cuda::std::is_same_v<decltype(ref.fetch_add(T{}, cuda::memory_order_acq_rel)), T>);
  static_assert(cuda::std::is_same_v<decltype(ref.fetch_sub(T{}, cuda::memory_order_seq_cst)), T>);
  static_assert(noexcept(ref.load(cuda::memory_order_acquire)));
  static_assert(noexcept(ref.store(T{}, cuda::memory_order_release)));
  static_assert(noexcept(ref.fetch_add(T{}, cuda::memory_order_acq_rel)));
  static_assert(noexcept(ref.fetch_sub(T{}, cuda::memory_order_seq_cst)));

  constexpr cuda::memory_order orders[] = {
    cuda::memory_order_relaxed,
    cuda::memory_order_consume,
    cuda::memory_order_acquire,
    cuda::memory_order_release,
    cuda::memory_order_acq_rel,
    cuda::memory_order_seq_cst};
  for (const cuda::memory_order order : orders)
  {
    const bool is_load_order = order != cuda::memory_order_release && order != cuda::memory_order_acq_rel;
    const bool is_store_order =
      order == cuda::memory_order_relaxed || order == cuda::memory_order_release || order == cuda::memory_order_seq_cst;

    ref.store(T{4}, is_store_order ? order : cuda::memory_order_relaxed);
    counter.store(T{4}, is_store_order ? order : cuda::memory_order_relaxed);
    assert(ref.load(is_load_order ? order : cuda::memory_order_relaxed) == T{4});
    assert(cuda::std::as_const(counter).load(is_load_order ? order : cuda::memory_order_relaxed) == T{4});

    assert(ref.fetch_add(T{2}, order) == T{4});
    assert(ref.fetch_sub(T{1}, order) == T{6});
    assert(storage == T{5});
    assert(counter.fetch_add(T{2}, order) == T{4});
    assert(counter.fetch_sub(T{1}, order) == T{6});
    assert(counter.load() == T{5});

    if constexpr (cuda::std::is_integral_v<T>)
    {
      assert(ref.fetch_or(T{2}, order) == T{5});
      assert(ref.fetch_min(T{3}, order) == T{7});
      assert(ref.fetch_max(T{8}, order) == T{3});
      assert(storage == T{8});
      assert(counter.fetch_or(T{8}, order) == T{5});
      assert(counter.fetch_min(T{1}, order) == T{13});
      assert(counter.fetch_max(T{2}, order) == T{1});
      assert(counter.load() == T{2});
    }
  }
}

template <class Counter, class = void>
constexpr bool has_fetch_or = false;
template <class Counter>
constexpr bool has_fetch_or<Counter, cuda::std::void_t<decltype(cuda::std::declval<Counter&>().fetch_or({}))>> = true;

template <class Counter, class = void>
constexpr bool has_fetch_min = false;
template <class Counter>
constexpr bool has_fetch_min<Counter, cuda::std::void_t<decltype(cuda::std::declval<Counter&>().fetch_min({}))>> = true;

template <class Counter, class = void>
constexpr bool has_fetch_max = false;
template <class Counter>
constexpr bool has_fetch_max<Counter, cuda::std::void_t<decltype(cuda::std::declval<Counter&>().fetch_max({}))>> = true;

template <class Counter, class = void>
constexpr bool has_increment = false;
template <class Counter>
constexpr bool has_increment<Counter,
                             cuda::std::void_t<decltype(++cuda::std::declval<Counter&>()),
                                               decltype(cuda::std::declval<Counter&>()++),
                                               decltype(--cuda::std::declval<Counter&>()),
                                               decltype(cuda::std::declval<Counter&>()--)>> = true;

// bitwise or, minimum, maximum, increment and decrement are only available for integers
static_assert(has_fetch_or<cuda::atomic_counter_ref<int>>);
static_assert(has_fetch_min<cuda::atomic_counter_ref<int>>);
static_assert(has_fetch_max<cuda::atomic_counter_ref<int>>);
static_assert(has_increment<cuda::atomic_counter_ref<int>>);
static_assert(has_fetch_or<cuda::atomic_counter<cuda::std::uint64_t>>);
static_assert(has_fetch_min<cuda::atomic_counter<cuda::std::uint64_t>>);
static_assert(has_fetch_max<cuda::atomic_counter<cuda::std::uint64_t>>);
static_assert(has_increment<cuda::atomic_counter<cuda::std::uint64_t>>);
static_assert(!has_fetch_or<cuda::atomic_counter_ref<float>>);
static_assert(!has_fetch_min<cuda::atomic_counter_ref<float>>);
static_assert(!has_fetch_max<cuda::atomic_counter_ref<float>>);
static_assert(!has_increment<cuda::atomic_counter_ref<float>>);
static_assert(!has_fetch_or<cuda::atomic_counter<double>>);
static_assert(!has_fetch_min<cuda::atomic_counter<double>>);
static_assert(!has_fetch_max<cuda::atomic_counter<double>>);
static_assert(!has_increment<cuda::atomic_counter<double>>);

template <class T, cuda::thread_scope Scope>
TEST_DEVICE_FUNC void test_floating_point(T& storage, cuda::atomic_counter<T, Scope>& counter)
{
  using Ref = cuda::atomic_counter_ref<T, Scope>;
  static_assert(cuda::std::is_same_v<typename Ref::value_type, T>);
  static_assert(sizeof(cuda::atomic_counter<T, Scope>) == sizeof(T));
  static_assert(alignof(cuda::atomic_counter<T, Scope>) == alignof(T));

  storage = T{1.5};
  Ref ref{storage};
  static_assert(cuda::std::is_same_v<decltype(ref.load()), T>);
  static_assert(cuda::std::is_same_v<decltype(ref.fetch_add(T{})), T>);
  static_assert(cuda::std::is_same_v<decltype(ref.fetch_sub(T{})), T>);

  assert(ref.load() == T{1.5});
  ref.store(T{-2.25});
  assert(storage == T{-2.25});
  assert(ref.fetch_add(T{0.75}) == T{-2.25});
  assert(ref.load() == T{-1.5});
  assert(ref.fetch_sub(T{2.5}) == T{-1.5});
  assert(ref.load() == T{-4});
  assert((ref += T{4.5}) == T{0.5});
  assert((ref -= T{0.25}) == T{0.25});
  assert(storage == T{0.25});

  counter.store(T{8});
  assert(counter.load() == T{8});
  assert(counter.fetch_add(T{0.5}) == T{8});
  assert(counter.fetch_sub(T{1.5}) == T{8.5});
  assert((counter += T{3}) == T{10});
  assert((counter -= T{10}) == T{0});
  assert(counter.ref().load() == T{0});
}

constexpr int thread_count = 1024;

// All threads of the block add to one counter and subtract from another one. The values are exactly representable, so
// the result does not depend on the order of the operations.
template <class T, cuda::thread_scope Scope>
TEST_DEVICE_FUNC void test_device_floating_point()
{
  __shared__ T storage;
  __shared__ cuda::atomic_counter<T, Scope> counter;

  if (threadIdx.x == 0)
  {
    test_floating_point<T, Scope>(storage, counter);
    test_orders<T, Scope>(storage, counter);
    storage = T{-16};
    counter.store(T{0});
  }
  __syncthreads();

  cuda::atomic_counter_ref<T, Scope> ref{storage};
  ref.fetch_add(T{0.25}, cuda::memory_order_acquire);
  counter.fetch_sub(T{2}, cuda::memory_order_acq_rel);
  __syncthreads();

  assert(ref.load(cuda::memory_order_acquire) == static_cast<T>(thread_count / 4 - 16));
  assert(counter.load(cuda::memory_order_seq_cst) == static_cast<T>(-2 * thread_count));
  __syncthreads();
}

template <class T>
TEST_DEVICE_FUNC void test_device_floating_point()
{
  test_device_floating_point<T, cuda::thread_scope_system>();
  test_device_floating_point<T, cuda::thread_scope_device>();
  test_device_floating_point<T, cuda::thread_scope_block>();

  // with thread scope the counter may have automatic storage duration
  T storage{};
  cuda::atomic_counter<T, cuda::thread_scope_thread> counter{T{42}};
  assert(counter.load() == T{42});
  test_floating_point<T, cuda::thread_scope_thread>(storage, counter);
  test_orders<T, cuda::thread_scope_thread>(storage, counter);
}

// All threads of the block increment one counter, decrement another one, set a bit and propose a minimum and a
// maximum, with different memory orders. Every thread must observe a distinct value of the first counter, and no
// update may be lost.
template <class T, cuda::thread_scope Scope>
TEST_DEVICE_FUNC void test_device()
{
  __shared__ T storage;
  __shared__ cuda::atomic_counter<T, Scope> counter;
  __shared__ bool seen[thread_count];
  __shared__ T bits;
  __shared__ T smallest;
  __shared__ T largest;

  using U = cuda::std::make_unsigned_t<T>;

  // start below zero, so that the unsigned counters wrap around
  constexpr T start = static_cast<T>(-thread_count / 2);

  if (threadIdx.x == 0)
  {
    test_ref<T, Scope>(storage);
    test_owning<T, Scope>(counter);
    test_orders<T, Scope>(storage, counter);
    storage  = start;
    bits     = T{0};
    smallest = cuda::std::numeric_limits<T>::max();
    largest  = cuda::std::numeric_limits<T>::min();
    counter.store(T{0});
  }
  seen[threadIdx.x] = false;
  __syncthreads();

  cuda::atomic_counter_ref<T, Scope> ref{storage};
  const T old                                       = ref++;
  seen[static_cast<U>(old) - static_cast<U>(start)] = true;
  counter -= T{2};
  cuda::atomic_counter_ref<T, Scope>{bits}.fetch_or(
    static_cast<T>(U{1} << (threadIdx.x % (sizeof(T) * 8))), cuda::memory_order_release);
  cuda::atomic_counter_ref<T, Scope>{smallest}.fetch_min(static_cast<T>(threadIdx.x + 3), cuda::memory_order_acq_rel);
  cuda::atomic_counter_ref<T, Scope>{largest}.fetch_max(static_cast<T>(threadIdx.x + 3), cuda::memory_order_seq_cst);
  __syncthreads();

  assert(seen[threadIdx.x]);
  assert(ref.load() == static_cast<T>(thread_count / 2));
  assert(counter.load() == static_cast<T>(-2 * thread_count));
  assert(bits == static_cast<T>(-1));
  assert(smallest == T{3});
  assert(largest == static_cast<T>(thread_count + 2));
  __syncthreads();
}

template <class T>
TEST_DEVICE_FUNC void test_device_thread_scope()
{
  // with thread scope the counter may have automatic storage duration
  T storage{};
  test_ref<T, cuda::thread_scope_thread>(storage);

  cuda::atomic_counter<T, cuda::thread_scope_thread> counter{T{42}};
  assert(counter.load() == T{42});
  test_owning<T, cuda::thread_scope_thread>(counter);
  test_orders<T, cuda::thread_scope_thread>(storage, counter);
}

template <class T>
TEST_DEVICE_FUNC void test_device()
{
  assert(blockDim.x == thread_count);
  test_device<T, cuda::thread_scope_system>();
  test_device<T, cuda::thread_scope_device>();
  test_device<T, cuda::thread_scope_block>();
  test_device_thread_scope<T>();
}

TEST_DEVICE_FUNC void test_device()
{
  static_assert(cuda::std::is_same_v<cuda::atomic_counter<int>, cuda::atomic_counter<int, cuda::thread_scope_device>>);
  static_assert(
    cuda::std::is_same_v<cuda::atomic_counter_ref<int>, cuda::atomic_counter_ref<int, cuda::thread_scope_device>>);

  test_device<int>();
  test_device<unsigned int>();
  test_device<long>();
  test_device<unsigned long>();
  test_device<long long>();
  test_device<unsigned long long>();
  test_device<char32_t>();
  test_device_floating_point<float>();
  test_device_floating_point<double>();
}

#endif // TEST_CUDA_COMPILATION()

int main(int, char**)
{
  NV_DISPATCH_TARGET(NV_IS_HOST, (cuda_thread_count = 1024;), NV_IS_DEVICE, (test_device();));

  return 0;
}
