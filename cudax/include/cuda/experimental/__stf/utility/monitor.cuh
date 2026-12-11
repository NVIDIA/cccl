//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief An object that is only reachable with its mutex locked
 */

#pragma once

#include <cuda/__cccl_config>

#if defined(_CCCL_IMPLICIT_SYSTEM_HEADER_GCC)
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <mutex>
#include <utility>

#ifdef UNITTESTED_FILE
#  include <thread>
#  include <type_traits>
#  include <vector>
#endif // UNITTESTED_FILE

namespace cuda::experimental::stf
{
/**
 * @brief Holds a `T` together with a mutex, and gives access to the `T` only while the mutex is locked.
 *
 * The object is hidden. The one way to reach it is `m->*f`, which locks the mutex, calls `f` with a
 * reference to the object, unlocks the mutex and returns what `f` returned:
 *
 * @code
 * monitor<::std::vector<int>> v;
 * v->*[](auto& vec) { vec.push_back(42); };
 * const size_t n = v->*[](const auto& vec) { return vec.size(); };
 * @endcode
 *
 * A `monitor` is movable when both `T` and `Mutex` are, and is never copyable. Moving does not lock: as with
 * any move, the caller makes sure that nothing else uses the source.
 *
 * @tparam T The type of the protected object
 * @tparam Mutex A type with `lock()` and `unlock()` (*BasicLockable*)
 */
template <typename T, typename Mutex = ::std::mutex>
class monitor
{
public:
  _CCCL_HIDE_FROM_ABI monitor() = default;

  //! Starts with `init` as the protected object
  _CCCL_HOST_API explicit monitor(T init)
      : obj(::std::move(init))
  {}

  monitor(const monitor&)                           = delete;
  monitor& operator=(const monitor&)                = delete;
  _CCCL_HIDE_FROM_ABI monitor(monitor&&)            = default;
  _CCCL_HIDE_FROM_ABI monitor& operator=(monitor&&) = default;

  //! Calls `f(object)` with the mutex locked and returns its result. A reference returned by `f` is passed
  //! through as a reference, and outlives the lock: return one only to something that is safe to use unlocked.
  template <typename F>
  _CCCL_HOST_API decltype(auto) operator->*(F&& f)
  {
    const ::std::scoped_lock guard(mtx);
    return ::std::forward<F>(f)(obj);
  }

  //! @overload
  template <typename F>
  _CCCL_HOST_API decltype(auto) operator->*(F&& f) const
  {
    const ::std::scoped_lock guard(mtx);
    return ::std::forward<F>(f)(obj);
  }

  //! Moves the object out, with the mutex locked. The monitor keeps a moved-from `T`. This is how to take the
  //! object for good, for instance to dispose of it outside the lock.
  [[nodiscard]] _CCCL_HOST_API T release()
  {
    const ::std::scoped_lock guard(mtx);
    return ::std::move(obj);
  }

  //! Exchanges the object with `other`, with the mutex locked
  _CCCL_HOST_API void swap(T& other)
  {
    const ::std::scoped_lock guard(mtx);
    ::std::swap(obj, other);
  }

private:
  T obj{};
  mutable Mutex mtx;
};

#ifdef UNITTESTED_FILE

// A movable mutex that counts, to observe what monitor does with it
struct __ut_monitor_mutex
{
  inline static int held  = 0;
  inline static int locks = 0;

  void lock()
  {
    ++held;
    ++locks;
  }

  void unlock()
  {
    --held;
  }
};

UNITTEST("monitor is movable when T and the mutex are, never copyable")
{
  static_assert(!::std::is_move_constructible_v<monitor<int>>);
  static_assert(!::std::is_move_assignable_v<monitor<int>>);
  static_assert(!::std::is_copy_constructible_v<monitor<int>>);

  static_assert(::std::is_move_constructible_v<monitor<int, __ut_monitor_mutex>>);
  static_assert(::std::is_move_assignable_v<monitor<int, __ut_monitor_mutex>>);
  static_assert(!::std::is_copy_constructible_v<monitor<int, __ut_monitor_mutex>>);
  static_assert(!::std::is_copy_assignable_v<monitor<int, __ut_monitor_mutex>>);

  monitor<::std::vector<int>, __ut_monitor_mutex> a(::std::vector<int>{1, 2, 3});
  monitor<::std::vector<int>, __ut_monitor_mutex> b(::std::move(a));
  EXPECT((b->*
          [](const auto& v) {
            return v.size();
          })
         == 3);
};

UNITTEST("monitor runs the function with the mutex locked")
{
  __ut_monitor_mutex::held  = 0;
  __ut_monitor_mutex::locks = 0;

  monitor<int, __ut_monitor_mutex> m(1);
  m->*[](int& i) {
    EXPECT(__ut_monitor_mutex::held == 1);
    i = 2;
  };
  EXPECT(__ut_monitor_mutex::held == 0);
  EXPECT(__ut_monitor_mutex::locks == 1);

  const auto& cm = m;
  const int seen = cm->*[](const int& i) {
    EXPECT(__ut_monitor_mutex::held == 1);
    return i;
  };
  EXPECT(seen == 2);
  EXPECT(__ut_monitor_mutex::held == 0);
  EXPECT(__ut_monitor_mutex::locks == 2);
};

UNITTEST("monitor passes a returned reference through")
{
  monitor<::std::vector<int>> m(::std::vector<int>{7, 8});
  static_assert(::std::is_same_v<decltype(m->*[](auto& v) -> int& {
                                   return v[1];
                                 }),
                                 int&>);
  static_assert(::std::is_same_v<decltype(m->*
                                          [](auto& v) {
                                            return v[1];
                                          }),
                                 int>);

  int& second = m->*[](auto& v) -> int& {
    return v[1];
  };
  second = 9;
  EXPECT((m->*
          [](const auto& v) {
            return v[1];
          })
         == 9);
};

UNITTEST("monitor release and swap")
{
  __ut_monitor_mutex::held  = 0;
  __ut_monitor_mutex::locks = 0;

  monitor<::std::vector<int>, __ut_monitor_mutex> m(::std::vector<int>{1, 2, 3});

  ::std::vector<int> other{4};
  m.swap(other);
  EXPECT(other.size() == 3);
  EXPECT(__ut_monitor_mutex::locks == 1);

  const ::std::vector<int> taken = m.release();
  EXPECT(taken.size() == 1);
  EXPECT(taken[0] == 4);
  EXPECT(__ut_monitor_mutex::locks == 2);
  EXPECT(__ut_monitor_mutex::held == 0);
};

UNITTEST("monitor serializes threads")
{
  const size_t nthreads = 8;
  const size_t niter    = 10000;

  monitor<size_t> counter;
  ::std::vector<::std::thread> threads;
  threads.reserve(nthreads);
  for (size_t t = 0; t < nthreads; t++)
  {
    threads.emplace_back([&] {
      for (size_t i = 0; i < niter; i++)
      {
        counter->*[](size_t& c) {
          ++c;
        };
      }
    });
  }
  for (auto& th : threads)
  {
    th.join();
  }

  EXPECT(counter.release() == nthreads * niter);
};

#endif // UNITTESTED_FILE
} // end namespace cuda::experimental::stf
