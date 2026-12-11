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
#include <shared_mutex>
#include <type_traits>
#include <utility>

#ifdef UNITTESTED_FILE
#  include <memory>
#  include <thread>
#  include <vector>
#endif // UNITTESTED_FILE

namespace cuda::experimental::stf
{
/**
 * @brief Holds a `T` together with a mutex, and gives access to the `T` only while the mutex is locked.
 *
 * The `T`, called the payload, is hidden. The way to reach it is `m->*f`, which locks the mutex, calls `f` with
 * a reference to the payload, unlocks the mutex and returns what `f` returned:
 *
 * @code
 * monitor<::std::vector<int>> v;
 * v->*[](auto& vec) { vec.push_back(42); };
 * const size_t n = v->*[](const auto& vec) { return vec.size(); };
 * @endcode
 *
 * A function that accepts a `const T` only reads. With a mutex that has `lock_shared()`, such as
 * `::std::shared_mutex`, it gets a shared lock: readers run together, writers run alone.
 *
 * @code
 * monitor<::std::vector<int>, ::std::shared_mutex> v;
 * v->*[](::std::vector<int>& vec) { vec.push_back(42); };                       // exclusive
 * const size_t n = v->*[](const ::std::vector<int>& vec) { return vec.size(); }; // shared
 * @endcode
 *
 * A `monitor` is copyable when `T` is and movable when `T` is. Neither operation touches the destination's
 * mutex or transfers the source's: a copy or a move locks the source and copies or moves its payload, and every
 * monitor keeps the mutex it was born with. A moved-from monitor holds a moved-from `T` and stays usable.
 *
 * @tparam T The type of the payload
 * @tparam Mutex A type with `lock()` and `unlock()` (*BasicLockable*), and optionally `lock_shared()` and
 *   `unlock_shared()`
 */
template <typename T, typename Mutex = ::std::mutex>
class monitor
{
  // `monitor` when T can be copied (moved), which makes the two functions taking it the copy (move) operations.
  // Otherwise a type nobody can name, and the class has no such operations.
  struct __disabled;
  using __copy_source = ::std::conditional_t<::std::is_copy_constructible_v<T>, monitor, __disabled>;
  using __move_source = ::std::conditional_t<::std::is_move_constructible_v<T>, monitor, __disabled>;

public:
  _CCCL_HIDE_FROM_ABI monitor() = default;

  //! Starts with `init` as the payload
  _CCCL_HOST_API explicit monitor(T init)
      : payload(::std::move(init))
  {}

  //! Copies the payload of `other` with the mutex of `other` locked
  _CCCL_HOST_API monitor(const __copy_source& other)
      : payload(other->*[](const T& p) {
        return p;
      })
  {}

  //! Copies the payload of `other`. The two mutexes are locked one after the other, never together.
  _CCCL_HOST_API monitor& operator=(const __copy_source& other)
  {
    T copy = other->*[](const T& p) {
      return p;
    };
    swap(copy);
    return *this;
  }

  //! Moves the payload out of `other` with the mutex of `other` locked. The mutex itself stays where it is.
  _CCCL_HOST_API monitor(__move_source&& other)
      : payload(other.release())
  {}

  //! Moves the payload out of `other`. The two mutexes are locked one after the other, never together.
  _CCCL_HOST_API monitor& operator=(__move_source&& other)
  {
    T moved = other.release();
    swap(moved);
    return *this;
  }

  //! Calls `f(payload)` with the mutex locked and returns its result. The parameter of `f` picks the lock:
  //!
  //! - `f` accepts a `const T` (`[](const T&)`, `[](T)`): read access. The lock is shared if `Mutex` has
  //!   `lock_shared()` (for instance `::std::shared_mutex`), so readers run together and only writers wait.
  //! - `f` needs a `T&`: write access, with the mutex locked exclusively.
  //!
  //! A generic `f` (`[](auto&)`, `[](const auto&)`) cannot be asked what it accepts without compiling its
  //! body, so it always gets write access here. To read with one, go through a const monitor.
  //!
  //! A reference returned by `f` is passed through as a reference, and outlives the lock: return one only to
  //! something that is safe to use unlocked.
  template <typename F>
  _CCCL_HOST_API decltype(auto) operator->*(F&& f)
  {
    if constexpr (monitor::__reads<F>(0))
    {
      return ::std::as_const(*this)->*::std::forward<F>(f);
    }
    else
    {
      const ::std::scoped_lock guard(mtx);
      return ::std::forward<F>(f)(payload);
    }
  }

  //! Read access through a const monitor: `f` gets a `const T&`, generic or not, under the read lock
  template <typename F>
  _CCCL_HOST_API decltype(auto) operator->*(F&& f) const
  {
    const auto guard = monitor::__read_lock(mtx, 0);
    return ::std::forward<F>(f)(payload);
  }

  //! Moves the payload out, with the mutex locked. The monitor keeps a moved-from `T`. This is how to take the
  //! payload for good, for instance to dispose of it outside the lock.
  [[nodiscard]] _CCCL_HOST_API T release()
  {
    const ::std::scoped_lock guard(mtx);
    return ::std::move(payload);
  }

  //! Exchanges the payload with `other`, with the mutex locked
  _CCCL_HOST_API void swap(T& other)
  {
    const ::std::scoped_lock guard(mtx);
    ::std::swap(payload, other);
  }

private:
  // Whether F asks for read access. Only a single, non-template `operator()` can be asked (preferred overload):
  // it has an address, and its parameter type is settled. Anything else counts as a writer.
  template <typename F>
  [[nodiscard]] _CCCL_HOST_API static constexpr auto __reads(int)
    -> decltype(&::std::remove_reference_t<F>::operator(), bool())
  {
    return ::std::is_invocable_v<F, const T&>;
  }

  template <typename F>
  [[nodiscard]] _CCCL_HOST_API static constexpr bool __reads(long)
  {
    return false;
  }

  // The lock for read access: shared when the mutex can do that (preferred overload), exclusive otherwise
  template <typename M>
  [[nodiscard]] _CCCL_HOST_API static auto __read_lock(M& m, int) -> decltype(m.lock_shared(), ::std::shared_lock<M>(m))
  {
    return ::std::shared_lock<M>(m);
  }

  template <typename M>
  [[nodiscard]] _CCCL_HOST_API static ::std::scoped_lock<M> __read_lock(M& m, long)
  {
    return ::std::scoped_lock<M>(m);
  }

  T payload{};
  mutable Mutex mtx;
};

#ifdef UNITTESTED_FILE

// A mutex that counts, to observe what monitor does with it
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

// A reader/writer mutex that counts
struct __ut_monitor_shared_mutex
{
  inline static int exclusive = 0;
  inline static int shared    = 0;

  void lock()
  {
    ++exclusive;
  }

  void unlock() {}

  void lock_shared()
  {
    ++shared;
  }

  void unlock_shared() {}
};

UNITTEST("monitor picks the lock from the parameter of the function")
{
  auto& exclusive = __ut_monitor_shared_mutex::exclusive;
  auto& shared    = __ut_monitor_shared_mutex::shared;
  exclusive       = 0;
  shared          = 0;

  monitor<int, __ut_monitor_shared_mutex> m(1);

  // T&: write
  m->*[](int& i) {
    i = 2;
  };
  EXPECT(exclusive == 1);
  EXPECT(shared == 0);

  // const T&: read
  const int by_ref = m->*[](const int& i) {
    return i;
  };
  EXPECT(by_ref == 2);
  EXPECT(exclusive == 1);
  EXPECT(shared == 1);

  // T: read, the copy is made under the lock
  const int by_value = m->*[](int i) {
    return i;
  };
  EXPECT(by_value == 2);
  EXPECT(exclusive == 1);
  EXPECT(shared == 2);

  // Generic: write, even if it would accept a const T. Asking would compile the body of this one with a
  // const int and fail.
  m->*[](auto& i) {
    i = 3;
  };
  const int generic = m->*[](const auto& i) {
    return i;
  };
  EXPECT(generic == 3);
  EXPECT(exclusive == 3);
  EXPECT(shared == 2);

  // A const monitor reads, generic or not
  const int through_const = ::std::as_const(m)->*[](const auto& i) {
    return i;
  };
  EXPECT(through_const == 3);
  EXPECT(exclusive == 3);
  EXPECT(shared == 3);

  // Copying reads the source
  const monitor<int, __ut_monitor_shared_mutex> copy(m);
  EXPECT(exclusive == 3);
  EXPECT(shared == 4);

  // release and swap write
  int other = 4;
  m.swap(other);
  EXPECT(m.release() == 4);
  EXPECT(exclusive == 5);
  EXPECT(shared == 4);
};

UNITTEST("monitor lets two readers in together")
{
  monitor<int, ::std::shared_mutex> m(42);

  // The second reader runs while the first is still inside. With an exclusive lock this would never return.
  const int seen = m->*[&](const int&) {
    int inner = 0;
    ::std::thread reader([&] {
      inner = m->*[](const int& i) {
        return i;
      };
    });
    reader.join();
    return inner;
  };
  EXPECT(seen == 42);
};

UNITTEST("monitor is copyable when T is, movable when T is")
{
  using move_only = ::std::unique_ptr<int>;
  using immobile  = ::std::mutex;

  static_assert(::std::is_copy_constructible_v<monitor<int>>);
  static_assert(::std::is_copy_assignable_v<monitor<int>>);
  static_assert(::std::is_move_constructible_v<monitor<int>>);
  static_assert(::std::is_move_assignable_v<monitor<int>>);

  static_assert(!::std::is_copy_constructible_v<monitor<move_only>>);
  static_assert(!::std::is_copy_assignable_v<monitor<move_only>>);
  static_assert(::std::is_move_constructible_v<monitor<move_only>>);
  static_assert(::std::is_move_assignable_v<monitor<move_only>>);

  static_assert(!::std::is_copy_constructible_v<monitor<immobile>>);
  static_assert(!::std::is_copy_assignable_v<monitor<immobile>>);
  static_assert(!::std::is_move_constructible_v<monitor<immobile>>);
  static_assert(!::std::is_move_assignable_v<monitor<immobile>>);
};

UNITTEST("monitor copies with the source locked")
{
  monitor<::std::vector<int>, __ut_monitor_mutex> a(::std::vector<int>{1, 2, 3});

  __ut_monitor_mutex::held  = 0;
  __ut_monitor_mutex::locks = 0;
  const monitor<::std::vector<int>, __ut_monitor_mutex> b(a);
  EXPECT(__ut_monitor_mutex::locks == 1);

  monitor<::std::vector<int>, __ut_monitor_mutex> c;
  c = b;
  EXPECT(__ut_monitor_mutex::locks == 3); // the source, then the destination
  EXPECT(__ut_monitor_mutex::held == 0);

  a->*[](auto& v) {
    v.clear();
  };
  EXPECT((c->*
          [](const auto& v) {
            return v.size();
          })
         == 3);
};

UNITTEST("monitor moves the payload with the source locked, and no mutex")
{
  using move_only  = ::std::unique_ptr<int>;
  const auto value = [](const move_only& p) {
    return p ? *p : -1;
  };

  // ::std::mutex cannot move: only the payload does
  monitor<move_only> a(::std::make_unique<int>(42));
  monitor<move_only> b(::std::move(a));
  EXPECT((a->*value) == -1);
  EXPECT((b->*value) == 42);

  __ut_monitor_mutex::held  = 0;
  __ut_monitor_mutex::locks = 0;
  monitor<move_only, __ut_monitor_mutex> c(::std::make_unique<int>(1));
  monitor<move_only, __ut_monitor_mutex> d(::std::move(c));
  EXPECT(__ut_monitor_mutex::locks == 1);

  monitor<move_only, __ut_monitor_mutex> e(::std::make_unique<int>(2));
  e = ::std::move(d);
  EXPECT(__ut_monitor_mutex::locks == 3); // the source, then the destination
  EXPECT(__ut_monitor_mutex::held == 0);
  EXPECT((d->*value) == -1);
  EXPECT((e->*value) == 1);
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
  const auto by_ref = [](auto& v) -> int& {
    return v[1];
  };
  const auto by_value = [](const auto& v) {
    return v[1];
  };
  static_assert(::std::is_same_v<decltype(m->*by_ref), int&>);
  static_assert(::std::is_same_v<decltype(m->*by_value), int>);

  int& second = m->*by_ref;
  second      = 9;
  EXPECT((m->*by_value) == 9);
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
