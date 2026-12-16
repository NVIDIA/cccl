//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief Reusable utilities to build asynchronous memory allocators and deal with memory pinning
 */

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__host_stdlib/cstdio>
#include <cuda/std/cassert>
#include <cuda/std/source_location>

#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/exception_policy.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef UNITTESTED_FILE
#  include <string>
#endif // UNITTESTED_FILE

namespace cuda::experimental::stf
{
namespace reserved
{
// host-allocated pool, modeled as a hashtable keyed by size
_CCCL_HOST_API inline auto& host_pool()
{
  static ::std::unordered_multimap<size_t, void*> result;
  return result;
}

// managed memory pool, modeled as a hashtable keyed by size
_CCCL_HOST_API inline auto& managed_pool()
{
  static ::std::unordered_multimap<size_t, void*> result;
  return result;
}

// maximum number of entries in the host-allocated pool
inline constexpr size_t maxPoolEntries = 16 * 1024;
} // namespace reserved

/**
 * @brief Allocates memory on host and returns a pointer to it. Uses a pool of previous allocations.
 *
 * @param sz Number of bytes to allocate
 * @return void* pointer to allocated data
 */
_CCCL_HOST_API inline void* allocateHostMemory(size_t sz)
{
  auto& pool = ::cuda::experimental::stf::reserved::host_pool();
  if (const auto i = pool.find(sz); i != pool.end())
  {
    void* const result = i->second;
    pool.erase(i);
    return result;
  }
  if (pool.size() > reserved::maxPoolEntries)
  {
    // Lots of unused slots, so wipe pooled memory and start anew.
    // Transfer ownership of each pointer out of the pool before calling
    // cudaFreeHost so that a thrown cuda_try leaks at most the in-flight
    // pointer (already removed from the pool, so no double-free risk on
    // the next call).
    while (!pool.empty())
    {
      const auto it = pool.begin();
      // NOLINTNEXTLINE(misc-const-correctness) -- the free call takes void*
      void* const entry = it->second;
      pool.erase(it);
      ::cuda::experimental::stf::cuda_try<cudaFreeHost>(entry);
    }
  }
  // Note: cannot use the templated ``cuda_try<cudaMallocHost>(sz)`` form
  // here -- ``cudaMallocHost`` is a C++ overload set in cuda_runtime.h
  // (templated wrapper around the C API), so ``decltype(fun)`` cannot
  // resolve it. Use the runtime-status form instead.
  void* p = nullptr;
  ::cuda::experimental::stf::cuda_try(::cudaMallocHost(&p, sz));
  return p;
}

/**
 * @brief Allocates managed memory and returns a pointer to it. Uses a pool of previous allocations.
 *
 * @param sz Number of bytes to allocate
 * @return void* pointer to allocated data
 */
_CCCL_HOST_API inline void* allocateManagedMemory(size_t sz)
{
  auto& pool = ::cuda::experimental::stf::reserved::managed_pool();

  if (const auto i = pool.find(sz); i != pool.end())
  {
    void* const result = i->second;
    pool.erase(i);
    return result;
  }
  if (pool.size() > reserved::maxPoolEntries)
  {
    // Lots of unused slots, so wipe pooled memory and start anew.
    // Same pop-then-free pattern as allocateHostMemory: a thrown cuda_try
    // leaks at most the in-flight pointer, never causes a double-free.
    while (!pool.empty())
    {
      const auto it = pool.begin();
      // NOLINTNEXTLINE(misc-const-correctness) -- the free call takes void*
      void* const entry = it->second;
      pool.erase(it);
      ::cuda::experimental::stf::cuda_try(::cudaFree(entry));
    }
  }
  // Same overload-set limitation as in allocateHostMemory above:
  // ``cudaMallocManaged`` is a C++ overload set, so ``cuda_try<F>(...)``
  // cannot deduce it. Use the runtime-status form.
  void* p = nullptr;
  ::cuda::experimental::stf::cuda_try(::cudaMallocManaged(&p, sz, cudaMemAttachGlobal));
  return p;
}

/**
 * @brief Deallocates memory allocated with `allocateHostMemory` immediately.
 *
 * @param p pointer to memory chunk
 * @param sz size in bytes
 * @param loc location of the call, defaulted
 */
_CCCL_HOST_API inline void deallocateHostMemory(
  void* p, size_t sz, const ::cuda::std::source_location loc = ::cuda::std::source_location::current()) noexcept
{
  ::std::ignore = loc;
  // NOLINTNEXTLINE(bugprone-assert-side-effect) -- the lambda only reports; it changes no state
  assert([&] {
    const auto r = ::cuda::experimental::stf::reserved::host_pool().equal_range(sz);
    for (auto i = r.first; i != r.second; ++i)
    {
      if (i->second == p)
      {
        fprintf(stderr, "%s(%u) WARNING: double deallocation\n", loc.file_name(), loc.line());
        return false;
      }
    }
    return true;
  }());
#if _CCCL_HAS_EXCEPTIONS()
  // Never throw: pool the pointer if we can, otherwise free it outright.
  // Either way the buffer is reclaimed and the pool stays consistent.
  try
  {
    ::cuda::experimental::stf::reserved::host_pool().insert(::std::make_pair(sz, p));
  }
  catch (...)
  {
    sump::notify->*[&] {
      ::cuda::experimental::stf::cuda_try<cudaFreeHost>(p);
    };
  }
#else // ^^^ _CCCL_HAS_EXCEPTIONS() ^^^ / vvv !_CCCL_HAS_EXCEPTIONS() vvv
  reserved::host_pool().insert(::std::make_pair(sz, p));
#endif // !_CCCL_HAS_EXCEPTIONS()
}

/**
 * @brief Deallocates managed memory allocated with `allocateManagedMemory` immediately.
 *
 * @param p pointer to memory chunk
 * @param sz size in bytes
 * @param loc location of the call, defaulted
 */
_CCCL_HOST_API inline void deallocateManagedMemory(
  void* p, size_t sz, const ::cuda::std::source_location loc = ::cuda::std::source_location::current()) noexcept
{
  ::std::ignore = loc;
  // NOLINTNEXTLINE(bugprone-assert-side-effect) -- the lambda only reports; it changes no state
  assert([&] {
    const auto r = ::cuda::experimental::stf::reserved::managed_pool().equal_range(sz);
    for (auto i = r.first; i != r.second; ++i)
    {
      if (i->second == p)
      {
        fprintf(stderr, "%s(%u) WARNING: double deallocation\n", loc.file_name(), loc.line());
        return false;
      }
    }
    return true;
  }());
#if _CCCL_HAS_EXCEPTIONS()
  // Never throw: pool the pointer if we can, otherwise free it outright.
  // Either way the buffer is reclaimed and the pool stays consistent.
  try
  {
    ::cuda::experimental::stf::reserved::managed_pool().insert(::std::make_pair(sz, p));
  }
  catch (...)
  {
    sump::notify->*[&] {
      ::cuda::experimental::stf::cuda_try<cudaFree>(p);
    };
  }
#else // ^^^ _CCCL_HAS_EXCEPTIONS() ^^^ / vvv !_CCCL_HAS_EXCEPTIONS() vvv
  reserved::managed_pool().insert(::std::make_pair(sz, p));
#endif // !_CCCL_HAS_EXCEPTIONS()
}

/**
 * @brief Deallocates memory allocated with `allocateHostMemory` in a stream-ordered fashion. Will perform
 * deallocation when all preceding operations on `stream` have completed.
 *
 * @param p pointer
 * @param sz size in bytes
 * @param stream the stream used for ordering
 */
_CCCL_HOST_API inline void deallocateHostMemory(void* p, size_t sz, cudaStream_t stream)
{
  SCOPE(fail)
  {
    // In case of failure make sure we don't leak; a failing free is reported.
    sump::notify->*[&] {
      ::cuda::experimental::stf::cuda_try<cudaFreeHost>(p);
    };
  };
  // Own the heap pair until the launch succeeds; release ownership to the
  // callback only after cuda_try returns without throwing, so a failed
  // launch does not leak.
  auto args = ::std::make_unique<::std::pair<size_t, void*>>(sz, p);
  ::cuda::experimental::stf::cuda_try(::cudaLaunchHostFunc(
    stream,
    [](void* vp) {
      // The CUDA runtime calls this back, so an exception must not leave it.
      sump::abort->*[&] {
        auto pair_args = static_cast<::std::pair<size_t, void*>*>(vp);
        ::cuda::experimental::stf::deallocateHostMemory(pair_args->second, pair_args->first);
        delete pair_args;
      };
    },
    args.get()));
  // NOLINTNEXTLINE(bugprone-unused-return-value) -- ownership went to the host callback registered above
  args.release();
}

/**
 * @brief Deallocates managed memory allocated with `allocateManagedMemory` in a stream-ordered fashion. Will perform
 * deallocation when all preceding operations on `stream` have completed.
 *
 * @param p pointer
 * @param sz size in bytes
 * @param stream the stream used for ordering
 */
_CCCL_HOST_API inline void deallocateManagedMemory(void* p, size_t sz, cudaStream_t stream)
{
  SCOPE(fail)
  {
    // In case of failure make sure we don't leak; a failing free is reported.
    sump::notify->*[&] {
      ::cuda::experimental::stf::cuda_try<cudaFree>(p);
    };
  };
  auto args = ::std::make_unique<::std::pair<size_t, void*>>(sz, p);
  ::cuda::experimental::stf::cuda_try(::cudaLaunchHostFunc(
    stream,
    [](void* vp) {
      sump::abort->*[&] {
        auto pair_args = static_cast<::std::pair<size_t, void*>*>(vp);
        ::cuda::experimental::stf::deallocateManagedMemory(pair_args->second, pair_args->first);
        delete pair_args;
      };
    },
    args.get()));
  // NOLINTNEXTLINE(bugprone-unused-return-value) -- ownership went to the host callback registered above
  args.release();
}

/**
 * @brief Deallocates memory allocated with `allocateHostMemory` in a graph-ordered fashion. Will perform
 * deallocation when all dependent graph operations have completed.
 *
 * @param p pointer
 * @param sz size in byutes
 * @param graph graph used for ordering
 * @param pDependencies array of dependencies
 * @param numDependencies number of elements in `pDependencies`
 * @return cudaGraphNode_t the newly inserted node
 */
_CCCL_HOST_API inline cudaGraphNode_t deallocateHostMemory(
  void* p, size_t sz, cudaGraph_t graph, const cudaGraphNode_t* pDependencies, size_t numDependencies)
{
  // Own the heap pair until the graph-node add succeeds; release to the
  // graph callback only on success.
  auto args                       = ::std::make_unique<::std::pair<size_t, void*>>(sz, p);
  const cudaHostNodeParams params = {
    .fn =
      [](void* vp) {
        sump::abort->*[&] {
          auto pair_args = static_cast<::std::pair<size_t, void*>*>(vp);
          ::cuda::experimental::stf::deallocateHostMemory(pair_args->second, pair_args->first);
          delete pair_args;
        };
      },
    .userData = args.get(),
  };
  const auto result =
    ::cuda::experimental::stf::cuda_try<cudaGraphAddHostNode>(graph, pDependencies, numDependencies, &params);
  // NOLINTNEXTLINE(bugprone-unused-return-value) -- ownership went to the host callback registered above
  args.release();
  return result;
}

// TODO deallocateManagedMemory graph...

/**
 * @brief Checks whether an address is pinned or not.
 *
 * Note that this call will erase the last CUDA error (see cudaGetLastError).
 *
 * @param p address to check
 * @return bool value indicating if p corresponds to a piece of memory that is already pinned or not.
 */
template <typename T>
_CCCL_HOST_API bool address_is_pinned(T* p)
{
  const auto attr = ::cuda::experimental::stf::cuda_try<cudaPointerGetAttributes>(p);
  EXPECT(attr.type != cudaMemoryTypeDevice);
  return attr.type != cudaMemoryTypeUnregistered;
}

/**
 * @brief Pins host memory for efficient use with CUDA primitives
 *
 * @tparam T memory type
 * @param p pointer to beginning of memory block
 * @param n number of elements in the block
 */
template <typename T>
_CCCL_HOST_API cudaError_t pin_memory(T* p, size_t n)
{
  assert(p);
  if (::cuda::experimental::stf::address_is_pinned(p))
  {
    return cudaSuccess;
  }
  // We cast to (void *) because T may be a const type : we are not going
  // to modify the content, so this is legit ...
  using NonConstT = std::remove_const_t<T>;
  // Report the result of THIS call only. cudaGetLastError() would return the
  // sticky error of any earlier failed CUDA call on this thread (e.g. an
  // expected probe failure or a caught allocation error), misattributing it
  // to this registration.
  const cudaError_t res = ::cudaHostRegister(const_cast<NonConstT*>(p), n * sizeof(T), cudaHostRegisterPortable);
  if (res != cudaSuccess)
  {
    // Consume the sticky error state so it is not re-reported elsewhere.
    static_cast<void>(::cudaGetLastError());
  }
  return res;
}

/**
 * @brief Unpins host memory previously pinned with `pin_memory`
 *
 * @tparam T memory type
 * @param p pointer to beginning of memory block
 */
template <typename T>
_CCCL_HOST_API void unpin_memory(T* p)
{
  assert(p);

  // We cast to non const T * because T may be a const type : we are not going
  // to modify the content, so this is legit ...
  using NonConstT = std::remove_const_t<T>;
  if (::cudaHostUnregister(const_cast<NonConstT*>(p)) != cudaSuccess)
  {
    // Tolerate unregister failures (e.g. the matching registration was
    // skipped or failed) and consume the sticky error state so it is not
    // misattributed to a later, unrelated call. This runs on cleanup paths
    // (including destructors), so it must not throw.
    static_cast<void>(::cudaGetLastError());
  }
}

/**
 * @brief Pins arrays in host memory
 */
template <typename T, size_t N>
_CCCL_HOST_API cudaError_t pin_memory(T (&array)[N])
{
  return ::cuda::experimental::stf::pin_memory(array, N);
}

/**
 * @brief Pins vectors in host memory
 */
template <typename T>
_CCCL_HOST_API cudaError_t pin_memory(::std::vector<T>& v)
{
  return ::cuda::experimental::stf::pin_memory(v.data(), v.size());
}

/**
 * @brief Unpin vectors in host memory
 */
template <typename T>
_CCCL_HOST_API void unpin_memory(::std::vector<T>& v)
{
  ::cuda::experimental::stf::unpin_memory(v.data());
}

#ifdef UNITTESTED_FILE
UNITTEST("pin_memory")
{
  ::std::vector<double> a(1024);

  EXPECT(!::cuda::experimental::stf::address_is_pinned(a.data()));
  EXPECT(!::cuda::experimental::stf::address_is_pinned(&a[1023]));

  ::cuda::experimental::stf::cuda_safe_call(::cuda::experimental::stf::pin_memory(a.data(), 1024));
  EXPECT(::cuda::experimental::stf::address_is_pinned(a.data()));
  EXPECT(::cuda::experimental::stf::address_is_pinned(&a[1023]));
  ::cuda::experimental::stf::unpin_memory(a.data());

  EXPECT(!::cuda::experimental::stf::address_is_pinned(a.data()));
  EXPECT(!::cuda::experimental::stf::address_is_pinned(&a[1023]));
};

UNITTEST("pin_memory const")
{
  ::std::vector<double> a(1024);

  const double* ca = a.data();

  EXPECT(!::cuda::experimental::stf::address_is_pinned(ca));

  ::cuda::experimental::stf::cuda_safe_call(::cuda::experimental::stf::pin_memory(ca, 1024));
  EXPECT(::cuda::experimental::stf::address_is_pinned(ca));
  ::cuda::experimental::stf::unpin_memory(ca);

  EXPECT(!::cuda::experimental::stf::address_is_pinned(ca));
};

UNITTEST("pin_memory ignores stale sticky errors")
{
  // A failed CUDA call earlier on the thread (here an impossible allocation,
  // as an STF allocator would attempt before reporting an OOM) leaves a
  // sticky last-error. pin/unpin of an unrelated buffer must not report it
  // as their own failure.
  void* p = nullptr;
  EXPECT(::cudaMalloc(&p, size_t(1) << 46) != cudaSuccess);

  ::std::vector<double> a(1024);
  EXPECT(::cuda::experimental::stf::pin_memory(a.data(), 1024) == cudaSuccess);
  EXPECT(::cuda::experimental::stf::address_is_pinned(a.data()));
  ::cuda::experimental::stf::unpin_memory(a.data());
  EXPECT(!::cuda::experimental::stf::address_is_pinned(a.data()));

  // Consume whatever is left so this test does not poison the next one.
  static_cast<void>(::cudaGetLastError());
};

#endif // UNITTESTED_FILE

template <typename T, size_t small_cap>
class small_vector
{
  // TODO: in some cases, uint16_t or uint8_t may be better.
  using small_size_t = uint32_t;

public:
  // Type definitions
  using value_type             = T;
  using size_type              = ::std::size_t;
  using difference_type        = ::std::ptrdiff_t;
  using reference              = value_type&;
  using const_reference        = const value_type&;
  using pointer                = value_type*;
  using const_pointer          = const value_type*;
  using iterator               = pointer;
  using const_iterator         = const_pointer;
  using reverse_iterator       = ::std::reverse_iterator<iterator>;
  using const_reverse_iterator = ::std::reverse_iterator<const_iterator>;

  // Constructors
  _CCCL_HIDE_FROM_ABI small_vector() = default;

  _CCCL_HOST_API small_vector(const small_vector& rhs)
  {
    if (rhs.size() <= small_cap)
    {
      auto b = rhs.begin();
      auto e = b + rhs.size();
      construct_small_elements([&](T* dest, small_size_t) {
        if (b >= e)
        {
          return false;
        }
        new (dest) T(*b++);
        return true;
      });
    }
    else
    {
      adopt_big_vector(::std::vector<T>(rhs.big()));
    }
  }

  _CCCL_HOST_API small_vector(small_vector&& rhs) noexcept
  {
    if (rhs.size() <= small_cap)
    {
      auto b = rhs.begin();
      auto e = b + rhs.size();
      loop([&](auto i) {
        if (b >= e)
        {
          return false;
        }
        new (small_begin() + i) T(::cuda::experimental::stf::mv(*b++));
        ++small_length;
        return true;
      });
    }
    else
    {
      new (&big())::std::vector<T>(::cuda::experimental::stf::mv(rhs.big()));
      small_length = small_size_t(-1);
    }
  }

  _CCCL_HOST_API small_vector(::std::initializer_list<T> init)
  {
    if (init.size() <= small_cap)
    {
      auto b = init.begin();
      auto e = init.end();
      construct_small_elements([&](T* dest, small_size_t) {
        if (b >= e)
        {
          return false;
        }
        new (dest) T(*b++);
        return true;
      });
    }
    else
    {
      adopt_big_vector(::std::vector<T>(init));
    }
  }

  // Assignment operators
  _CCCL_HOST_API small_vector& operator=(const small_vector& rhs)
  {
    if (this == &rhs)
    {
      return *this;
    }

    clear();
    reserve(rhs.size());

    if (is_small())
    {
      construct_small_elements([&](T* dest, small_size_t i) {
        if (i >= rhs.size())
        {
          return false;
        }
        new (dest) T(rhs[i]);
        return true;
      });
    }
    else
    {
      big().assign(rhs.begin(), rhs.end());
    }

    return *this;
  }

  _CCCL_HOST_API small_vector& operator=(small_vector&& rhs) noexcept
  {
    if (this == &rhs)
    {
      return *this;
    }

    if (is_small())
    {
      clear();
      if (rhs.is_small())
      {
        loop([&](auto i) {
          if (i >= rhs.small_length)
          {
            return false;
          }
          new (small_begin() + i) T(::cuda::experimental::stf::mv(rhs.small_begin()[i]));
          ++small_length;
          return true;
        });
      }
      else
      {
        new (&big())::std::vector<T>(::cuda::experimental::stf::mv(rhs.big()));
        small_length = small_size_t(-1);
      }
    }
    else
    {
      if (rhs.is_small())
      {
        big().assign(rhs.small_begin(), rhs.small_begin() + rhs.small_length);
      }
      else
      {
        big() = ::cuda::experimental::stf::mv(rhs.big());
      }
    }

    return *this;
  }

  small_vector& operator=(::std::initializer_list<T> ilist);

  _CCCL_HOST_API ~small_vector()
  {
    if (is_small())
    {
      loop([&](auto i) {
        if (i >= small_length)
        {
          return false;
        }
        small_begin()[i].~T();
        return true;
      });
    }
    else
    {
      using goner = ::std::vector<T>;
      big().~goner();
    }
  }

  // Element access
  _CCCL_HOST_API T& operator[](size_t pos)
  {
    if (is_small())
    {
      assert(pos < small_length);
      return small_begin()[pos];
    }
    assert(pos < big().size());
    return big()[pos];
  }

  _CCCL_HOST_API const T& operator[](size_t pos) const
  {
    if (is_small())
    {
      assert(pos < small_length);
      return small_begin()[pos];
    }
    assert(pos < big().size());
    return big()[pos];
  }

  T& at(size_t pos);
  const T& at(size_t pos) const;
  _CCCL_HOST_API T& front()
  {
    return *begin();
  }
  _CCCL_HOST_API const T& front() const
  {
    return *begin();
  }

  T& back();
  const T& back() const;
  T* data() noexcept;
  const T* data() const noexcept;

  // Iterators
  _CCCL_HOST_API iterator begin() noexcept
  {
    return is_small() ? small_begin() : big().data();
  }
  _CCCL_HOST_API const_iterator begin() const noexcept
  {
    return is_small() ? small_begin() : big().data();
  }

  _CCCL_HOST_API const_iterator cbegin() const noexcept
  {
    return is_small() ? small_begin() : big().data();
  }

  _CCCL_HOST_API iterator end() noexcept
  {
    return begin() + size();
  }

  _CCCL_HOST_API const_iterator end() const noexcept
  {
    return begin() + size();
  }
  _CCCL_HOST_API const_iterator cend() const noexcept
  {
    return begin() + size();
  }

  reverse_iterator rbegin() noexcept;
  const_reverse_iterator rbegin() const noexcept;
  const_reverse_iterator crbegin() const noexcept;
  reverse_iterator rend() noexcept;
  const_reverse_iterator rend() const noexcept;
  const_reverse_iterator crend() const noexcept;

  // Capacity
  _CCCL_HOST_API bool empty() const noexcept
  {
    return is_small() ? small_length == 0 : big().empty();
  }

  _CCCL_HOST_API size_t size() const noexcept
  {
    return is_small() ? small_length : big().size();
  }

  _CCCL_HOST_API size_t max_size() const noexcept
  {
    return big().max_size();
  }

  _CCCL_HOST_API void reserve(size_t new_cap)
  {
    if (is_small())
    {
      if (new_cap <= small_cap)
      {
        return;
      }
      if (small_length > 0)
      {
        // Move elements into the heap buffer (allocation happens up front via
        // reserve, so the loop itself won't reallocate). move_if_noexcept keeps
        // the strong guarantee for throwing-move copyable types while still
        // supporting move-only types.
        ::std::vector<T> copy;
        copy.reserve(new_cap);
        for (small_size_t i = 0; i < small_length; ++i)
        {
          copy.push_back(::std::move_if_noexcept(small_begin()[i]));
        }
        clear();
        adopt_big_vector(::cuda::experimental::stf::mv(copy));
        return;
      }
      new (&big())::std::vector<T>();
      small_length = small_size_t(-1);
      // fall through to call reserve()
    }
    big().reserve(new_cap);
  }

  _CCCL_HOST_API size_t capacity() const noexcept
  {
    return is_small() ? small_cap : big().capacity();
  }
  void shrink_to_fit();

  // Modifiers
  _CCCL_HOST_API void clear() noexcept
  {
    if (is_small())
    {
      loop([&](auto i) {
        if (i >= small_length)
        {
          return false;
        }
        small_begin()[i].~T();
        return true;
      });
      small_length = 0;
    }
    else
    {
      big().clear();
    }
  }

  iterator insert(const_iterator pos, const T& value);
  iterator insert(const_iterator pos, T&& value);
  iterator insert(const_iterator pos, size_t count, const T& value);

  template <class InputIt>
  _CCCL_HOST_API iterator insert(iterator pos, InputIt first, InputIt last)
  {
    if (is_small())
    {
      // Todo: support non-random iterators
      const std::size_t n        = last - first;
      const std::size_t new_size = small_length + n;
      if (new_size <= small_cap)
      {
        // In-place insert with spare capacity, no heap allocation. Split the
        // work between the uninitialized tail (placement-construct) and the
        // already-initialized head (assignment), mirroring std::vector.
        T* const e          = small_begin() + small_length;
        const std::size_t k = e - pos; // number of existing elements at/after pos
        if (k > n)
        {
          // The last n existing elements move into raw storage past the end.
          ::std::uninitialized_move(e - n, e, e);
          // The remaining existing elements shift up within initialized storage.
          ::std::move_backward(pos, e - n, e);
          // New elements assign into the now-vacated initialized slots.
          ::std::copy(first, last, pos);
        }
        else
        {
          // The new elements split: the first k assign into initialized slots,
          // the rest construct into raw storage past the end.
          InputIt mid = first + k;
          ::std::uninitialized_copy(mid, last, e); // tail new elements -> raw
          ::std::uninitialized_move(pos, e, pos + n); // existing elements -> raw
          ::std::copy(first, mid, pos); // head new elements -> initialized
        }
        small_length = small_size_t(small_length + n);
        assert(size() == new_size);
        return pos;
      }
      ::std::vector<T> copy;
      copy.reserve(new_size);
      copy.insert(copy.end(), ::std::move_iterator(small_begin()), ::std::move_iterator(pos));
      auto result = copy.insert(copy.end(), first, last);
      copy.insert(copy.end(), ::std::move_iterator(pos), ::std::move_iterator(small_begin() + small_length));
      clear();
      adopt_big_vector(::cuda::experimental::stf::mv(copy));
      assert(size() == new_size);
      return big().data() + (result - big().begin());
    }
    auto result = big().insert(big().begin() + (pos - big().data()), first, last);
    return big().data() + (result - big().begin());
  }

  iterator insert(const_iterator pos, ::std::initializer_list<T> ilist);
  template <class... Args>
  iterator emplace(const_iterator pos, Args&&... args);
  iterator erase(const_iterator pos);

  _CCCL_HOST_API iterator erase(iterator first, iterator last)
  {
    if (is_small())
    {
      auto b = small_begin();
      auto e = b + small_length;
      assert(b <= first && first <= last && last <= e);
      auto result = ::std::move(last, e, first);
      ::std::destroy(result, e);
      small_length -= static_cast<decltype(small_length)>(last - first);
      return result;
    }
    auto f_     = big().begin() + (first - big().data());
    auto l_     = big().begin() + (last - big().data());
    auto result = big().erase(f_, l_);
    return big().data() + (result - big().begin());
  }

  _CCCL_HOST_API void push_back(const T& value)
  {
    push_back(T(value)); // force an rvalue
  }

  _CCCL_HOST_API void push_back(T&& value)
  {
    if (is_small())
    {
      if (small_length < small_cap)
      {
        new (small_begin() + small_length) T(::cuda::std::move(value));
        ++small_length;
        return;
      }
      reserve((small_cap * 2) + 1);
      assert(!is_small());
      // fall through to big case
    }
    big().push_back(::cuda::std::move(value));
  }

  template <class... Args>
  void emplace_back(Args&&... args);

  _CCCL_HOST_API void pop_back()
  {
    if (is_small())
    {
      assert(small_length > 0);
      small_begin()[--small_length].~T();
    }
    else
    {
      assert(big().size() > 0);
      big().pop_back();
    }
  }

  _CCCL_HOST_API void resize(size_t new_size)
  {
    if (is_small())
    {
      if (new_size <= small_length)
      {
        shrink_small(small_length - new_size);
      }
      else
      {
        resize(new_size, T());
      }
    }
    else
    {
      big().resize(new_size);
    }
  }

  _CCCL_HOST_API void resize(size_t new_size, const value_type& value)
  {
    if (is_small())
    {
      if (new_size <= small_length)
      {
        shrink_small(small_length - new_size);
      }
      else
      {
        if (new_size <= small_cap)
        {
          const small_size_t old_length = small_length;
          small_size_t i                = old_length;
          SCOPE(fail)
          {
            while (i > old_length)
            {
              small_begin()[--i].~T();
            }
          };
          for (; i < new_size; ++i)
          {
            new (small_begin() + i) T(value);
          }
          small_length = small_size_t(new_size);
        }
        else
        {
          // Small to big conversion, just create a new vector
          ::std::vector<T> copy;
          copy.reserve(new_size);
          copy.insert(
            copy.end(), ::std::move_iterator(small_begin()), ::std::move_iterator(small_begin() + small_length));
          copy.resize(new_size, value);
          clear(); // call destructors for the moved-from elements
          adopt_big_vector(::cuda::experimental::stf::mv(copy));
        }
      }
    }
    else
    {
      big().resize(new_size, value);
    }
  }

  _CCCL_HOST_API void swap(small_vector& other) noexcept
  {
    if (is_small())
    {
      if (other.is_small())
      {
        if (small_length < other.small_length)
        {
          return other.swap(*this);
        }
        // We are longer, the other is shorter
        auto b  = small_begin();
        auto e  = small_begin() + small_length;
        auto ob = other.small_begin();
        auto oe = other.small_begin() + other.small_length;
        ::std::swap_ranges(ob, oe, b);
        ::std::uninitialized_move(b + other.small_length, e, oe);
        ::std::destroy(b + other.small_length, e);
        ::std::swap(small_length, other.small_length);
      }
      else
      {
        auto tmp    = ::cuda::experimental::stf::mv(other.big());
        using goner = ::std::vector<T>;
        other.big().~goner();
        other.small_length = 0; // for exception safety
        new (&other) small_vector(::cuda::experimental::stf::mv(*this)); // this could theoretically throw
        // nothrow code from here down
        this->~small_vector();
        new (&big())::std::vector<T>(::cuda::experimental::stf::mv(tmp));
        small_length = small_size_t(-1);
      }
    }
    else
    {
      if (other.is_small())
      {
        other.swap(*this);
      }
      else
      {
        big().swap(other.big());
      }
    }
  }

  // Non-member functions
  _CCCL_HOST_API friend bool operator==(const small_vector& lhs, const small_vector& rhs)
  {
    return lhs.size() == rhs.size() && ::std::equal(lhs.begin(), lhs.end(), rhs.begin());
  }
  // friend bool operator!=(const small_vector& lhs, const small_vector& rhs);
  // friend bool operator<(const small_vector& lhs, const small_vector& rhs);
  // friend bool operator<=(const small_vector& lhs, const small_vector& rhs);
  // friend bool operator>(const small_vector& lhs, const small_vector& rhs);
  // friend bool operator>=(const small_vector& lhs, const small_vector& rhs);
  // friend void swap(small_vector& lhs, small_vector& rhs) noexcept;

private:
  _CCCL_HOST_API auto small_begin()
  {
    return reinterpret_cast<T*>(&small_);
  }

  _CCCL_HOST_API auto small_begin() const
  {
    return reinterpret_cast<const T*>(&small_);
  }

  _CCCL_HOST_API auto& big()
  {
    return *reinterpret_cast<::std::vector<T>*>(&big_);
  }

  _CCCL_HOST_API auto& big() const
  {
    return *reinterpret_cast<const ::std::vector<T>*>(&big_);
  }

  _CCCL_HOST_API bool is_small() const
  {
    return small_length <= small_cap;
  }

  _CCCL_HOST_API void shrink_small(size_t delta)
  {
    assert(delta <= small_length);
    assert(is_small());
    loop([&](auto i) {
      if (i >= delta)
      {
        return false;
      }
      small_begin()[small_length - 1 - i].~T();
      return true;
    });
    small_length -= delta;
  }

  // Construct elements at small_begin()[0..) via @p construct_one(dest, index).
  // Return false from @p construct_one to stop. On success sets small_length; on
  // throw destroys any elements constructed so far and rethrows.
  template <typename F>
  _CCCL_HOST_API void construct_small_elements(F&& construct_one)
  {
    small_size_t n = 0;
    SCOPE(fail)
    {
      while (n > 0)
      {
        small_begin()[--n].~T();
      }
    };
    while (construct_one(small_begin() + n, n))
    {
      ++n;
    }
    small_length = n;
  }

  _CCCL_HOST_API void adopt_big_vector(::std::vector<T>&& vec)
  {
    new (&big())::std::vector<T>(::cuda::std::move(vec));
    small_length = small_size_t(-1);
  }

  template <typename F>
  _CCCL_HOST_API void loop(F&& f)
  {
    if constexpr (small_cap < 16)
    {
      ::cuda::experimental::stf::unroll<small_cap>(::cuda::std::forward<F>(f));
    }
    else
    {
      for (auto i : ::cuda::experimental::stf::each(0, small_cap))
      {
        using result_t = decltype(f(::std::integral_constant<size_t, 0>()));
        if constexpr (::cuda::std::is_void_v<result_t>)
        {
          f(i);
        }
        else
        {
          if (!f(i))
          {
            return;
          }
        }
      }
    }
  }

  union
  {
    alignas(T) unsigned char small_[sizeof(T) * small_cap]{};
    alignas(::std::vector<T>) unsigned char big_[sizeof(::std::vector<T>)];
  };
  small_size_t small_length = 0;
};

#ifdef UNITTESTED_FILE
UNITTEST("small_vector basics")
{
  // Construction and initialization
  EXPECT(small_vector<int, 5>{}.empty());
  EXPECT(small_vector<char, 5>().capacity() == 5);
  EXPECT(small_vector<double, 1>({1.0, 2.5, 3.14})[2] == 3.14);

  // Element access and modification
  small_vector<::std::string, 1> v;
  v.push_back("Hello");
  v.push_back("World");
  EXPECT(v[0] + v[1] == "HelloWorld");
  v.pop_back();
  EXPECT(v.size() == 1);

  // Capacity and memory management
  small_vector<char, 1> v2;
  v2.reserve(10);
  EXPECT(v2.capacity() == 10);
  v2.push_back(true);
  EXPECT(v2.capacity() >= 10); // capacity may not change immediately

  // Basic algorithms
  small_vector<int, 3> v3 = {3, 1, 4, 2};
  ::std::sort(v3.begin(), v3.end());
  EXPECT(v3[0] == 1);
  EXPECT(v3[3] == 4);

  // Iteration
  for (const auto element : small_vector<char, 3>{'a', 'b', 'c'})
  {
    EXPECT(element < 'd');
  }

  // Vector of non-copyable objects
  small_vector<::std::unique_ptr<int>, 8> v4;
  v4.reserve(10);
  v4.push_back(::std::make_unique<int>(42));
  v4.push_back(::std::make_unique<int>(5));
};
#endif // UNITTESTED_FILE
} // namespace cuda::experimental::stf
