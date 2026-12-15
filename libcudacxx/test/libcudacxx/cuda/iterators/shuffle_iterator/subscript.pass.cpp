//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// UNSUPPORTED: force-tile
// error: calling a __host__ __device__ function in tile is not allowed

// constexpr W operator[](difference_type n) const
//   requires advanceable<W>;

#include <cuda/iterator>
#include <cuda/std/cassert>
#include <cuda/std/cstdint>
#include <cuda/std/limits>
#include <cuda/std/random>

#include "test_macros.h"
#include "types.h"

struct wide_bijection
{
  using index_type _CCCL_NODEBUG = cuda::std::uint64_t;

  template <class RNG>
  TEST_HOST_DEVICE_FUNC constexpr wide_bijection(index_type, RNG&&)
  {}

  TEST_HOST_DEVICE_FUNC constexpr index_type operator()(index_type n) const
  {
    return (n + 257) & 511;
  }

  TEST_HOST_DEVICE_FUNC constexpr index_type size() const
  {
    return 512;
  }
};

template <class Index>
TEST_HOST_DEVICE_FUNC constexpr bool test_wide_bijection()
{
  cuda::random_bijection<Index, wide_bijection> bijection{Index{5}, fake_rng{}};
  cuda::shuffle_iterator iter{bijection};
  constexpr int expected[] = {2, 3, 4, 0, 1};
  for (int i = 0; i < 5; ++i)
  {
    assert(bijection(static_cast<Index>(i)) == expected[i]);
    assert(iter[static_cast<typename decltype(iter)::difference_type>(i)] == expected[i]);
  }
  return true;
}

template <class Index>
struct byte_bijection
{
  using index_type                 = Index;
  static constexpr int half_domain = (cuda::std::numeric_limits<Index>::max() + 1) / 2;

  template <class RNG>
  TEST_HOST_DEVICE_FUNC constexpr byte_bijection(cuda::std::uint16_t, RNG&&)
  {}

  TEST_HOST_DEVICE_FUNC constexpr index_type operator()(index_type n) const
  {
    return static_cast<index_type>(n ^ half_domain);
  }
};

template <class Index>
TEST_HOST_DEVICE_FUNC constexpr bool test_full_byte_bijection()
{
  // All indices fit in Index, but the size of the full domain does not.
  constexpr auto count = cuda::std::uint16_t{2 * byte_bijection<Index>::half_domain};
  cuda::random_bijection<cuda::std::uint16_t, byte_bijection<Index>> bijection{count, fake_rng{}};
  cuda::shuffle_iterator iter{bijection};
  for (int i = 0; i < count; ++i)
  {
    assert(iter[static_cast<typename decltype(iter)::difference_type>(i)] == (i ^ byte_bijection<Index>::half_domain));
  }
  return true;
}

TEST_HOST_DEVICE_FUNC void test_feistel()
{
  for (unsigned seed = 0; seed < 4; ++seed)
  {
    for (int n = 1; n <= 127; ++n)
    {
      cuda::std::minstd_rand rng{seed};
      cuda::random_bijection<signed char> bijection{static_cast<signed char>(n), rng};
      cuda::shuffle_iterator iter{bijection};
      bool seen[127] = {};
      for (int i = 0; i < n; ++i)
      {
        int value = iter[static_cast<decltype(iter)::difference_type>(i)];
        assert(value >= 0 && value < n);
        assert(!seen[value]);
        seen[value] = true;
      }
    }
  }
}

TEST_HOST_DEVICE_FUNC constexpr bool test()
{
  // taken from fake_bijection
  constexpr int random_indices[] = {4, 1, 2, 0, 3};
  {
    cuda::shuffle_iterator iter{fake_bijection{}};
    using value_type = cuda::std::iter_value_t<decltype(iter)>;
    for (int i = 0; i < 5; ++i)
    {
      assert(iter[i] == static_cast<value_type>(random_indices[i]));
    }

    static_assert(noexcept(iter[0]));
    static_assert(cuda::std::is_same_v<decltype(iter[0]), value_type>);
  }

  {
    cuda::shuffle_iterator iter{fake_bijection<true, false>{}};
    using value_type = cuda::std::iter_value_t<decltype(iter)>;
    for (int i = 0; i < 5; ++i)
    {
      assert(iter[i] == static_cast<value_type>(random_indices[i]));
    }

    static_assert(!noexcept(iter[0]));
    static_assert(cuda::std::is_same_v<decltype(iter[0]), value_type>);
  }

  {
    const cuda::shuffle_iterator iter{fake_bijection{}, 1};
    using value_type = cuda::std::iter_value_t<decltype(iter)>;
    assert(iter[2] == static_cast<value_type>(random_indices[3]));

    static_assert(noexcept(iter[0]));
    static_assert(cuda::std::is_same_v<decltype(iter[0]), value_type>);
  }

  {
    const cuda::shuffle_iterator iter{fake_bijection<true, false>{}, 1};
    using value_type = cuda::std::iter_value_t<decltype(iter)>;
    assert(iter[2] == static_cast<value_type>(random_indices[3]));

    static_assert(!noexcept(iter[0]));
    static_assert(cuda::std::is_same_v<decltype(iter[0]), value_type>);
  }

  return true;
}

int main(int, char**)
{
  test();
  static_assert(test());
  test_wide_bijection<signed char>();
  test_wide_bijection<unsigned char>();
  test_wide_bijection<int>();
  static_assert(test_wide_bijection<signed char>());
  static_assert(test_wide_bijection<unsigned char>());
  static_assert(test_wide_bijection<int>());
  test_full_byte_bijection<signed char>();
  test_full_byte_bijection<unsigned char>();
  static_assert(test_full_byte_bijection<signed char>());
  static_assert(test_full_byte_bijection<unsigned char>());
  test_feistel();

  return 0;
}
