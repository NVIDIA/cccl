//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

struct large_type
{
  constexpr static int size = 32;

  TEST_HOST_DEVICE_FUNC large_type(int val = 0)
  {
    for (cuda::std::size_t i = 0; i < size; ++i)
    {
      storage[i] = val;
    }
  }

  large_type(const large_type&)            = default;
  large_type& operator=(const large_type&) = default;

  TEST_HOST_DEVICE_FUNC friend bool operator==(const large_type& lhs, const large_type& rhs)
  {
    for (cuda::std::size_t i = 0; i < size; ++i)
    {
      if (lhs.storage[i] != rhs.storage[i])
      {
        return false;
      }
    }

    return true;
  }

  int storage[size];
};

// 16-byte aligned, so cuda::memcpy_async can use cp.async.bulk on SM90+
struct alignas(16) aligned_large_type : large_type
{
  using large_type::large_type;
};

// libcudacxx/test/libcudacxx/cuda/memcpy_async
