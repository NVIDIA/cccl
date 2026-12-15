//===----------------------------------------------------------------------===//
//
// Part of the libcu++ Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// We cannot suppress execution checks in cuda::std::construct_at
// UNSUPPORTED: clang-14

#include <cuda/std/cassert>
#include <cuda/std/optional>
#include <cuda/std/type_traits>

#include <nv/target>

#include "host_device_types.h"
#include "test_macros.h"

#if _CCCL_TILE_COMPILATION() || _CCCL_DEVICE_COMPILATION()
template <class T>
TEST_DEVICE_FUNC void test()
{
  using optional = cuda::std::optional<T>;
  { // default construction
    optional default_constructed{};
    assert(!default_constructed.has_value());
  }

  if constexpr (!cuda::std::is_reference_v<T>)
  { // in_place zero initialization
    optional in_place_zero_initialization{cuda::std::in_place};
    assert(in_place_zero_initialization.has_value());
    assert(*in_place_zero_initialization == 0);
  }

  cuda::std::remove_reference_t<T> val{42};
  { // in_place initialization
    optional in_place_initialization{cuda::std::in_place, val};
    assert(in_place_initialization.has_value());
    assert(*in_place_initialization == 42);
  }

  { // value initialization
    optional value_initialization{val};
    assert(value_initialization.has_value());
    assert(*value_initialization == 42);
  }

  { // copy construction
    optional input{val};
    optional dest{input};
    assert(dest.has_value());
    assert(*dest == 42);
  }

  { // move construction
    optional input{val};
    optional dest{cuda::std::move(input)};
    assert(dest.has_value());
    assert(*dest == 42);
  }

  cuda::std::remove_reference_t<T> other_val{1337};
  { // assignment, value to value
    optional input{val};
    optional dest{other_val};
    dest = input;
    assert(dest.has_value());
    assert(*dest == 42);
  }

  { // assignment, value to empty
    optional input{val};
    optional dest{};
    dest = input;
    assert(dest.has_value());
    assert(*dest == 42);
  }

  { // assignment, empty to value
    optional input{};
    optional dest{other_val};
    dest = input;
    assert(!dest.has_value());
  }

  { // assignment, empty to empty
    optional input{};
    optional dest{};
    dest = input;
    assert(!dest.has_value());
  }

  { // comparison with optional
    optional lhs{val};
    optional rhs{other_val};
    assert(!(lhs == rhs));
    assert(lhs != rhs);
    assert(lhs < rhs);
    assert(lhs <= rhs);
    assert(!(lhs > rhs));
    assert(!(lhs >= rhs));
  }

  { // comparison with type
    optional opt{val};
    assert(opt == device_only_type{val});
    assert(device_only_type{val} == opt);
    assert(opt != device_only_type{other_val});
    assert(device_only_type{other_val} != opt);

    assert(opt < device_only_type{other_val});
    assert(device_only_type{7} < opt);
    assert(opt <= device_only_type{other_val});
    assert(device_only_type{7} <= opt);

    assert(opt > device_only_type{7});
    assert(device_only_type{other_val} > opt);
    assert(opt >= device_only_type{7});
    assert(device_only_type{other_val} >= opt);
  }

  { // swap
    optional lhs{val};
    optional rhs{other_val};
    lhs.swap(rhs);
    assert(*lhs == 1337);
    assert(*rhs == 42);

    swap(lhs, rhs);
    assert(*lhs == 42);
    assert(*rhs == 1337);
  }
}

TEST_DEVICE_FUNC void test()
{
  test<device_only_type>();
  test<device_only_type&>();
}
#endif // _CCCL_TILE_COMPILATION() || _CCCL_DEVICE_COMPILATION()

#if _CCCL_TILE_COMPILATION() //  cannot run main because its __tile_global__
__global__ void test_kernel()
{
  test();
}

int main(int arg, char** argv)
{
  NV_IF_TARGET(NV_IS_HOST, (test_kernel<<<1, 1>>>();))
  return 0;
}
#else // ^^^ _CCCL_TILE_COMPILATION() ^^^ / vvv !_CCCL_TILE_COMPILATION() vvv
int main(int arg, char** argv)
{
  NV_IF_TARGET(NV_IS_DEVICE, test();)
  return 0;
}
#endif // !_CCCL_TILE_COMPILATION()
