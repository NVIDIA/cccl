//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/buffer>
#include <cuda/memory_pool>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>

#include <any> // IWYU pragma: keep
#include <stdexcept>
#include <typeinfo>

#include <test_resources.h>
#include <testing.cuh>

#include "helper.h"

C2H_CCCLRT_TEST("cuda::dynamic_buffer_cast", "[container][buffer]")
{
  const cuda::stream stream{cuda::device_ref{0}};
  cuda::device_memory_pool_ref pool = cuda::device_default_memory_pool(cuda::device_ref{0});

#if _CCCL_CTK_AT_LEAST(12, 9) // pinned memory pools
  SECTION("Pinned buffer can be promoted to both device and host accessible")
  {
    auto pinned    = cuda::make_pinned_buffer<int>(stream, compare_data_initializer_list);
    const int* ptr = pinned.data();
    const auto mr  = pinned.memory_resource();
    cuda::buffer<int> b{cuda::std::move(pinned)};

    auto dev = cuda::dynamic_buffer_cast<cuda::mr::device_accessible>(cuda::std::move(b));
    CHECK(dev.data() == ptr);
    CHECK(dev.size() == 6);
    CHECK(dev.memory_resource() == mr);
    // The buffer owns a copy of the pool, not a reference to the source's resource
    CHECK(cuda::mr::resource_cast<cuda::pinned_memory_pool_ref>(&dev.memory_resource()) != nullptr);

    cuda::buffer<int> b2{cuda::std::move(dev)};
    auto host = cuda::dynamic_buffer_cast<cuda::mr::host_accessible>(cuda::std::move(b2));
    CHECK(host.data() == ptr);
    CHECK(host.memory_resource() == mr);
    CHECK(equal_range(host));
  }

  SECTION("Pinned device or host buffer can be promoted to device and host accessible")
  {
    auto pinned    = cuda::make_pinned_buffer<int>(stream, compare_data_initializer_list);
    const int* ptr = pinned.data();
    const auto mr  = pinned.memory_resource();

    cuda::device_buffer<int> dev{cuda::std::move(pinned)};
    auto both = cuda::dynamic_buffer_cast<cuda::mr::device_accessible, cuda::mr::host_accessible>(cuda::std::move(dev));
    CHECK(both.data() == ptr);
    CHECK(both.memory_resource() == mr);

    cuda::host_buffer<int> host{cuda::std::move(both)};
    auto both2 =
      cuda::dynamic_buffer_cast<cuda::mr::host_accessible, cuda::mr::device_accessible>(cuda::std::move(host));
    CHECK(both2.data() == ptr);
    CHECK(both2.memory_resource() == mr);
    CHECK(equal_range(both2));
  }

  SECTION("Sideways cast of pinned memory")
  {
    auto pinned    = cuda::make_pinned_buffer<int>(stream, compare_data_initializer_list);
    const int* ptr = pinned.data();
    const auto mr  = pinned.memory_resource();
    cuda::device_buffer<int> dev{cuda::std::move(pinned)};
    auto host = cuda::dynamic_buffer_cast<cuda::mr::host_accessible>(cuda::std::move(dev));
    CHECK(host.data() == ptr);
    CHECK(host.memory_resource() == mr);
    CHECK(equal_range(host));
  }

#endif // _CCCL_CTK_AT_LEAST(12, 9)

  SECTION("Properties guaranteed by the source use the static conversion")
  {
    cuda::device_buffer<int> dev{stream, pool, compare_data_initializer_list};
    const int* ptr = dev.data();

    // Same properties
    auto same = cuda::dynamic_buffer_cast<cuda::mr::device_accessible>(cuda::std::move(dev));
    static_assert(cuda::std::is_same_v<decltype(same), cuda::device_buffer<int>>);
    CHECK(same.data() == ptr);

    // Subset of the properties, an empty source is not a subset of anything
    cuda::buffer<int, cuda::mr::device_accessible, cuda::mr::host_accessible> both{
      stream, cuda::mr::legacy_pinned_memory_resource{}, compare_data_initializer_list};
    const int* both_ptr = both.data();
    auto narrowed       = cuda::dynamic_buffer_cast<cuda::mr::host_accessible>(cuda::std::move(both));
    CHECK(narrowed.data() == both_ptr);
    CHECK(equal_range(narrowed));
  }

#if _CCCL_HAS_EXCEPTIONS()
  SECTION("Failed cast leaves the source unchanged")
  {
    cuda::device_buffer<int> dev{stream, pool, compare_data_initializer_list};
    const int* ptr = dev.data();
    cuda::buffer<int> b{cuda::std::move(dev)};

    CHECK_THROWS_AS(cuda::dynamic_buffer_cast<cuda::mr::host_accessible>(cuda::std::move(b)), std::bad_any_cast);
    CHECK(b.data() == ptr);
    CHECK(b.size() == 6);

    auto ok = cuda::dynamic_buffer_cast<cuda::mr::device_accessible>(cuda::std::move(b));
    CHECK(ok.data() == ptr);
    CHECK(equal_range(ok));
  }

  SECTION("Failed host to device cast leaves the source unchanged")
  {
    pageable_host_resource host_only{};
    cuda::host_buffer<int> host{stream, host_only, compare_data_initializer_list};
    const int* ptr = host.data();
    cuda::buffer<int> b{cuda::std::move(host)};

    CHECK_THROWS_AS(cuda::dynamic_buffer_cast<cuda::mr::device_accessible>(cuda::std::move(b)), std::bad_any_cast);
    CHECK(b.data() == ptr);
    CHECK(b.size() == 6);

    auto ok = cuda::dynamic_buffer_cast<cuda::mr::host_accessible>(cuda::std::move(b));
    CHECK(ok.data() == ptr);
    CHECK(equal_range(ok));
  }

  SECTION("Failed device to device and host cast leaves the source unchanged")
  {
    cuda::device_buffer<int> dev{stream, pool, compare_data_initializer_list};
    const int* ptr = dev.data();

    CHECK_THROWS_AS(
      (cuda::dynamic_buffer_cast<cuda::mr::device_accessible, cuda::mr::host_accessible>(cuda::std::move(dev))),
      std::bad_any_cast);
    CHECK(dev.data() == ptr);
    CHECK(dev.size() == 6);
    CHECK(equal_range(dev));
  }

  SECTION("Failed host to device and host cast leaves the source unchanged")
  {
    pageable_host_resource host_only{};
    cuda::host_buffer<int> host{stream, host_only, compare_data_initializer_list};
    const int* ptr = host.data();

    CHECK_THROWS_AS(
      (cuda::dynamic_buffer_cast<cuda::mr::host_accessible, cuda::mr::device_accessible>(cuda::std::move(host))),
      std::bad_any_cast);
    CHECK(host.data() == ptr);
    CHECK(host.size() == 6);
    CHECK(equal_range(host));
  }
#endif // _CCCL_HAS_EXCEPTIONS()
}
