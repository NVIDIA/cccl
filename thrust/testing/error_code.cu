// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <thrust/system/error_code.h>

#include <set>

#include <unittest/unittest.h>

TEST_CASE("TestErrorCodeLessSameCategory", "[error_code]")
{
  const thrust::system::error_code a(3, thrust::system::generic_category());
  const thrust::system::error_code b(5, thrust::system::generic_category());

  REQUIRE(a < b);
  REQUIRE_FALSE(b < a);
  REQUIRE_FALSE(a < a);
}

TEST_CASE("TestErrorCodeLessDifferentCategory", "[error_code]")
{
  const thrust::system::error_category& generic = thrust::system::generic_category();
  const thrust::system::error_category& system  = thrust::system::system_category();
  const bool generic_first                      = generic < system;

  // the category is compared first, the value only breaks ties
  const thrust::system::error_code g(2, generic);
  const thrust::system::error_code s(1, system);
  REQUIRE((g < s) == generic_first);
  REQUIRE((s < g) == !generic_first);
}

TEST_CASE("TestErrorCodeInSet", "[error_code]")
{
  const thrust::system::error_code a(3, thrust::system::generic_category());
  const thrust::system::error_code b(5, thrust::system::generic_category());

  const std::set<thrust::system::error_code> codes{a, b, a};
  REQUIRE(codes.size() == 2);
}
