// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/util_type.cuh>

#include <cuda/std/type_traits>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>

// Keep the pragmas outside the templates for older nvcc versions.
_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG
template <typename T, unsigned Alignment, template <typename> class Trait = cub::detail::AlignBytes>
void check_alignment()
{
  using traits = Trait<T>;
  STATIC_REQUIRE(cuda::std::is_empty_v<traits>);
  STATIC_REQUIRE(cuda::std::is_same_v<decltype(traits::ALIGN_BYTES), const unsigned>);
  STATIC_REQUIRE(traits::ALIGN_BYTES == Alignment);
  STATIC_REQUIRE(cuda::std::is_same_v<typename traits::Type*, T*>);
  STATIC_REQUIRE(alignof(typename traits::Type) == Alignment);
  STATIC_REQUIRE(alignof(typename Trait<const volatile T>::Type) == Alignment);
  STATIC_REQUIRE(&Trait<const T>::ALIGN_BYTES == &traits::ALIGN_BYTES);
  STATIC_REQUIRE(&Trait<volatile T>::ALIGN_BYTES == &traits::ALIGN_BYTES);
  STATIC_REQUIRE(&Trait<const volatile T>::ALIGN_BYTES == &traits::ALIGN_BYTES);
}

CUB_TEST_CASE("AlignBytes preserves CUDA alignment and forwards cv-qualified types", "[util][type]", CUB_SMALL)
{
  struct alignas(32) custom_type
  {};

  check_alignment<custom_type, 32>();
  check_alignment<int, alignof(int)>();
  check_alignment<double, 8>();
  check_alignment<int2, 8>();
  check_alignment<float4, 16>();
  check_alignment<long2, 2 * sizeof(long)>();
  check_alignment<ulong2, 2 * sizeof(unsigned long)>();

  check_alignment<long4, 16>();
  check_alignment<double4, 16>();
  STATIC_REQUIRE(cuda::std::is_same_v<cub::AlignBytes<int2>, cub::detail::AlignBytes<int2>>);

#if _CCCL_CTK_AT_LEAST(13, 0)
  check_alignment<long4_16a, 16>();
  check_alignment<long4_32a, 32>();
  check_alignment<double4_16a, 16>();
  check_alignment<double4_32a, 32>();
#endif // _CCCL_CTK_AT_LEAST(13, 0)
}
_CCCL_SUPPRESS_DEPRECATED_POP
