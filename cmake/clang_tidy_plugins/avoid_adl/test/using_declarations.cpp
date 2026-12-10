// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// clang-format off
// CLANG_TIDY_CONFIG_BEGIN
// Checks: cccl-avoid-adl
// ExtraArgs: -std=c++20
// CheckOptions: cccl-avoid-adl.Namespaces=cub;cuda
// CheckOptions: cccl-avoid-adl.NamespaceMacros=cub=_CUB::
// CLANG_TIDY_CONFIG_END

#define _CUB cub

#if __cplusplus >= 202002L
#include <concepts>
#endif

// CHECK-MESSAGES-NOT: {{:[0-9]+:[0-9]+: warning:}}

namespace other_ns
{
constexpr int pick(long) { return 1; }
}

namespace cub
{
using ::other_ns::pick;
}

namespace other_ns
{
constexpr int pick(int) { return 2; }
}

namespace cub
{
// This using declaration only exposes pick(long). Qualifying through other_ns would select pick(int) instead.
constexpr int imported_overload()
{
  return pick(0);
  // CHECK-MESSAGES: :[[@LINE-1]]:{{[0-9]+}}: warning: {{.*}} [cccl-avoid-adl]
  // CHECK-FIXES-LABEL: - DiagnosticName: cccl-avoid-adl
  // CHECK-FIXES: FileOffset: [[#CALL:]]
  // CHECK-FIXES: Replacements:
  // CHECK-FIXES-NEXT: - FilePath:
  // CHECK-FIXES-NEXT: Offset: [[#CALL]]
  // CHECK-FIXES-NEXT: Length: 0
  // CHECK-FIXES-NEXT: ReplacementText: '_CUB::'
  // CHECK-MESSAGES-NOT: {{:[0-9]+:[0-9]+: warning:}}
}

static_assert(::cub::imported_overload() == 1);

inline namespace abi
{
constexpr int inline_target() { return 3; }
}

constexpr int inline_overload()
{
  return inline_target();
  // CHECK-MESSAGES: :[[@LINE-1]]:{{[0-9]+}}: warning: {{.*}} [cccl-avoid-adl]
  // CHECK-FIXES-LABEL: - DiagnosticName: cccl-avoid-adl
  // CHECK-FIXES: FileOffset: [[#CALL:]]
  // CHECK-FIXES: Replacements:
  // CHECK-FIXES-NEXT: - FilePath:
  // CHECK-FIXES-NEXT: Offset: [[#CALL]]
  // CHECK-FIXES-NEXT: Length: 0
  // CHECK-FIXES-NEXT: ReplacementText: '_CUB::'
  // CHECK-MESSAGES-NOT: {{:[0-9]+:[0-9]+: warning:}}
}

static_assert(::cub::inline_overload() == 3);
}

namespace associated
{
struct token { constexpr operator long() const { return 0; } };
constexpr int pick(token) { return 3; }
}

namespace cub
{
template <class T>
constexpr int dependent_pick(T value)
{
  using ::other_ns::pick;
  return pick(value);
}

constexpr int resolved_pick(associated::token value)
{
  using ::other_ns::pick;
  {
    return pick(value);
  }
}

static_assert(::cub::dependent_pick(associated::token{}) == 3);
static_assert(::cub::resolved_pick(associated::token{}) == 3);

constexpr int lambda_local_import(associated::token value)
{
  return [value] {
    using ::other_ns::pick;
    return pick(value);
  }();
}
static_assert(::cub::lambda_local_import(associated::token{}) == 3);

void outside_import(associated::token value)
{
  using ::cub::inline_target;
  pick(value);
  // CHECK-MESSAGES: :[[@LINE-1]]:{{[0-9]+}}: warning: {{.*}} [cccl-avoid-adl]
  // CHECK-FIXES-LABEL: - DiagnosticName: cccl-avoid-adl
  // CHECK-FIXES: ReplacementText: '::associated::'
  // CHECK-MESSAGES-NOT: {{:[0-9]+:[0-9]+: warning:}}
  {
    using ::other_ns::pick;
    pick(value);
  }
  pick(value);
  // CHECK-MESSAGES: :[[@LINE-1]]:{{[0-9]+}}: warning: {{.*}} [cccl-avoid-adl]
  // CHECK-FIXES-LABEL: - DiagnosticName: cccl-avoid-adl
  // CHECK-FIXES: ReplacementText: '::associated::'
  // CHECK-MESSAGES-NOT: {{:[0-9]+:[0-9]+: warning:}}
  using ::other_ns::pick;
  pick(value);
  other_ns::pick(1);
  // CHECK-MESSAGES: :[[@LINE-1]]:{{[0-9]+}}: warning: {{.*}} [cccl-avoid-adl]
  // CHECK-FIXES-LABEL: - DiagnosticName: cccl-avoid-adl
  // CHECK-FIXES: ReplacementText: '::'
  // CHECK-MESSAGES-NOT: {{:[0-9]+:[0-9]+: warning:}}
}
}

namespace customization
{
struct pick_fn
{
  template <class T>
  constexpr int operator()(T const&) const { return 7; }
};
inline constexpr pick_fn pick{};
}

namespace cub
{
constexpr int resolved_object(associated::token value)
{
  using ::customization::pick;
  return pick(value);
}

template <class T>
constexpr int dependent_object(T value)
{
  using ::customization::pick;
  return pick(value);
}

static_assert(::cub::resolved_object(associated::token{}) == 7);
static_assert(::cub::dependent_object(associated::token{}) == 7);

#if __cplusplus >= 202002L
template <class T>
constexpr T swap_with_object(T first, T second)
{
  using ::std::ranges::swap;
  swap(first, second);
  return first;
}
static_assert(::cub::swap_with_object(1, 2) == 2);
#endif
}

// CHECK-FIXES-NOT: DiagnosticName:

// clang-format on
