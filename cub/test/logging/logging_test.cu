// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// This test is driven from the CMakeLists.txt in the same directory

#include <cub/detail/logging.cuh>

#include <iostream>
#include <string>
#include <type_traits> // IWYU pragma: keep
#include <utility> // IWYU pragma: keep

// Sentinels grepped for by ctest. Keep in sync with test/logging/CMakeLists.txt.
static constexpr auto log_sentinel        = "CCCL_LOG_SENTINEL";
static constexpr auto log_always_sentinel = "CCCL_LOG_ALWAYS_SENTINEL";

#ifndef CCCL_DISABLE_LOGGING
// log_stream only accepts the types that it can format. Any other arithmetic or pointer type must be rejected instead
// of silently converting to one of them.
template <typename T, typename = void>
inline constexpr bool can_log = false;

template <typename T>
inline constexpr bool can_log<T, std::void_t<decltype(std::declval<cub::detail::log_stream&>() << std::declval<T>())>> =
  true;

static_assert(can_log<const char*>);
static_assert(can_log<char>);
static_assert(can_log<bool>);
static_assert(can_log<short>);
static_assert(can_log<unsigned short>);
static_assert(can_log<int>);
static_assert(can_log<unsigned>);
static_assert(can_log<long>);
static_assert(can_log<unsigned long>);
static_assert(can_log<long long>);
static_assert(can_log<unsigned long long>);
static_assert(can_log<double>);

// signed char and unsigned char are not checked: <ostream>, which this test includes through <iostream>, declares
// inserters for them that apply to every stream of char and forward to the one for char
static_assert(!can_log<wchar_t>);
static_assert(!can_log<float>);
static_assert(!can_log<long double>);
static_assert(!can_log<void*>);
static_assert(!can_log<const int*>);
#endif // !CCCL_DISABLE_LOGGING

int main(int argc, char** argv) // NOLINT(misc-const-correctness)
{
  if (argc != 2)
  {
    std::cerr << "logging_test: expected exactly one of --expect-enabled or --expect-disabled\n";
    return 2;
  }

  const std::string arg = argv[1];
  bool expect_enabled;
  if (arg == "--expect-enabled")
  {
    expect_enabled = true;
  }
  else if (arg == "--expect-disabled")
  {
    expect_enabled = false;
  }
  else
  {
    std::cerr << "logging_test: unknown argument '" << arg << "'\n";
    return 2;
  }

  const bool enabled = cub::detail::logging_enabled();
  if (enabled != expect_enabled)
  {
    std::cerr
      << "logging_test: logging_enabled() == " << std::boolalpha << enabled << ", expected " << expect_enabled << '\n';
    return 1;
  }

  // Emits its sentinel only when logging is enabled (and compiled in).
  cub::detail::log("%s\n", log_sentinel);
  // Emits its sentinel whenever logging is compiled in, independently of the environment.
  cub::detail::log_always("%s\n", log_always_sentinel);
  return 0;
}
