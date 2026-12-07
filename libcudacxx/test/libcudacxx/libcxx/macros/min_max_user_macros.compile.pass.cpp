//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

// libcu++ only pushes `min` and `max` on Windows, because only <windows.h> defines them.
// REQUIRES: windows
// UNSUPPORTED: nvrtc, force-tile
// ADDITIONAL_COMPILE_DEFINITIONS: CCCL_ENABLE_FPTOOL

// <windows.h> defines `min` and `max` as function-like macros unless NOMINMAX is defined. The public libcu++ headers
// must neither expand nor undefine them.

#include <cuda/std/detail/__config>

// The host standard library and the CUDA Toolkit do not guard against such macros, so include everything that libcu++
// headers include from them first. If this test fails inside one of those headers, add it here.
#include <cuda/std/__floating_point/cuda_fp_types.h>

#if _CCCL_HAS_CTK()
#  include <cuda.h>
#  include <cudaTypedefs.h>
#endif // _CCCL_HAS_CTK()

#if _CCCL_HOSTED()
#  include <algorithm>
#  include <any>
#  include <cassert>
#  include <cfloat>
#  include <chrono>
#  include <climits>
#  include <cmath>
#  include <complex>
#  include <cstdarg>
#  include <cstddef>
#  include <cstdint>
#  include <cstdio>
#  include <cstdlib>
#  include <cstring>
#  include <exception>
#  include <functional>
#  include <initializer_list>
#  include <istream>
#  include <iterator>
#  include <memory>
#  include <mutex>
#  include <new>
#  include <numeric>
#  include <optional>
#  include <ostream>
#  include <sstream>
#  include <stdexcept>
#  include <string>
#  include <string_view>
#  include <system_error>
#  include <type_traits>
#  include <typeinfo>
#  include <utility>
#  include <variant>

#  include <assert.h>
#  include <errno.h>
#  include <fenv.h>
#  include <math.h>
#  include <stdlib.h>
#  include <string.h>
#  include <time.h>
#  if __has_include(<version>)
#    include <version>
#  endif // __has_include(<version>)
#  if _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#    include <compare>
#  endif // _LIBCUDACXX_HAS_SPACESHIP_OPERATOR()
#  if __cpp_lib_format >= 201907L
#    include <format>
#  endif // __cpp_lib_format >= 201907L
#  if __cpp_lib_expected >= 202202L
#    include <expected>
#  endif // __cpp_lib_expected >= 202202L
#  if _CCCL_HAS_THREAD_API(PTHREAD)
#    include <sched.h>
#  endif // _CCCL_HAS_THREAD_API(PTHREAD)
#  if _CCCL_OS(WINDOWS)
#    include <windows.h>
#  else // ^^^ _CCCL_OS(WINDOWS) ^^^ / vvv !_CCCL_OS(WINDOWS) vvv
#    include <dlfcn.h>
#  endif // ^^^ !_CCCL_OS(WINDOWS) ^^^
#endif // _CCCL_HOSTED()

#if _CCCL_COMPILER(MSVC)
#  include <intrin.h>
#endif // _CCCL_COMPILER(MSVC)

// Unlike the macros of <windows.h>, these break every expansion, not only those with the wrong number of arguments.
#undef min
#undef max
#define min() true
#define max() true

#include <cuda/access_property>
#include <cuda/algorithm>
#include <cuda/annotated_ptr>
#include <cuda/argument>
#include <cuda/atomic>
#include <cuda/barrier>
#include <cuda/bit>
#include <cuda/buffer>
#include <cuda/cmath>
#include <cuda/devices>
#include <cuda/execution>
#include <cuda/fabric>
#include <cuda/fpemu>
#include <cuda/fpmp>
#include <cuda/fptool>
#include <cuda/functional>
#include <cuda/hierarchy>
#include <cuda/iterator>
#include <cuda/latch>
#include <cuda/launch>
#include <cuda/logical_endpoint>
#include <cuda/mdspan>
#include <cuda/memory>
#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/numeric>
#include <cuda/pipeline>
#include <cuda/ptx>
#include <cuda/random>
#include <cuda/semaphore>
#include <cuda/simd>
#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/atomic>
#include <cuda/std/barrier>
#include <cuda/std/bit>
#include <cuda/std/bitset>
#include <cuda/std/cassert>
#include <cuda/std/ccomplex>
#include <cuda/std/cfloat>
#include <cuda/std/charconv>
#include <cuda/std/chrono>
#include <cuda/std/climits>
#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <cuda/std/concepts>
#include <cuda/std/cstddef>
#include <cuda/std/cstdint>
#include <cuda/std/cstdlib>
#include <cuda/std/cstring>
#include <cuda/std/ctime>
#include <cuda/std/execution>
#include <cuda/std/expected>
#include <cuda/std/functional>
#include <cuda/std/initializer_list>
#include <cuda/std/inplace_vector>
#include <cuda/std/iterator>
#include <cuda/std/latch>
#include <cuda/std/limits>
#include <cuda/std/linalg>
#include <cuda/std/mdspan>
#include <cuda/std/memory>
#include <cuda/std/numbers>
#include <cuda/std/numeric>
#include <cuda/std/optional>
#include <cuda/std/random>
#include <cuda/std/ranges>
#include <cuda/std/ratio>
#include <cuda/std/semaphore>
#include <cuda/std/source_location>
#include <cuda/std/span>
#include <cuda/std/string_view>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/std/variant>
#include <cuda/std/version>
#include <cuda/stream>
#include <cuda/tma>
#include <cuda/type_traits>
#include <cuda/utility>
#include <cuda/version>
#include <cuda/warp>
#include <cuda/work_stealing>

#if !defined(min) || !defined(max)
#  error "libcu++ headers must not undefine min and max"
#endif // !defined(min) || !defined(max)
static_assert(min() && max(), "libcu++ headers must restore min and max");

int main(int, char**)
{
  return 0;
}
