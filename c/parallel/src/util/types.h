//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#pragma once

#include <cub/device/dispatch/tuning/common.cuh>

#include <cuda/std/cstdint>

#include <cstddef>
#include <cstring>
#include <format>
#include <memory>
#include <string>
#include <string_view>

#ifdef _WIN32
#  include <mutex>
#endif // _WIN32

#include "errors.h"
#include <cccl/c/types.h>

// Keep opaque values in registers as words. Both the size and the caller's
// alignment must support the word's width, including for offset pointers.
inline std::string make_storage_member(std::size_t size, std::size_t alignment)
{
  if (size == 0)
  {
    return "unsigned char data[1]";
  }
  if (alignment != 0)
  {
    if (size % 8 == 0 && alignment % 8 == 0)
    {
      return std::format("unsigned long long data[{}]", size / 8);
    }
    if (size % 4 == 0 && alignment % 4 == 0)
    {
      return std::format("unsigned int data[{}]", size / 4);
    }
    if (size % 2 == 0 && alignment % 2 == 0)
    {
      return std::format("unsigned short data[{}]", size / 2);
    }
  }
  return std::format("unsigned char data[{}]", size);
}

struct storage_t;
struct input_storage_t;
struct output_storage_t;
struct items_storage_t; // Used in merge_sort

// On Windows, nvrtcGetTypeName calls UnDecorateSymbolName from Dbghelp.dll,
// which, for certain input types, returns string representations that nvcc
// balks on (e.g. `long long` becomes `__int64`).  This helper function looks
// for these unsupported types and converts them to nvcc-compatible types.
// The method signature is kept identical to `nvrtcGetTypeName` so that this
// helper can be used as a drop-in replacement.
#ifdef _WIN32
// The Windows nvrtcGetTypeName path demangles through DbgHelp's
// UnDecorateSymbolName, which Microsoft documents as single-threaded: concurrent
// calls "will likely result in unexpected behavior or memory corruption." Under
// free-threaded Python, distinct-key build storms resolve type names on multiple
// threads at once, and the returned names get swapped/corrupted, producing bogus
// NVRTC name expressions (e.g. a transform kernel instantiated with a reduce
// policy). Serialize every call through one process-wide mutex; the `inline`
// variable is a single instance shared across all `cccl_type_name_from_nvrtc<T>`
// instantiations and translation units.
inline std::mutex nvrtc_type_name_mutex;
#endif // _WIN32

template <typename T>
nvrtcResult cccl_type_name_from_nvrtc(std::string* result)
{
#ifdef _WIN32
  const std::lock_guard<std::mutex> lock(nvrtc_type_name_mutex);
#endif // _WIN32
  if (const nvrtcResult res = nvrtcGetTypeName<T>(result); res != NVRTC_SUCCESS)
  {
    return res;
  }

  if (result->find("unsigned __int64") != std::string::npos)
  {
    *result = "::cuda::std::uint64_t";
  }
  else if (result->find("__int64") != std::string::npos)
  {
    *result = "::cuda::std::int64_t";
  }

  return NVRTC_SUCCESS;
}

template <typename StorageT = storage_t>
std::string cccl_type_enum_to_name(cccl_type_enum type, bool is_pointer = false)
{
  std::string result;

  switch (type)
  {
    case cccl_type_enum::CCCL_INT8:
      result = "::cuda::std::int8_t";
      break;
    case cccl_type_enum::CCCL_INT16:
      result = "::cuda::std::int16_t";
      break;
    case cccl_type_enum::CCCL_INT32:
      result = "::cuda::std::int32_t";
      break;
    case cccl_type_enum::CCCL_INT64:
      result = "::cuda::std::int64_t";
      break;
    case cccl_type_enum::CCCL_UINT8:
      result = "::cuda::std::uint8_t";
      break;
    case cccl_type_enum::CCCL_UINT16:
      result = "::cuda::std::uint16_t";
      break;
    case cccl_type_enum::CCCL_UINT32:
      result = "::cuda::std::uint32_t";
      break;
    case cccl_type_enum::CCCL_UINT64:
      result = "::cuda::std::uint64_t";
      break;
    case cccl_type_enum::CCCL_FLOAT16:
#if _CCCL_HAS_NVFP16()
      result = "__half";
      break;
#else
      throw std::runtime_error("float16 is not supported");
#endif
    case cccl_type_enum::CCCL_BFLOAT16:
#if _CCCL_HAS_NVBF16()
      result = "__nv_bfloat16";
      break;
#else
      throw std::runtime_error("bfloat16 is not supported");
#endif
    case cccl_type_enum::CCCL_FLOAT32:
      result = "float";
      break;
    case cccl_type_enum::CCCL_FLOAT64:
      result = "double";
      break;
    case cccl_type_enum::CCCL_STORAGE:
      check(cccl_type_name_from_nvrtc<StorageT>(&result));
      break;
    case cccl_type_enum::CCCL_BOOLEAN:
      result = "bool";
      break;
  }

  if (is_pointer)
  {
    result += "*";
  }

  return result;
}

inline constexpr cub::detail::type_t cccl_type_enum_to_cub_type(cccl_type_enum type)
{
  switch (type)
  {
    case CCCL_BOOLEAN:
      return cub::detail::type_t::boolean;
    case CCCL_INT8:
      return cub::detail::type_t::int8;
    case CCCL_INT16:
      return cub::detail::type_t::int16;
    case CCCL_INT32:
      return cub::detail::type_t::int32;
    case CCCL_INT64:
      return cub::detail::type_t::int64;
    case CCCL_UINT8:
      return cub::detail::type_t::uint8;
    case CCCL_UINT16:
      return cub::detail::type_t::uint16;
    case CCCL_UINT32:
      return cub::detail::type_t::uint32;
    case CCCL_UINT64:
      return cub::detail::type_t::uint64;
    case CCCL_FLOAT32:
      return cub::detail::type_t::float32;
    case CCCL_FLOAT64:
      return cub::detail::type_t::float64;
    case CCCL_FLOAT16:
    case CCCL_BFLOAT16:
    case CCCL_STORAGE:
    default:
      return cub::detail::type_t::other;
  }
}

inline char* duplicate_c_string(std::string_view s)
{
  auto p = std::make_unique<char[]>(s.size() + 1);
  std::memcpy(p.get(), s.data(), s.size());
  p[s.size()] = '\0';
  return p.release();
}

// A custom op has a name but no LTOIR — kernel-only compile mode leaves the op unresolved.
inline bool is_custom_op(cccl_op_t op)
{
  return op.code_size == 0 && op.name != nullptr && op.name[0] != '\0';
}

inline constexpr cub::detail::op_kind_t cccl_op_kind_to_cub_op(cccl_op_kind_t type)
{
  switch (type)
  {
    case CCCL_PLUS:
      return cub::detail::op_kind_t::plus;
    case CCCL_MINIMUM:
      return cub::detail::op_kind_t::min;
    case CCCL_MAXIMUM:
      return cub::detail::op_kind_t::max;
    default:
      return cub::detail::op_kind_t::other;
  }
}
