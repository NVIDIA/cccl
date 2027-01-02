//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__cccl_config>

// g++-15 errors in the regex implementation:
// /usr/include/c++/15/bits/regex_executor.h:243:80: error: argument 1 value is zero [-Werror=alloc-zero]
//   243 |           _State_info(_StateIdT __start, size_t __n)
//       |                                                                                ^
_CCCL_DIAG_SUPPRESS_GCC("-Walloc-zero")

#include <cstdint>
#include <format>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <util/scan_tile_state.h>
#include <util/scan_tile_state_probe.h>

// An uninitialized PTX global encodes zero. A missing declaration is not a valid result.
inline constexpr auto ptx_u64_assignment_regex =
  R"(\.visible\s+\.global\s+\.align\s+\d+\s+\.u64\s+{}\s*(?:=\s*(\d+))?;)";

static std::optional<size_t> find_size_t(const char* ptx, std::string_view name)
{
  const std::regex regex(std::format(ptx_u64_assignment_regex, name));
  std::cmatch match;
  if (std::regex_search(ptx, match, regex))
  {
    return match[1].matched ? std::stoull(match[1].str()) : 0;
  }
  return std::nullopt;
}

// Compatibility path for unsupported name expressions. Both host-read variables must survive this link.
static std::pair<size_t, size_t> get_tile_state_bytes_per_tile(
  cccl_type_info accum_t,
  const std::string& accum_cpp,
  const char** ptx_args,
  size_t num_ptx_args,
  const std::string& arch)
{
  constexpr size_t num_ptx_lto_args       = 3;
  const char* ptx_lopts[num_ptx_lto_args] = {"-lto", arch.c_str(), "-ptx"};

  constexpr std::string_view ptx_src_template = R"XXX(
        #include <cub/agent/single_pass_scan_operators.cuh>
        #include <cuda_bf16.h>
        #include <cuda_fp16.h>
        struct __align__({1}) storage_t {{
           char data[{0}];
        }};
        __device__ size_t description_bytes_per_tile = cub::ScanTileState<{2}>::description_bytes_per_tile;
        __device__ size_t payload_bytes_per_tile = cub::ScanTileState<{2}>::payload_bytes_per_tile;
        )XXX";

  const std::string ptx_src = std::format(ptx_src_template, accum_t.size, accum_t.alignment, accum_cpp);
  auto compile_result =
    begin_linking_nvrtc_program(num_ptx_lto_args, ptx_lopts)
      ->add_program(nvrtc_translation_unit{ptx_src.c_str(), "tile_state_info"})
      ->compile_program({ptx_args, num_ptx_args})
      ->link_program()
      ->finalize_program();
  const auto* ptx        = compile_result.data.get();
  const auto description = find_size_t(ptx, "description_bytes_per_tile");
  const auto payload     = find_size_t(ptx, "payload_bytes_per_tile");
  if (!description || *description == 0 || !payload)
  {
    throw std::runtime_error("Failed to find scan tile sizes in PTX");
  }
  return {*description, *payload};
}

scan_tile_program compile_with_scan_tile_state(
  nvrtc_translation_unit tu,
  nvrtc_expression init_kernel,
  nvrtc_expression main_kernel,
  std::vector<const char*>& args,
  std::span<const char*> link_args,
  const std::string& arch,
  cccl_type_info accum_t,
  const std::string& accum_cpp)
{
  // compile_program compacts null entries in place. Keep the same argument range on a retry.
  std::erase(args, nullptr);
  const auto prepare = [&](nvrtc_translation_unit source) {
    return begin_linking_nvrtc_program(static_cast<uint32_t>(link_args.size()), link_args.data())
      ->add_program(source)
      ->add_expression(init_kernel)
      ->add_expression(main_kernel);
  };

  {
    // The address is used only in a name expression. No definition or device lookup is needed.
    const std::string source     = std::string(tu.program) + R"(
template <unsigned long long D, unsigned long long P>
extern __device__ unsigned char cccl_c_scan_tile_probe;
)";
    const std::string expression = std::format(
      "&cccl_c_scan_tile_probe<(cub::ScanTileState<{0}>::description_bytes_per_tile), "
      "(cub::ScanTileState<{0}>::payload_bytes_per_tile)>",
      accum_cpp);

    auto program = prepare({source, tu.name});
    try
    {
      std::string lowered;
      auto compiled = program->add_expression({expression})
                        ->compile_program({args.data(), args.size()})
                        ->get_name({expression, lowered});
      if (const auto sizes = cccl::detail::decode_scan_tile_probe(lowered))
      {
        return {std::move(compiled), sizes->description, sizes->payload};
      }
    }
    catch (const nvrtc_error& error)
    {
      if (error.result != NVRTC_ERROR_INVALID_INPUT && error.result != NVRTC_ERROR_COMPILATION
          && error.result != NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID)
      {
        throw;
      }
    }
  }

  // A compiler may reject the expression during registration or compilation, or mangle it differently.
  // Compilation errors do not identify which expression failed. Retry the original source
  // rather than parsing diagnostics. A genuine kernel error can be reported twice and must propagate.
  auto compiled                     = prepare(tu)->compile_program({args.data(), args.size()});
  const auto [description, payload] = get_tile_state_bytes_per_tile(accum_t, accum_cpp, args.data(), args.size(), arch);
  return {std::move(compiled), description, payload};
}
