//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA Core Compute Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cub/detail/choose_offset.cuh>
#include <cub/detail/launcher/cuda_driver.cuh>
#include <cub/device/dispatch/dispatch_transform.cuh>
#include <cub/device/dispatch/tuning/tuning_transform.cuh>
#include <cub/util_arch.cuh>
#include <cub/util_temporary_storage.cuh>

#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/cstdint>
#include <cuda/std/memory>

#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <nvrtc.h>
#include <stdio.h> // printf

#include "jit_templates/templates/input_iterator.h"
#include "jit_templates/templates/operation.h"
#include "jit_templates/templates/output_iterator.h"
#include "jit_templates/traits.h"
#include "util/nvjitlink.h"
#include "util/serialization.h"
#include <cccl/c/serialization.h>
#include <cccl/c/transform.h>
#include <cccl/c/types.h> // cccl_type_info
#include <nvrtc/command_list.h>
#include <nvrtc/ltoir_list_appender.h>
#include <util/build_utils.h>
#include <util/context.h>
#include <util/errors.h>
#include <util/indirect_arg.h>
#include <util/types.h>

struct device_transform_policy;

using OffsetT = ptrdiff_t;
static_assert(std::is_same_v<cub::detail::choose_signed_offset_t<OffsetT>, OffsetT>,
              "OffsetT must be signed int32 or int64");

struct unary_transform_input_iterator_tag;
struct unary_transform_output_iterator_tag;
struct unary_transform_operation_tag;
struct binary_transform_input1_iterator_tag;
struct binary_transform_input2_iterator_tag;
struct binary_transform_output_iterator_tag;
struct binary_transform_operation_tag;
struct input_storage_t;
struct output_storage_t;
struct input1_storage_t;
struct input2_storage_t;

namespace transform
{
// The prefetch stride depends on the compiler's PTX ISA, so the library's build compiler and NVRTC can select
// different values. Only device code uses this field; it does not affect the host's launch configuration. Match
// NVRTC's stride in the expected policy while retaining the full policy comparison for the other fields.
template <int NumInputs>
cub::TransformPolicy
expected_jit_policy(const cub::detail::transform::policy_selector<NumInputs>& selector, cuda::compute_capability cc)
{
  auto policy = selector(cc);
  if (cc >= cuda::compute_capability{9, 0})
  {
    int major = 0;
    int minor = 0;
    check(nvrtcVersion(&major, &minor));
    policy.prefetch.prefetch_byte_stride = major * 100 + minor >= 1304 ? 32 : 128;
  }
  return policy;
}

std::string
get_kernel_name(std::string_view input_iterator_t, std::string_view output_iterator_t, std::string_view transform_op_t)
{
  std::string chained_policy_t;
  check(cccl_type_name_from_nvrtc<device_transform_policy>(&chained_policy_t));

  std::string offset_t;
  check(cccl_type_name_from_nvrtc<OffsetT>(&offset_t));

  return std::format(
    "cub::detail::transform::transform_kernel<{0}, {1}, cuda::always_true, {2}, {3}, {4}>",
    chained_policy_t, // 0
    offset_t, // 1
    transform_op_t, // 2
    output_iterator_t, // 3
    input_iterator_t); // 4
}

std::string get_kernel_name(std::string_view input1_iterator_t,
                            std::string_view input2_iterator_t,
                            std::string_view output_iterator_t,
                            std::string_view transform_op_t)
{
  std::string chained_policy_t;
  check(cccl_type_name_from_nvrtc<device_transform_policy>(&chained_policy_t));

  std::string offset_t;
  check(cccl_type_name_from_nvrtc<OffsetT>(&offset_t));

  return std::format(
    "cub::detail::transform::transform_kernel<{0}, {1}, cuda::always_true, {2}, {3}, {4}, "
    "{5}>",
    chained_policy_t, // 0
    offset_t, // 1
    transform_op_t, // 2
    output_iterator_t, // 3
    input1_iterator_t, // 4
    input2_iterator_t); // 5
}

namespace cdt = cub::detail::transform;

struct cache
{
  // One build result (and therefore one cache) is shared by every thread using
  // the same transform specialization, and the Python bindings invoke the
  // native call with the GIL released (or on free-threaded CPython). Each
  // config is therefore filled exactly once through its once_flag; after that,
  // readers on any thread take only the call_once fast path.
  std::once_flag async_config_once;
  std::once_flag prefetch_config_once;
  cuda::std::optional<cub::detail::transform::cuda_expected<cub::detail::transform::async_config>> async_config{};
  cuda::std::optional<cub::detail::transform::cuda_expected<cub::detail::transform::prefetch_config>> prefetch_config{};
};

template <int NumInputs>
struct transform_kernel_source
{
  cccl_device_transform_build_result_t& build;
  cuda::std::array<cub::detail::iterator_info, NumInputs> inputs;

  template <class ActionT>
  cub::detail::transform::cuda_expected<cub::detail::transform::async_config>
  CacheAsyncConfiguration(const ActionT& action)
  {
    auto* const cache = reinterpret_cast<transform::cache*>(build.cache);
    if (cache == nullptr)
    {
      return action();
    }
    std::call_once(cache->async_config_once, [&] {
      cache->async_config = action();
    });
    return *cache->async_config;
  }

  template <class ActionT>
  cub::detail::transform::cuda_expected<cub::detail::transform::prefetch_config>
  CachePrefetchConfiguration(const ActionT& action)
  {
    auto* const cache = reinterpret_cast<transform::cache*>(build.cache);
    if (cache == nullptr)
    {
      return action();
    }
    std::call_once(cache->prefetch_config_once, [&] {
      cache->prefetch_config = action();
    });
    return *cache->prefetch_config;
  }

  CUkernel TransformKernel() const
  {
    return build.transform_kernel;
  }

  int LoadedBytesPerIteration() const
  {
    return build.loaded_bytes_per_iteration;
  }

  const auto& InputIteratorInfos() const
  {
    return inputs;
  }

  template <typename It>
  static constexpr It MakeIteratorKernelArg(It it)
  {
    return it;
  }

  static cdt::kernel_arg<char*> MakeAlignedBasePtrKernelArg(indirect_iterator_t it, unsigned align)
  {
    _CCCL_ASSERT(it.value_size != 0, "a non-pointer iterator passed into MakeALignedBasePtrKernelArg");
    return cdt::make_aligned_base_ptr_kernel_arg(*static_cast<char**>(it.ptr), align);
  }

private:
  static auto is_pointer_aligned(const indirect_iterator_t& it, ::cuda::std::size_t alignment)
  {
    return it.value_size != 0 && ::cuda::is_aligned(*static_cast<char**>(it.ptr), alignment);
  }

public:
  template <typename... Iterators>
  static bool CanVectorize(int vec_size, Iterators... its)
  {
    return (is_pointer_aligned(its, its.value_size * vec_size) && ...);
  }
};

auto make_iterator_info(cccl_iterator_t it) -> cub::detail::iterator_info
{
  // TODO(bgruber): CCCL_STORAGE is not necessarily trivially relocatable, but how can we know this here?
  // gevtushenko said, that he is not aware of types which are not trivially relocatable for now, since
  // CCCL_STORAGE is used to store user-defined types, and CCCL.C does not support any kind of constructors at the
  // moment. So I guess we are fine until CCCL_STORAGE supports such complex types.
  const auto vt_is_trivially_relocatable = true; // input_it.value_type.type != CCCL_STORAGE;
  const auto is_contiguous               = it.type == CCCL_POINTER;
  return {static_cast<int>(it.value_type.size),
          static_cast<int>(it.value_type.alignment),
          vt_is_trivially_relocatable,
          is_contiguous};
}
} // namespace transform

CUresult cccl_device_unary_transform_compile(
  cccl_device_transform_build_result_t* build_ptr,
  cccl_iterator_t input_it,
  cccl_iterator_t output_it,
  cccl_op_t op,
  int cc_major,
  int cc_minor,
  const char* cub_path,
  const char* thrust_path,
  const char* libcudacxx_path,
  const char* ctk_path,
  const cccl_build_config* config)
try
{
  const char* name = "test";

  const auto [input_iterator_name, input_iterator_src] =
    get_specialization<unary_transform_input_iterator_tag, input_iterator_traits>(
      template_id<input_iterator_traits>(), tagged_arg<input_storage_t, cccl_iterator_t>{input_it});
  const auto [output_iterator_name, output_iterator_src] =
    get_specialization<unary_transform_output_iterator_tag, output_iterator_traits>(
      template_id<output_iterator_traits>(),
      tagged_arg<output_storage_t, cccl_iterator_t>{output_it},
      tagged_arg<output_storage_t, cccl_type_info>{output_it.value_type});
  const auto [op_name, op_src] = get_specialization<unary_transform_operation_tag, unary_user_operation_traits>(
    template_id<unary_user_operation_traits>(),
    op,
    tagged_arg<output_storage_t, cccl_type_info>{output_it.value_type},
    tagged_arg<input_storage_t, cccl_type_info>{input_it.value_type});

  const auto inputs     = cuda::std::array<cub::detail::iterator_info, 1>{transform::make_iterator_info(input_it)};
  const auto output     = transform::make_iterator_info(output_it);
  const auto policy_sel = cub::detail::transform::policy_selector<1>{false, true, inputs, output};

  // TODO(bgruber): drop this if tuning policies become formattable
  std::stringstream policy_sel_str;
  policy_sel_str << transform::expected_jit_policy(policy_sel, cuda::compute_capability{cc_major, cc_minor});

  const auto policy_hub_expr = std::format(
    "cub::detail::transform::policy_selector_from_types<false, true, ::cuda::std::tuple<{}>, {}>",
    input_iterator_name,
    output_iterator_name);

  std::string final_src = std::format(
    R"XXX(
#include <cub/device/dispatch/tuning/tuning_transform.cuh>
#include <cub/device/dispatch/kernels/kernel_transform.cuh>
{0}
struct __align__({2}) input_storage_t {{
  {1};
}};
struct __align__({4}) output_storage_t {{
  {3};
}};
{5}
{6}
{7}
using device_transform_policy = {8};
using namespace cub;
using namespace cub::detail::transform;
static_assert(device_transform_policy()(detail::current_tuning_cc()) == {9}, "Host generated and JIT compiled policy mismatch");
)XXX",
    jit_template_header_contents, // 0
    make_storage_member(input_it.value_type.size, input_it.value_type.alignment), // 1
    input_it.value_type.alignment, // 2
    make_storage_member(output_it.value_type.size, output_it.value_type.alignment), // 3
    output_it.value_type.alignment, // 4
    input_iterator_src, // 5
    output_iterator_src, // 6
    op_src, // 7
    policy_hub_expr, // 8
    policy_sel_str.view()); // 9

#if false // CCCL_DEBUGGING_SWITCH
    fflush(stderr);
    printf("\nCODE4NVRTC BEGIN\n%sCODE4NVRTC END\n", final_src.c_str());
    fflush(stdout);
#endif

  std::string kernel_name = transform::get_kernel_name(input_iterator_name, output_iterator_name, op_name);
  std::string kernel_lowered_name;

  const std::string arch = std::format("-arch=sm_{0}{1}", cc_major, cc_minor);

  // Note: `-default-device` is needed because of the use of lambdas
  // in the transform kernel code. Qualifying those explicitly with
  // `__device__` seems not to be supported by NVRTC.
  std::vector<const char*> args = {
    arch.c_str(),
    cub_path,
    thrust_path,
    libcudacxx_path,
    ctk_path,
    "-rdc=true",
    "-dlto",
    "-default-device",
    "-DCUB_DISABLE_CDP",
    "-std=c++20"};

  cccl::detail::extend_args_with_build_config(args, config);

  constexpr size_t num_lto_args   = 2;
  const char* lopts[num_lto_args] = {"-lto", arch.c_str()};

  // Collect all LTO-IRs to be linked (empty in kernel-only mode).
  nvrtc_linkable_list linkable_list;
  nvrtc_linkable_list_appender appender{linkable_list};

  appender.append_operation(op);
  appender.add_iterator_definition(input_it);
  appender.add_iterator_definition(output_it);

  // kernel-only mode: extract kernel LTOIR without linking the operator in.
  const bool kernel_only = is_custom_op(op);

  auto post_build =
    begin_linking_nvrtc_program(kernel_only ? 0 : num_lto_args, kernel_only ? nullptr : lopts)
      ->add_program(nvrtc_translation_unit{final_src.c_str(), name})
      ->add_expression({kernel_name})
      ->compile_program({args.data(), args.size()})
      ->get_name({kernel_name, kernel_lowered_name});

  struct free_deleter
  {
    void operator()(void* p) const
    {
      std::free(p);
    }
  };
  // avoid new and delete which requires the allocated and freed types to match
  static_assert(::cuda::is_trivially_copyable_v<decltype(policy_sel)>);
  std::unique_ptr<void, free_deleter> runtime_policy(std::malloc(sizeof(policy_sel)));
  if (!runtime_policy)
  {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  std::memcpy(runtime_policy.get(), &policy_sel, sizeof(policy_sel));
  auto cache_obj        = std::make_unique<transform::cache>();
  auto kernel_name_copy = std::unique_ptr<char[]>(duplicate_c_string(kernel_lowered_name));

  build_ptr->loaded_bytes_per_iteration = static_cast<int>(input_it.value_type.size);
  build_ptr->cc                         = cc_major * 10 + cc_minor;
  // Zero-init fields set by _load, not _compile.
  build_ptr->library          = nullptr;
  build_ptr->transform_kernel = nullptr;

  // All potentially-throwing operations come before any release() calls so that
  // unique_ptrs automatically clean up on exception.
  if (kernel_only)
  {
    auto [ltoir_size, ltoir_data] = post_build->get_program_ltoir();
    build_ptr->payload            = ltoir_data.release();
    build_ptr->payload_size       = ltoir_size;
    build_ptr->payload_kind       = CCCL_PAYLOAD_LTOIR;
  }
  else
  {
    nvrtc_link_result result = post_build->link_program()->add_link_list(linkable_list)->finalize_program();
    build_ptr->payload       = (void*) result.data.release();
    build_ptr->payload_size  = result.size;
    build_ptr->payload_kind  = CCCL_PAYLOAD_CUBIN;
  }

  build_ptr->cache                         = cache_obj.release();
  build_ptr->transform_kernel_lowered_name = kernel_name_copy.release();
  build_ptr->runtime_policy                = runtime_policy.release();
  build_ptr->runtime_policy_size           = sizeof(policy_sel);

  return CUDA_SUCCESS;
}
catch (const std::exception& exc)
{
  fflush(stderr);
  printf("\nEXCEPTION in cccl_device_unary_transform_compile(): %s\n", exc.what());
  fflush(stdout);
  return CUDA_ERROR_UNKNOWN;
}

CUresult cccl_device_transform_load(cccl_device_transform_build_result_t* build_ptr)
try
{
  if (build_ptr == nullptr || build_ptr->payload == nullptr || build_ptr->payload_size == 0
      || build_ptr->payload_kind != CCCL_PAYLOAD_CUBIN || build_ptr->transform_kernel_lowered_name == nullptr
      || build_ptr->transform_kernel_lowered_name[0] == '\0')
  {
    return CUDA_ERROR_INVALID_VALUE;
  }
  CUresult status =
    cuLibraryLoadData(&build_ptr->library, build_ptr->payload, nullptr, nullptr, 0, nullptr, nullptr, 0);
  if (status != CUDA_SUCCESS)
  {
    return status;
  }
  try
  {
    check(
      cuLibraryGetKernel(&build_ptr->transform_kernel, build_ptr->library, build_ptr->transform_kernel_lowered_name));
  }
  catch (...)
  {
    cuLibraryUnload(build_ptr->library);
    build_ptr->library = nullptr;
    throw;
  }
  return CUDA_SUCCESS;
}
catch (const std::exception& exc)
{
  fflush(stderr);
  printf("\nEXCEPTION in cccl_device_transform_load(): %s\n", exc.what());
  fflush(stdout);
  return CUDA_ERROR_UNKNOWN;
}

CUresult cccl_device_unary_transform_build_ex(
  cccl_device_transform_build_result_t* build_ptr,
  cccl_iterator_t input_it,
  cccl_iterator_t output_it,
  cccl_op_t op,
  int cc_major,
  int cc_minor,
  const char* cub_path,
  const char* thrust_path,
  const char* libcudacxx_path,
  const char* ctk_path,
  const cccl_build_config* config)
{
  CUresult r = cccl_device_unary_transform_compile(
    build_ptr, input_it, output_it, op, cc_major, cc_minor, cub_path, thrust_path, libcudacxx_path, ctk_path, config);
  if (r != CUDA_SUCCESS)
  {
    return r;
  }
  CUresult load_r = cccl_device_transform_load(build_ptr);
  if (load_r != CUDA_SUCCESS)
  {
    cccl_device_transform_cleanup(build_ptr);
  }
  return load_r;
}

CUresult cccl_device_unary_transform(
  cccl_device_transform_build_result_t build,
  cccl_iterator_t d_in,
  cccl_iterator_t d_out,
  uint64_t num_items,
  cccl_op_t op,
  CUstream stream)
{
  bool pushed    = false;
  CUresult error = CUDA_SUCCESS;
  try
  {
    pushed = try_push_context();

    CUdevice cu_device;
    check(cuCtxGetDevice(&cu_device));
    error = static_cast<CUresult>(transform::cdt::dispatch<transform::cdt::requires_stable_address::no>(
      ::cuda::std::tuple<indirect_iterator_t>{d_in},
      indirect_iterator_t{d_out},
      static_cast<OffsetT>(num_items),
      ::cuda::always_true{},
      indirect_arg_t{op},
      stream,
      *static_cast<cub::detail::transform::policy_selector<1>*>(build.runtime_policy),
      transform::transform_kernel_source<1>{build, {transform::make_iterator_info(d_in)}},
      cub::detail::CudaDriverLauncherFactory{cu_device, build.cc}));
  }
  catch (const std::exception& exc)
  {
    fflush(stderr);
    printf("\nEXCEPTION in cccl_device_unary_transform(): %s\n", exc.what());
    fflush(stdout);
    error = CUDA_ERROR_UNKNOWN;
  }
  if (pushed)
  {
    CUcontext cu_context;
    cuCtxPopCurrent(&cu_context);
  }
  return error;
}

CUresult cccl_device_binary_transform_compile(
  cccl_device_transform_build_result_t* build_ptr,
  cccl_iterator_t input1_it,
  cccl_iterator_t input2_it,
  cccl_iterator_t output_it,
  cccl_op_t op,
  int cc_major,
  int cc_minor,
  const char* cub_path,
  const char* thrust_path,
  const char* libcudacxx_path,
  const char* ctk_path,
  const cccl_build_config* config)
try
{
  const char* name = "test";

  const auto [input1_iterator_name, input1_iterator_src] =
    get_specialization<binary_transform_input1_iterator_tag, input_iterator_traits>(
      template_id<input_iterator_traits>(), tagged_arg<input1_storage_t, cccl_iterator_t>{input1_it});
  const auto [input2_iterator_name, input2_iterator_src] =
    get_specialization<binary_transform_input2_iterator_tag, input_iterator_traits>(
      template_id<input_iterator_traits>(), tagged_arg<input2_storage_t, cccl_iterator_t>{input2_it});
  const auto [output_iterator_name, output_iterator_src] =
    get_specialization<binary_transform_output_iterator_tag, output_iterator_traits>(
      template_id<output_iterator_traits>(),
      tagged_arg<output_storage_t, cccl_iterator_t>{output_it},
      tagged_arg<output_storage_t, cccl_type_info>{output_it.value_type});
  const auto [op_name, op_src] = get_specialization<binary_transform_operation_tag, binary_user_operation_traits>(
    template_id<binary_user_operation_traits>(),
    op,
    tagged_arg<output_storage_t, cccl_type_info>{output_it.value_type},
    tagged_arg<input1_storage_t, cccl_type_info>{input1_it.value_type},
    tagged_arg<input2_storage_t, cccl_type_info>{input2_it.value_type});

  const auto inputs = cuda::std::array<cub::detail::iterator_info, 2>{
    transform::make_iterator_info(input1_it), transform::make_iterator_info(input2_it)};
  const auto output     = transform::make_iterator_info(output_it);
  const auto policy_sel = cub::detail::transform::policy_selector<2>{false, true, inputs, output};

  // TODO(bgruber): drop this if tuning policies become formattable
  std::stringstream policy_sel_str;
  policy_sel_str << transform::expected_jit_policy(policy_sel, cuda::compute_capability{cc_major, cc_minor});

  const auto policy_hub_expr = std::format(
    "cub::detail::transform::policy_selector_from_types<false, true, ::cuda::std::tuple<{0}, {1}>, {2}>",
    input1_iterator_name,
    input2_iterator_name,
    output_iterator_name);

  std::string final_src = std::format(
    R"XXX(
#include <cub/device/dispatch/tuning/tuning_transform.cuh>
#include <cub/device/dispatch/kernels/kernel_transform.cuh>
{0}
struct __align__({2}) input1_storage_t {{
  {1};
}};
struct __align__({4}) input2_storage_t {{
  {3};
}};
struct __align__({6}) output_storage_t {{
  {5};
}};
{7}
{8}
{9}
{10}
using device_transform_policy = {11};
using namespace cub;
using namespace cub::detail::transform;
static_assert(device_transform_policy()(detail::current_tuning_cc()) == {12}, "Host generated and JIT compiled policy mismatch");
)XXX",
    jit_template_header_contents, // 0
    make_storage_member(input1_it.value_type.size, input1_it.value_type.alignment), // 1
    input1_it.value_type.alignment, // 2
    make_storage_member(input2_it.value_type.size, input2_it.value_type.alignment), // 3
    input2_it.value_type.alignment, // 4
    make_storage_member(output_it.value_type.size, output_it.value_type.alignment), // 5
    output_it.value_type.alignment, // 6
    input1_iterator_src, // 7
    input2_iterator_src, // 8
    output_iterator_src, // 9
    op_src, // 10
    policy_hub_expr, // 11
    policy_sel_str.view()); // 12

#if false // CCCL_DEBUGGING_SWITCH
    fflush(stderr);
    printf("\nCODE4NVRTC BEGIN\n%sCODE4NVRTC END\n", final_src.c_str());
    fflush(stdout);
#endif

  std::string kernel_name =
    transform::get_kernel_name(input1_iterator_name, input2_iterator_name, output_iterator_name, op_name);
  std::string kernel_lowered_name;

  const std::string arch = std::format("-arch=sm_{0}{1}", cc_major, cc_minor);

  std::vector<const char*> args = {
    arch.c_str(),
    cub_path,
    thrust_path,
    libcudacxx_path,
    ctk_path,
    "-rdc=true",
    "-dlto",
    "-default-device",
    "-DCUB_DISABLE_CDP",
    "-std=c++20"};

  cccl::detail::extend_args_with_build_config(args, config);

  constexpr size_t num_lto_args   = 2;
  const char* lopts[num_lto_args] = {"-lto", arch.c_str()};

  // Collect all LTO-IRs to be linked (empty in kernel-only mode).
  nvrtc_linkable_list linkable_list;
  nvrtc_linkable_list_appender appender{linkable_list};

  appender.append_operation(op);
  appender.add_iterator_definition(input1_it);
  appender.add_iterator_definition(input2_it);
  appender.add_iterator_definition(output_it);

  // kernel-only mode: extract kernel LTOIR without linking the operator in.
  const bool kernel_only = is_custom_op(op);

  auto post_build =
    begin_linking_nvrtc_program(kernel_only ? 0 : num_lto_args, kernel_only ? nullptr : lopts)
      ->add_program(nvrtc_translation_unit{final_src.c_str(), name})
      ->add_expression({kernel_name})
      ->compile_program({args.data(), args.size()})
      ->get_name({kernel_name, kernel_lowered_name});

  struct free_deleter
  {
    void operator()(void* p) const
    {
      std::free(p);
    }
  };
  // avoid new and delete which requires the allocated and freed types to match
  static_assert(::cuda::is_trivially_copyable_v<decltype(policy_sel)>);
  std::unique_ptr<void, free_deleter> runtime_policy(std::malloc(sizeof(policy_sel)));
  if (!runtime_policy)
  {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  std::memcpy(runtime_policy.get(), &policy_sel, sizeof(policy_sel));
  auto cache_obj        = std::make_unique<transform::cache>();
  auto kernel_name_copy = std::unique_ptr<char[]>(duplicate_c_string(kernel_lowered_name));

  build_ptr->loaded_bytes_per_iteration = static_cast<int>((input1_it.value_type.size + input2_it.value_type.size));
  build_ptr->cc                         = cc_major * 10 + cc_minor;
  // Zero-init fields set by _load, not _compile.
  build_ptr->library          = nullptr;
  build_ptr->transform_kernel = nullptr;

  // All potentially-throwing operations come before any release() calls so that
  // unique_ptrs automatically clean up on exception.
  if (kernel_only)
  {
    auto [ltoir_size, ltoir_data] = post_build->get_program_ltoir();
    build_ptr->payload            = ltoir_data.release();
    build_ptr->payload_size       = ltoir_size;
    build_ptr->payload_kind       = CCCL_PAYLOAD_LTOIR;
  }
  else
  {
    nvrtc_link_result result = post_build->link_program()->add_link_list(linkable_list)->finalize_program();
    build_ptr->payload       = (void*) result.data.release();
    build_ptr->payload_size  = result.size;
    build_ptr->payload_kind  = CCCL_PAYLOAD_CUBIN;
  }

  build_ptr->cache                         = cache_obj.release();
  build_ptr->transform_kernel_lowered_name = kernel_name_copy.release();
  build_ptr->runtime_policy                = runtime_policy.release();
  build_ptr->runtime_policy_size           = sizeof(policy_sel);

  return CUDA_SUCCESS;
}
catch (const std::exception& exc)
{
  fflush(stderr);
  printf("\nEXCEPTION in cccl_device_binary_transform_compile(): %s\n", exc.what());
  fflush(stdout);
  return CUDA_ERROR_UNKNOWN;
}

CUresult cccl_device_binary_transform_build_ex(
  cccl_device_transform_build_result_t* build_ptr,
  cccl_iterator_t input1_it,
  cccl_iterator_t input2_it,
  cccl_iterator_t output_it,
  cccl_op_t op,
  int cc_major,
  int cc_minor,
  const char* cub_path,
  const char* thrust_path,
  const char* libcudacxx_path,
  const char* ctk_path,
  const cccl_build_config* config)
{
  CUresult r = cccl_device_binary_transform_compile(
    build_ptr,
    input1_it,
    input2_it,
    output_it,
    op,
    cc_major,
    cc_minor,
    cub_path,
    thrust_path,
    libcudacxx_path,
    ctk_path,
    config);
  if (r != CUDA_SUCCESS)
  {
    return r;
  }
  CUresult load_r = cccl_device_transform_load(build_ptr);
  if (load_r != CUDA_SUCCESS)
  {
    cccl_device_transform_cleanup(build_ptr);
  }
  return load_r;
}

CUresult cccl_device_binary_transform(
  cccl_device_transform_build_result_t build,
  cccl_iterator_t d_in1,
  cccl_iterator_t d_in2,
  cccl_iterator_t d_out,
  uint64_t num_items,
  cccl_op_t op,
  CUstream stream)
{
  bool pushed    = false;
  CUresult error = CUDA_SUCCESS;
  try
  {
    pushed = try_push_context();

    CUdevice cu_device;
    check(cuCtxGetDevice(&cu_device));

    error = static_cast<CUresult>(transform::cdt::dispatch<transform::cdt::requires_stable_address::no>(
      ::cuda::std::make_tuple<indirect_iterator_t, indirect_iterator_t>(d_in1, d_in2),
      indirect_iterator_t{d_out},
      static_cast<OffsetT>(num_items),
      ::cuda::always_true{},
      indirect_arg_t{op},
      stream,
      *static_cast<cub::detail::transform::policy_selector<2>*>(build.runtime_policy),
      transform::transform_kernel_source<2>{
        build, {transform::make_iterator_info(d_in1), transform::make_iterator_info(d_in2)}},
      cub::detail::CudaDriverLauncherFactory{cu_device, build.cc}));
  }
  catch (const std::exception& exc)
  {
    fflush(stderr);
    printf("\nEXCEPTION in cccl_device_binary_transform(): %s\n", exc.what());
    fflush(stdout);
    error = CUDA_ERROR_UNKNOWN;
  }
  if (pushed)
  {
    CUcontext cu_context;
    cuCtxPopCurrent(&cu_context);
  }
  return error;
}

CUresult cccl_device_unary_transform_build(
  cccl_device_transform_build_result_t* build_ptr,
  cccl_iterator_t d_in,
  cccl_iterator_t d_out,
  cccl_op_t op,
  int cc_major,
  int cc_minor,
  const char* cub_path,
  const char* thrust_path,
  const char* libcudacxx_path,
  const char* ctk_path)
{
  return cccl_device_unary_transform_build_ex(
    build_ptr, d_in, d_out, op, cc_major, cc_minor, cub_path, thrust_path, libcudacxx_path, ctk_path, nullptr);
}

CUresult cccl_device_binary_transform_build(
  cccl_device_transform_build_result_t* build_ptr,
  cccl_iterator_t d_in1,
  cccl_iterator_t d_in2,
  cccl_iterator_t d_out,
  cccl_op_t op,
  int cc_major,
  int cc_minor,
  const char* cub_path,
  const char* thrust_path,
  const char* libcudacxx_path,
  const char* ctk_path)
{
  return cccl_device_binary_transform_build_ex(
    build_ptr, d_in1, d_in2, d_out, op, cc_major, cc_minor, cub_path, thrust_path, libcudacxx_path, ctk_path, nullptr);
}

CUresult cccl_device_transform_cleanup(cccl_device_transform_build_result_t* build_ptr)

try
{
  if (build_ptr == nullptr)
  {
    return CUDA_ERROR_INVALID_VALUE;
  }
  using namespace cub::detail::transform;
  std::unique_ptr<char[]> payload(static_cast<char*>(build_ptr->payload));
  std::free(build_ptr->runtime_policy);
  std::unique_ptr<char[]> kernel_name(build_ptr->transform_kernel_lowered_name);
  std::unique_ptr<transform::cache> cache(static_cast<transform::cache*>(build_ptr->cache));
  if (build_ptr->library != nullptr)
  {
    check(cuLibraryUnload(build_ptr->library));
  }

  return CUDA_SUCCESS;
}
catch (const std::exception& exc)
{
  fflush(stderr);
  printf("\nEXCEPTION in cccl_device_transform_cleanup(): %s\n", exc.what());
  fflush(stdout);

  return CUDA_ERROR_UNKNOWN;
}

CUresult cccl_device_transform_link_ltoir(
  cccl_device_transform_build_result_t* build_ptr,
  const void** input_blobs,
  const size_t* input_sizes,
  size_t num_inputs)
try
{
  if (build_ptr == nullptr || build_ptr->payload == nullptr || build_ptr->payload_size == 0
      || build_ptr->payload_kind != CCCL_PAYLOAD_LTOIR)
  {
    return CUDA_ERROR_INVALID_VALUE;
  }
  const int cc_major = build_ptr->cc / 10;
  const int cc_minor = build_ptr->cc % 10;
  std::vector<const void*> all_blobs;
  std::vector<size_t> all_sizes;
  all_blobs.push_back(build_ptr->payload);
  all_sizes.push_back(build_ptr->payload_size);
  if (num_inputs > 0 && (input_blobs == nullptr || input_sizes == nullptr))
  {
    return CUDA_ERROR_INVALID_VALUE;
  }
  for (size_t i = 0; i < num_inputs; ++i)
  {
    if (input_blobs[i] == nullptr || input_sizes[i] == 0)
    {
      return CUDA_ERROR_INVALID_VALUE;
    }
    all_blobs.push_back(input_blobs[i]);
    all_sizes.push_back(input_sizes[i]);
  }
  auto [cubin, cubin_size] = nvjitlink_link(all_blobs.data(), all_sizes.data(), all_blobs.size(), cc_major, cc_minor);
  delete[] static_cast<char*>(build_ptr->payload);
  build_ptr->payload      = nullptr;
  build_ptr->payload_size = 0;
  build_ptr->payload_kind = CCCL_PAYLOAD_LTOIR;
  build_ptr->payload      = (void*) cubin.release();
  build_ptr->payload_size = cubin_size;
  build_ptr->payload_kind = CCCL_PAYLOAD_CUBIN;
  return CUDA_SUCCESS;
}
catch (const std::exception& exc)
{
  printf("\nEXCEPTION in cccl_device_transform_link_ltoir(): %s\n", exc.what());
  return CUDA_ERROR_UNKNOWN;
}

CUresult
cccl_device_transform_serialize(const cccl_device_transform_build_result_t* build_ptr, void** out_buf, size_t* out_size)
try
{
  if (build_ptr == nullptr || out_buf == nullptr || out_size == nullptr)
  {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (build_ptr->payload == nullptr || build_ptr->payload_size == 0 || build_ptr->runtime_policy == nullptr
      || build_ptr->runtime_policy_size == 0)
  {
    *out_buf  = nullptr;
    *out_size = 0;
    return CUDA_ERROR_INVALID_VALUE;
  }
  {
    static constexpr size_t kPolicy1Size = sizeof(cub::detail::transform::policy_selector<1>);
    static constexpr size_t kPolicy2Size = sizeof(cub::detail::transform::policy_selector<2>);
    if (build_ptr->runtime_policy_size != kPolicy1Size && build_ptr->runtime_policy_size != kPolicy2Size)
    {
      *out_buf  = nullptr;
      *out_size = 0;
      return CUDA_ERROR_INVALID_VALUE;
    }
  }

  *out_buf  = nullptr;
  *out_size = 0;

  using namespace cccl::serialization;
  buffer_writer w;
  write_header(w, CCCL_SERIALIZATION_ALGO_TRANSFORM, build_ptr->payload_kind, build_ptr->cc);
  w.write_pod<int32_t>(build_ptr->loaded_bytes_per_iteration);
  w.write_blob(build_ptr->payload, build_ptr->payload_size);
  w.write_blob(build_ptr->runtime_policy, build_ptr->runtime_policy_size);
  w.write_cstring(build_ptr->transform_kernel_lowered_name);
  w.release(out_buf, out_size);
  return CUDA_SUCCESS;
}
catch (const std::exception& exc)
{
  fflush(stderr);
  printf("\nEXCEPTION in cccl_device_transform_serialize(): %s\n", exc.what());
  fflush(stdout);
  return CUDA_ERROR_UNKNOWN;
}

CUresult cccl_device_transform_deserialize(cccl_device_transform_build_result_t* build_ptr, const void* buf, size_t size)
try
{
  if (build_ptr == nullptr || buf == nullptr || size == 0)
  {
    return CUDA_ERROR_INVALID_VALUE;
  }

  using namespace cccl::serialization;
  buffer_reader r{buf, size};
  const auto h = read_and_validate_header(r, CCCL_SERIALIZATION_ALGO_TRANSFORM);

  const int32_t loaded_bpi = r.read_pod<int32_t>();

  std::unique_ptr<char[]> payload_owner;
  size_t payload_size = 0;
  {
    void* p = nullptr;
    r.read_blob_new(&p, &payload_size);
    payload_owner.reset(static_cast<char*>(p));
  }
  if (payload_size == 0)
  {
    throw std::runtime_error("serialization blob: empty payload");
  }

  // transform's runtime_policy is heap-allocated with malloc/free (not new/delete)
  // because cleanup uses std::free. Match that allocator here.
  struct free_deleter
  {
    void operator()(void* p) const
    {
      std::free(p);
    }
  };
  const uint64_t policy_size = r.read_pod<uint64_t>();
  if (policy_size == 0 || policy_size > r.remaining())
  {
    throw std::runtime_error("serialization blob: invalid transform policy size");
  }
  {
    static constexpr uint64_t kPolicy1Size = sizeof(cub::detail::transform::policy_selector<1>);
    static constexpr uint64_t kPolicy2Size = sizeof(cub::detail::transform::policy_selector<2>);
    if (policy_size != kPolicy1Size && policy_size != kPolicy2Size)
    {
      throw std::runtime_error(std::format("serialization blob: unrecognized transform policy size ({})", policy_size));
    }
  }
  std::unique_ptr<void, free_deleter> policy(std::malloc(static_cast<size_t>(policy_size)));
  if (!policy)
  {
    throw std::bad_alloc{};
  }
  r.read_bytes(policy.get(), static_cast<size_t>(policy_size));

  std::unique_ptr<char[]> n_kernel{r.read_cstring_dup()};

  // The launch-config cache is runtime-only state and is not serialized; give
  // the deserialized build a fresh one so it caches configs like a compiled
  // build (the cache itself is thread-safe). cleanup deletes it.
  auto cache_obj = std::make_unique<transform::cache>();

  cccl_device_transform_build_result_t result{};
  result.cc                            = static_cast<int>(h.cc);
  result.payload_kind                  = static_cast<cccl_payload_kind_t>(h.payload_kind);
  result.loaded_bytes_per_iteration    = loaded_bpi;
  result.payload                       = payload_owner.release();
  result.payload_size                  = payload_size;
  result.runtime_policy                = policy.release();
  result.runtime_policy_size           = static_cast<size_t>(policy_size);
  result.transform_kernel_lowered_name = n_kernel.release();
  result.cache                         = cache_obj.release();
  *build_ptr                           = result;
  return CUDA_SUCCESS;
}
catch (const std::exception& exc)
{
  fflush(stderr);
  printf("\nEXCEPTION in cccl_device_transform_deserialize(): %s\n", exc.what());
  fflush(stdout);
  return CUDA_ERROR_UNKNOWN;
}
