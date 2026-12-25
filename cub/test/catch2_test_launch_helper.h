// SPDX-FileCopyrightText: Copyright (c) 2011-2023, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

#pragma once

#include <cub/detail/detect_cuda_runtime.cuh>

#include <cuda/__functional/call_or.h>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/launch> // IWYU pragma: keep
#include <cuda/memory_resource>
#include <cuda/std/execution>
#include <cuda/std/span>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>
#include <cuda/stream>
#include <cuda/utility>

#include <cstddef>
#include <cstdint>

#include <cuda_runtime_api.h>
#include <stream_registry_factory.h>

#include <c2h/buffer_utils.cuh>
#include <c2h/catch2_test_helper.h>
#include <c2h/catch2_test_macros.h>
#include <c2h/checked_memory_resource.cuh>
#include <c2h/device_and_stream.h>
#include <catch2_test_memory_resources.h>

//! @file
//! This file contains utilities for device-scope API tests of both conventional two-phase APIs and single-phase
//! environment-based APIs (using the wrapper macros suffixed with `_ENV`). See the "Launch wrappers" section of
//! docs/cub/developer/test_overview.rst for usage.

#ifndef TEST_LAUNCH
#  error Test file should contain %PARAM% TEST_LAUNCH lid 0:1:2
#endif

#define DECLARE_INVOCABLE(API, WRAPPED_API_NAME, TMPL_HEAD_OPT, TMPL_ARGS_OPT)                        \
  TMPL_HEAD_OPT                                                                                       \
  struct WRAPPED_API_NAME##_invocable_t                                                               \
  {                                                                                                   \
    template <class... Ts>                                                                            \
    CUB_RUNTIME_FUNCTION auto                                                                         \
    operator()(cuda::std::uint8_t* d_temp_storage, std::size_t& temp_storage_bytes, Ts... args) const \
      -> decltype(API TMPL_ARGS_OPT(d_temp_storage, temp_storage_bytes, args...))                     \
    {                                                                                                 \
      return API TMPL_ARGS_OPT(d_temp_storage, temp_storage_bytes, args...);                          \
    }                                                                                                 \
  }

#define DECLARE_LAUNCH_WRAPPER(API, WRAPPED_API_NAME)                            \
  DECLARE_INVOCABLE(API, WRAPPED_API_NAME, , );                                  \
  [[maybe_unused]] inline constexpr struct WRAPPED_API_NAME##_t                  \
  {                                                                              \
    template <class... As>                                                       \
    void operator()(As&&... args) const                                          \
    {                                                                            \
      launch(WRAPPED_API_NAME##_invocable_t{}, cuda::std::forward<As>(args)...); \
    }                                                                            \
  } WRAPPED_API_NAME

#define ESCAPE_LIST(...) __VA_ARGS__

// TODO(bgruber): make the following macro also produce a global instance of a functor, but to pass the template
// arguments, we need variable templates from C++14.
#define DECLARE_TMPL_LAUNCH_WRAPPER(API, WRAPPED_API_NAME, TMPL_PARAMS, TMPL_ARGS)                         \
  DECLARE_INVOCABLE(API, WRAPPED_API_NAME, ESCAPE_LIST(template <TMPL_PARAMS>), ESCAPE_LIST(<TMPL_ARGS>)); \
  template <TMPL_PARAMS, class... As>                                                                      \
  static void WRAPPED_API_NAME(As&&... args)                                                               \
  {                                                                                                        \
    launch(WRAPPED_API_NAME##_invocable_t<TMPL_ARGS>{}, cuda::std::forward<As>(args)...);                  \
  }

namespace launch_helper_detail
{
// Own a fallback stream only when the environment does not supply a stream property.
template <class Env>
[[nodiscard]] cuda::stream make_fallback_stream()
{
  if constexpr (cuda::std::execution::__queryable_with<Env, cuda::get_stream_t>)
  {
    return cuda::stream{cuda::no_init};
  }
  else
  {
    return c2h::make_current_device_stream();
  }
}

template <class StreamOrEnv>
[[nodiscard]] auto override_stream(const StreamOrEnv& stream_or_env, cuda::stream_ref stream)
{
  if constexpr (cuda::std::is_same_v<StreamOrEnv, cudaStream_t>)
  {
    return stream.get();
  }
  else
  {
    return cuda::std::execution::env{stream, stream_or_env};
  }
}

// Defined alongside each launch implementation below.
template <class ActionT, class... Args>
constexpr bool needs_streamless_environment_override();

template <class InvokeT, class EnvT, class... Args>
decltype(auto) invoke_with_launch_environment(
  cuda::stream_ref api_stream, cuda::stream_ref host_stream, InvokeT&& invoke, const EnvT& env, Args&... args);

template <class InvokeT, class TupleT>
decltype(auto) apply_without_stream(cuda::stream_ref api_stream, InvokeT&& invoke, TupleT& args);

// Keep the original arguments by reference until the launch implementation invokes the API.
template <class ActionT, class... Args>
class launch_arguments
{
  static constexpr bool has_stream_or_env = [] {
    if constexpr (sizeof...(Args) == 0)
    {
      return false;
    }
    else
    {
      using last_arg_t = cuda::std::tuple_element_t<sizeof...(Args) - 1, cuda::std::tuple<Args...>>;
      // Keep the trait out of if constexpr for MSVC 19.29.
      constexpr bool has_stream = cuda::std::is_invocable_v<cuda::get_stream_t, last_arg_t&>;
      return has_stream || needs_streamless_environment_override<ActionT, Args...>();
    }
  }();

  cuda::std::tuple<Args&...> args;

  template <class InvokeT, cuda::std::size_t... Is>
  decltype(auto)
  apply_with_stream_or_env(cuda::stream_ref api_stream, InvokeT&& invoke, cuda::std::index_sequence<Is...>) const
  {
    const auto& stream_or_env     = cuda::std::get<sizeof...(Is)>(args);
    using stream_or_env_t         = cuda::std::remove_cvref_t<decltype(stream_or_env)>;
    constexpr bool is_environment = !cuda::std::is_invocable_v<cuda::get_stream_t, const stream_or_env_t&>
                                 || cuda::__has_query_get_stream<stream_or_env_t>;
    if constexpr (is_environment)
    {
      return invoke_with_launch_environment(
        api_stream, stream(), cuda::std::forward<InvokeT>(invoke), stream_or_env, cuda::std::get<Is>(args)...);
    }
    else
    {
      // Traditional APIs and custom invocables may require a raw handle.
      return invoke(cuda::std::get<Is>(args)..., api_stream.get());
    }
  }

public:
  explicit launch_arguments(Args&... args)
      : args(args...)
  {}

  [[nodiscard]] cuda::stream_ref stream() const
  {
    if constexpr (has_stream_or_env)
    {
      return cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), cuda::std::get<sizeof...(Args) - 1>(args));
    }
    else
    {
      return c2h::default_stream_ref();
    }
  }

  template <class InvokeT>
  decltype(auto) apply(cuda::stream_ref api_stream, InvokeT&& invoke) const
  {
    if constexpr (has_stream_or_env)
    {
      return apply_with_stream_or_env(
        api_stream, cuda::std::forward<InvokeT>(invoke), cuda::std::make_index_sequence<sizeof...(Args) - 1>{});
    }
    else
    {
      // Forward arguments unchanged for host/device launches; append the capture stream for graph launches.
      return apply_without_stream(api_stream, cuda::std::forward<InvokeT>(invoke), args);
    }
  }
};

#if TEST_LAUNCH == 2

template <class ActionT, class... Args>
constexpr bool needs_streamless_environment_override()
{
  // An API that cannot accept an appended stream already has a trailing environment.
  return !cuda::std::is_invocable_v<ActionT&, cuda::std::uint8_t*, std::size_t&, Args..., cudaStream_t>;
}

template <class InvokeT, class EnvT, class... Args>
decltype(auto) invoke_with_launch_environment(
  cuda::stream_ref api_stream, cuda::stream_ref host_stream, InvokeT&& invoke, const EnvT& env, Args&... args)
{
  if (api_stream != host_stream)
  {
    return invoke(args..., override_stream(env, api_stream));
  }
  return invoke(args..., env);
}

template <class InvokeT, class TupleT>
decltype(auto) apply_without_stream(cuda::stream_ref api_stream, InvokeT&& invoke, TupleT& args_tuple)
{
  return cuda::std::apply(
    [&](auto&... args) {
      return invoke(args..., api_stream.get());
    },
    args_tuple);
}

// Executes the captured graph on stream, waits for completion, and destroys both graph handles.
inline void execute_and_destroy_graph(cudaGraph_t graph, cuda::stream_ref stream)
{
  cudaGraphExec_t exec{};
  REQUIRE(cudaSuccess == cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  REQUIRE(cudaSuccess == cudaGraphLaunch(exec, stream.get()));
  stream.sync();
  REQUIRE(cudaSuccess == cudaGraphExecDestroy(exec));
  REQUIRE(cudaSuccess == cudaGraphDestroy(graph));
}

template <class ActionT, class... Args>
void launch_impl(ActionT action, Args&&... args)
{
  const launch_arguments<ActionT, Args...> arguments{args...};
  const auto stream = arguments.stream();

  cuda::stream owning_capture_stream{cuda::no_init};
  auto capture_stream = stream;
  if (c2h::detail::is_default_stream(stream))
  {
    owning_capture_stream = c2h::make_current_device_stream();
    capture_stream        = owning_capture_stream;
  }

  const auto invoke = [&](cuda::std::uint8_t* temp_storage, std::size_t& temp_storage_bytes) {
    return arguments.apply(capture_stream, [&](const auto&... api_args) {
      return action(temp_storage, temp_storage_bytes, api_args...);
    });
  };

  std::size_t temp_storage_bytes{};
  cudaError_t error = invoke(nullptr, temp_storage_bytes);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == error);

  auto temp_storage = c2h::make_device_buffer<cuda::std::uint8_t>(capture_stream, temp_storage_bytes, cuda::no_init);

  cudaGraph_t graph{};
  REQUIRE(cudaSuccess == cudaStreamBeginCapture(capture_stream.get(), cudaStreamCaptureModeGlobal));
  error = invoke(temp_storage.data(), temp_storage_bytes);
  REQUIRE(cudaSuccess == cudaStreamEndCapture(capture_stream.get(), &graph));
  REQUIRE(cudaSuccess == error);

  // Launch on the requested stream, preserving ordering with the caller's preparation.
  execute_and_destroy_graph(graph, stream);
}

#elif TEST_LAUNCH == 1

template <class ActionT, class... Args>
constexpr bool needs_streamless_environment_override()
{
  return false;
}

template <class InvokeT, class EnvT, class... Args>
decltype(auto) invoke_with_launch_environment(
  cuda::stream_ref api_stream, cuda::stream_ref /* host_stream */, InvokeT&& invoke, const EnvT& env, Args&... args)
{
  return invoke(args..., override_stream(env, api_stream));
}

template <class InvokeT, class TupleT>
decltype(auto) apply_without_stream(cuda::stream_ref /* api_stream */, InvokeT&& invoke, TupleT& args)
{
  return cuda::std::apply(cuda::std::forward<InvokeT>(invoke), args);
}

inline void check_device_launch_completion(cuda::stream_ref stream, const cuda::device_buffer<cudaError_t>& d_error)
{
  REQUIRE(cudaSuccess == c2h::read_single(stream, d_error));
}

template <class ActionT, class... Args>
__global__ void device_side_api_launch_kernel(
  cuda::std::uint8_t* d_temp_storage,
  std::size_t* temp_storage_bytes, // NOLINT(readability-non-const-parameter)
  cudaError_t* d_error,
  ActionT action,
  Args... args)
{
  *d_error = action(d_temp_storage, *temp_storage_bytes, args...);
}

template <class ActionT, class... Args>
void launch_impl(ActionT action, Args&&... args)
{
  const launch_arguments<ActionT, Args...> arguments{args...};
  const auto stream         = arguments.stream();
  const auto device         = c2h::current_device();
  auto d_error              = c2h::make_device_buffer<cudaError_t>(stream, device, 1, cudaErrorInvalidValue);
  auto d_temp_storage_bytes = c2h::make_device_buffer<cuda::std::size_t>(stream, device, 1, cuda::no_init);

  const auto config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<1>());

  // Launch the parent on the requested stream to preserve preparation ordering.
  // The device-side API receives its own default stream.
  const auto invoke = [&](cuda::std::uint8_t* temp_storage) {
    arguments.apply(cuda::stream_ref{cudaStream_t{}}, [&](const auto&... api_args) {
      cuda::launch(
        stream,
        config,
        device_side_api_launch_kernel<ActionT, cuda::std::decay_t<decltype(api_args)>...>,
        temp_storage,
        d_temp_storage_bytes.data(),
        d_error.data(),
        action,
        api_args...);
    });
    check_device_launch_completion(stream, d_error);
  };

  invoke(nullptr);
  const auto temp_storage_bytes = c2h::read_single(stream, d_temp_storage_bytes);
  auto temp_storage = c2h::make_device_buffer<cuda::std::uint8_t>(stream, device, temp_storage_bytes, cuda::no_init);
  invoke(temp_storage.data());
}

#elif TEST_LAUNCH == 0

template <class ActionT, class... Args>
constexpr bool needs_streamless_environment_override()
{
  return false;
}

template <class InvokeT, class EnvT, class... Args>
decltype(auto) invoke_with_launch_environment(
  cuda::stream_ref /* api_stream */,
  cuda::stream_ref /* host_stream */,
  InvokeT&& invoke,
  const EnvT& env,
  Args&... args)
{
  return invoke(args..., env);
}

template <class InvokeT, class TupleT>
decltype(auto) apply_without_stream(cuda::stream_ref /* api_stream */, InvokeT&& invoke, TupleT& args)
{
  return cuda::std::apply(cuda::std::forward<InvokeT>(invoke), args);
}

template <class ActionT, class... Args>
void launch_impl(ActionT action, Args&&... args)
{
  const launch_arguments<ActionT, Args...> arguments{args...};
  const auto stream = arguments.stream();

  const auto invoke = [&](cuda::std::uint8_t* temp_storage, std::size_t& temp_storage_bytes) {
    return arguments.apply(stream, [&](const auto&... api_args) {
      return action(temp_storage, temp_storage_bytes, api_args...);
    });
  };

  std::size_t temp_storage_bytes{};
  cudaError_t error = invoke(nullptr, temp_storage_bytes);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == error);
  REQUIRE(temp_storage_bytes > 0); // required by API contract

  // randomly offset the temporary storage address by one byte
  const int offset  = GENERATE(take(1, random(0, 1)));
  auto temp_storage = c2h::make_device_buffer<cuda::std::uint8_t>(
    stream, c2h::current_device(), temp_storage_bytes + offset, cuda::no_init);

  error = invoke(temp_storage.data() + offset, temp_storage_bytes);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  stream.sync();
  REQUIRE(cudaSuccess == error);
}

#else
#  error "Unsupported TEST_LAUNCH value. Supported values are 0, 1, or 2"
#endif
} // namespace launch_helper_detail

template <class ActionT, class... Args>
void launch(ActionT action, Args&&... args)
{
  launch_helper_detail::launch_impl(action, cuda::std::forward<Args>(args)...);
}

struct get_expected_allocation_size_t : cuda::std::execution::__basic_query<get_expected_allocation_size_t>
{};

[[nodiscard]] inline _CCCL_API cuda::std::execution::prop<get_expected_allocation_size_t, size_t>
expected_allocation_size(size_t expected)
{
  return cuda::std::execution::prop{get_expected_allocation_size_t{}, expected};
}

template <size_t... Is, class TplT, class EnvT>
[[nodiscard]] auto replace_back(cuda::std::index_sequence<Is...>, TplT tpl, const EnvT& env)
{
  return cuda::std::make_tuple(cuda::std::get<Is>(tpl)..., env);
}

#define DECLARE_INVOCABLE_ENV(API, WRAPPED_API_NAME, TMPL_HEAD_OPT, TMPL_ARGS_OPT) \
  TMPL_HEAD_OPT                                                                    \
  struct WRAPPED_API_NAME##_invocable_t                                            \
  {                                                                                \
    template <class... Ts>                                                         \
    CUB_RUNTIME_FUNCTION cudaError_t operator()(Ts... args) const                  \
    {                                                                              \
      return API TMPL_ARGS_OPT(args...);                                           \
    }                                                                              \
  }

#define DECLARE_LAUNCH_WRAPPER_ENV(API, WRAPPED_API_NAME)       \
  DECLARE_INVOCABLE_ENV(API, WRAPPED_API_NAME, , );             \
  [[maybe_unused]] inline constexpr struct WRAPPED_API_NAME##_t \
  {                                                             \
    template <class... As>                                      \
    void operator()(As... args) const                           \
    {                                                           \
      launch_env(WRAPPED_API_NAME##_invocable_t{}, args...);    \
    }                                                           \
  } WRAPPED_API_NAME

// TODO(bgruber): make the following macro also produce a global instance of a functor, but to pass the template
// arguments, we need variable templates from C++14.
#define DECLARE_TMPL_LAUNCH_WRAPPER_ENV(API, WRAPPED_API_NAME, TMPL_PARAMS, TMPL_ARGS)                         \
  DECLARE_INVOCABLE_ENV(API, WRAPPED_API_NAME, ESCAPE_LIST(template <TMPL_PARAMS>), ESCAPE_LIST(<TMPL_ARGS>)); \
  template <TMPL_PARAMS, class... As>                                                                          \
  static void WRAPPED_API_NAME(As... args)                                                                     \
  {                                                                                                            \
    launch_env(WRAPPED_API_NAME##_invocable_t<TMPL_ARGS>{}, args...);                                          \
  }

#if TEST_LAUNCH == 2

template <class ActionT, class... Args>
void launch_env(ActionT action, Args... args)
{
  check_uses_stream_registry_factory<ActionT>();

  // Environment is always last
  constexpr size_t env_idx = sizeof...(Args) - 1;

  // Extract environment from the argument list
  using tpl_t = cuda::std::tuple<Args...>;
  using env_t = cuda::std::tuple_element_t<env_idx, tpl_t>;
  tpl_t tuple(args...);
  const env_t env = cuda::std::get<env_idx>(tuple);

  // Keep a capture stream alive when the environment does not provide one.
  [[maybe_unused]] const auto owning_stream = launch_helper_detail::make_fallback_stream<env_t>();
  cuda::stream_ref stream{cudaStream_t{}};

  if constexpr (cuda::std::execution::__queryable_with<env_t, cuda::get_stream_t>)
  {
    // Retrieve stream from the environment if present
    stream = cuda::get_stream(env);
  }
  else
  {
    stream = owning_stream;
  }

  // cuda graphs do not support default stream
  REQUIRE(!c2h::detail::is_default_stream(stream));

  size_t bytes_allocated{};
  size_t bytes_deallocated{};

  static_assert(!cuda::std::execution::__queryable_with<env_t, cuda::mr::get_memory_resource_t>,
                "Don't specify memory resource for launch tests.");
  auto mr         = device_memory_resource{stream.get(), &bytes_allocated, &bytes_deallocated};
  auto mr_env     = cuda::std::execution::prop{cuda::mr::get_memory_resource_t{}, mr};
  auto stream_env = cuda::std::execution::prop{cuda::get_stream_t{}, stream};
  auto fixed_env  = cuda::std::execution::env{mr_env, stream_env, env};

  auto fixed_args = replace_back(cuda::std::make_index_sequence<env_idx>{}, tuple, fixed_env);

  cudaGraph_t graph{};
  REQUIRE(cudaSuccess == cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeGlobal));

  cuda::std::apply(
    [stream, action](auto... inner_args) {
      // Make sure specified stream is used
      const stream_scope scope(stream.get());
      const cudaError_t error = action(inner_args...);
      REQUIRE(cudaSuccess == error);
    },
    fixed_args);

  REQUIRE(cudaSuccess == cudaStreamEndCapture(stream.get(), &graph));

  launch_helper_detail::execute_and_destroy_graph(graph, stream);

  // Make sure there are no memory leaks
  REQUIRE(bytes_deallocated == bytes_allocated);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  if constexpr (cuda::std::execution::__queryable_with<env_t, get_expected_allocation_size_t>)
  {
    const size_t expected_bytes_allocated = fixed_env.query(get_expected_allocation_size_t{});
    REQUIRE(expected_bytes_allocated == bytes_allocated);
  }
}

#elif TEST_LAUNCH == 1

template <class ActionT, class... Args>
__global__ void device_side_api_launch_kernel_env(cudaError_t* d_error, ActionT action, Args... args)
{
  *d_error = action(args...);
}

template <class ActionT, class... Args>
void launch_env(ActionT action, Args... args)
{
  check_uses_stream_registry_factory<ActionT>();

  // Environment is always last
  constexpr size_t env_idx = sizeof...(Args) - 1;

  // Extract environment from the argument list
  using tpl_t = cuda::std::tuple<Args...>;
  using env_t = cuda::std::tuple_element_t<env_idx, tpl_t>;
  tpl_t tuple(args...);
  const env_t env = cuda::std::get<env_idx>(tuple);

  static_assert(cuda::std::execution::__queryable_with<env_t, get_expected_allocation_size_t>,
                "Unit tests using env launch wrappers (declared with DECLARE_LAUNCH_WRAPPER_ENV) must pass "
                "expected_allocation_size as property in their env");

  const size_t expected_bytes_allocated = env.query(get_expected_allocation_size_t{});

  const auto stream = cuda::__call_or(cuda::get_stream, c2h::default_stream_ref(), env);

  auto d_error        = c2h::make_device_buffer<cudaError_t>(stream, 1, cudaErrorInvalidValue);
  auto d_temp_storage = c2h::make_device_buffer<cuda::std::uint8_t>(stream, expected_bytes_allocated, cuda::no_init);

  auto d_allocated   = c2h::make_device_buffer<cuda::std::size_t>(stream, 1, std::size_t{0});
  auto d_deallocated = c2h::make_device_buffer<cuda::std::size_t>(stream, 1, std::size_t{0});

  auto* const d_error_ptr       = d_error.data();
  auto* const d_allocated_ptr   = d_allocated.data();
  auto* const d_deallocated_ptr = d_deallocated.data();

  // Host-side stream is unusable in device code, force it to be 0
  auto stream_env = cuda::std::execution::prop{cuda::get_stream_t{}, cuda::stream_ref{cudaStream_t{}}};

  static_assert(!cuda::std::execution::__queryable_with<env_t, cuda::mr::get_memory_resource_t>,
                "Don't specify memory resource for launch tests.");
  auto mr        = device_side_memory_resource{d_temp_storage.data(), d_allocated_ptr, d_deallocated_ptr};
  auto mr_env    = cuda::std::execution::prop{cuda::mr::get_memory_resource_t{}, mr};
  auto fixed_env = cuda::std::execution::env{mr_env, stream_env, env};

  auto fixed_args = replace_back(cuda::std::make_index_sequence<env_idx>{}, tuple, fixed_env);

  const auto config = cuda::make_config(cuda::grid_dims<1>(), cuda::block_dims<1>());

  cuda::std::apply(
    [&](auto... inner_args) {
      cuda::launch(
        stream,
        config,
        device_side_api_launch_kernel_env<ActionT, decltype(inner_args)...>,
        d_error_ptr,
        action,
        inner_args...);
      launch_helper_detail::check_device_launch_completion(stream, d_error);
    },
    fixed_args);

  const auto allocated   = c2h::read_single(stream, d_allocated);
  const auto deallocated = c2h::read_single(stream, d_deallocated);
  REQUIRE(allocated == expected_bytes_allocated);
  REQUIRE(allocated == deallocated);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());
}

#else // TEST_LAUNCH == 0

template <class ActionT, class... Args>
void launch_env(ActionT action, Args... args)
{
  check_uses_stream_registry_factory<ActionT>();

  // Environment is always last
  constexpr size_t env_idx = sizeof...(Args) - 1;

  // Extract environment from the argument list
  using tpl_t = cuda::std::tuple<Args...>;
  using env_t = cuda::std::tuple_element_t<env_idx, tpl_t>;
  tpl_t tuple(args...);
  const env_t env = cuda::std::get<env_idx>(tuple);

  // Keep a fallback stream alive when the environment does not provide one.
  [[maybe_unused]] const auto owning_stream = launch_helper_detail::make_fallback_stream<env_t>();
  cudaStream_t stream{nullptr};

  if constexpr (cuda::std::execution::__queryable_with<env_t, cuda::get_stream_t>)
  {
    // Retrieve stream from the environment if present
    stream = cuda::get_stream(env).get();
  }
  else
  {
    stream = owning_stream.get();
  }

  size_t bytes_allocated{};
  size_t bytes_deallocated{};

  static_assert(!cuda::std::execution::__queryable_with<env_t, cuda::mr::get_memory_resource_t>,
                "Don't specify memory resource for launch tests.");

  {
    auto mr         = throwing_memory_resource{};
    auto mr_env     = cuda::std::execution::prop{cuda::mr::get_memory_resource_t{}, mr};
    auto fixed_env  = cuda::std::execution::env{mr_env, env};
    auto fixed_args = replace_back(cuda::std::make_index_sequence<env_idx>{}, tuple, fixed_env);

    cuda::std::apply(
      [action](auto... inner_args) {
        // throwing_memory_resource throws an arbitrary exception (const char*) that temporary_storage maps to
        // cudaErrorUnknown.
        REQUIRE(cudaErrorUnknown == action(inner_args...));
      },
      fixed_args);
  }

  auto mr         = device_memory_resource{stream, &bytes_allocated, &bytes_deallocated};
  auto mr_env     = cuda::std::execution::prop{cuda::mr::get_memory_resource_t{}, mr};
  auto stream_env = cuda::std::execution::prop{cuda::get_stream_t{}, cuda::stream_ref{stream}};
  auto fixed_env  = cuda::std::execution::env{mr_env, stream_env, env};

  auto fixed_args = replace_back(cuda::std::make_index_sequence<env_idx>{}, tuple, fixed_env);
  auto kernels    = cuda::std::execution::__query_or(env, get_allowed_kernels_t{}, cuda::std::span<void*>{});

  cuda::std::apply(
    [stream, kernels, action](auto... inner_args) {
      // Make sure specified stream and kernels are used
      const stream_scope allowed_stream(stream);
      const kernel_scope allowed_kernels(kernels);
      const cudaError_t error = action(inner_args...);
      REQUIRE(cudaSuccess == error);
    },
    fixed_args);

  // Make sure there are no memory leaks
  REQUIRE(bytes_deallocated == bytes_allocated);
  REQUIRE(cudaSuccess == cudaPeekAtLastError());
  REQUIRE(cudaSuccess == cudaDeviceSynchronize());

  if constexpr (cuda::std::execution::__queryable_with<env_t, get_expected_allocation_size_t>)
  {
    const size_t expected_bytes_allocated = fixed_env.query(get_expected_allocation_size_t{});
    REQUIRE(expected_bytes_allocated == bytes_allocated);
  }
}

#endif // TEST_LAUNCH == 0
