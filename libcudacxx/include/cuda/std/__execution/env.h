//===----------------------------------------------------------------------===//
//
// Part of libcu++, the C++ Standard Library for your entire system,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDA_STD___EXECUTION_ENV_H
#define __CUDA_STD___EXECUTION_ENV_H

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__execution/property_query.h>
#include <cuda/std/__concepts/concept_macros.h>
#include <cuda/std/__concepts/derived_from.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__fwd/reference_wrapper.h>
#include <cuda/std/__tuple_dir/ignore.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_callable.h>
#include <cuda/std/__type_traits/is_nothrow_move_constructible.h>
#include <cuda/std/__type_traits/is_one_of.h>
#include <cuda/std/__type_traits/is_valid_expansion.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/type_list.h>
#include <cuda/std/__type_traits/type_list_operations.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/__utility/pod_tuple.h>

//! @file env.h
//! @brief Provides utilities for querying and managing environments, an unordered
//! collection of key/value pairs.
//!
//! This header defines templates and structures for querying properties of environments
//! and managing them in a composable way. It includes support for querying properties of
//! individual environments, combining multiple environments, and handling reference
//! wrappers.
//!
//! An environment is a collection of key/value pairs where the key is an empty tag type.
//! Environment objects have a `query` member function that accepts a key and returns the
//! associated value.
//!
//! @details
//! The key components in this file include:
//! - `__query_result_t`: A type alias for the result of querying a query from an
//!   environment.
//! - `__queryable_with`: A concept to check if a query can be property from an
//!   environment.
//! - `__nothrow_queryable_with`: A concept to check if a property can be queried without
//!   potentially throwing.
//! - `cuda::execution::property_query`: Describes a query key and the additional argument types used to query it.
//! - `cuda::execution::property_key_list`: Lists the query expressions advertised by an environment or
//!   query-providing object.
//! - `prop`: Builds an environment from a key/value pair.
//! - `env`: Builds an environment from a variadic number of environments. It allows
//!   querying properties from the first environment that satisfies a given query type.
//! - `get_env_t`: A callable object for retrieving the environment associated with an
//!   object.
//! - `env_of_t`: A type alias for the environment type of an object.
//!
//! @namespace cuda::std::execution
//! The primary namespace for all components defined in this file.
//!
//! @concept __queryable_with
//! Checks if a query `_Query` can be queried from an environment `_Env` with additional
//! arguments `_Args...`.
//! @tparam _Env The type of the environment.
//! @tparam _Query The type of the property to be queried.
//! @tparam _Args Extra arguments to be passed to the query.
//!
//! @concept __nothrow_queryable_with Checks if a query `_Query` can be queried from an
//! environment `_Env` with additional arguments `_Args...` without potentially throwing.
//! @tparam _Env The type of the environment.
//! @tparam _Query The type of the property to be queried.
//! @tparam _Args Extra arguments to be passed to the query.
//!
//! @struct prop
//! @tparam _Query The type of the property to be queried.
//! @tparam _Value The type of the value associated with the query.
//! A simple environment with a single value associated with a query.
//!
//! @struct env
//! @tparam _Envs The types of the sub-environments contained within this environment.
//! Represents a composable execution environment that can query properties from its
//! sub-environments.
//!
//! @struct get_env_t
//! A callable object for retrieving the environment associated with an object.
//!

#include <cuda/std/__cccl/prologue.h>

// Some code bases define `empty_bases` as a macro, which would break _CCCL_DECLSPEC_EMPTY_BASES.
#ifdef empty_bases
#  pragma push_macro("empty_bases")
#  undef empty_bases
#  define _LIBCUDACXX_POP_MACRO_empty_bases
#endif // defined(empty_bases)

_CCCL_BEGIN_NAMESPACE_CUDA_STD_EXECUTION

template <class... _Envs>
struct env;

namespace __detail
{
template <class _Query>
extern ::cuda::execution::property_query<_Query> __as_property_query;

template <class _Query, class... _Args>
extern ::cuda::execution::property_query<_Query, _Args...>
  __as_property_query<::cuda::execution::property_query<_Query, _Args...>>;

template <class _Query>
using __as_property_query_t _CCCL_NODEBUG = decltype(__as_property_query<_Query>);

template <class _Tp>
using __property_keys_t _CCCL_NODEBUG = ::cuda::execution::property_keys_t<_Tp>;

template <class _Tp>
_CCCL_CONCEPT __has_property_keys = _CCCL_REQUIRES_EXPR((_Tp))(typename(__property_keys_t<_Tp>));

template <class _Tp, bool = __has_property_keys<_Tp>>
extern ::cuda::execution::property_key_list<> __property_keys_or_empty;

template <class _Tp>
extern ::cuda::execution::property_keys_t<_Tp> __property_keys_or_empty<_Tp, true>;

template <class _Tp>
using __property_keys_or_empty_t _CCCL_NODEBUG = decltype(__property_keys_or_empty<_Tp>);

// Normalize shorthand keys before forming the union, so that _Query and
// property_query<_Query> advertise the same expression.
template <class... _Lists>
using __merge_property_key_lists_t _CCCL_NODEBUG = ::cuda::std::__type_apply_q<
  ::cuda::execution::property_key_list,
  ::cuda::std::__type_unique<
    ::cuda::std::__type_transform<::cuda::std::__type_concat<::cuda::std::__as_type_list<_Lists>...>,
                                  ::cuda::std::__type_quote1<__as_property_query_t>>>>;

template <class _List, class _PropertyQuery>
inline constexpr bool __property_key_list_contains_v = false;

template <class... _Queries, class _PropertyQuery>
inline constexpr bool __property_key_list_contains_v<::cuda::execution::property_key_list<_Queries...>, _PropertyQuery> =
  ::cuda::std::__is_one_of_v<_PropertyQuery, __as_property_query_t<_Queries>...>;

template <class _Env, class _Query, class... _Args>
_CCCL_API auto __query_result_()
  -> decltype(::cuda::std::declval<_Env>().query(_Query(), ::cuda::std::declval<_Args>()...));

#if _CCCL_HAS_EXCEPTIONS()
template <class _Env, class _Query, class... _Args>
using __nothrow_queryable_with_t _CCCL_NODEBUG =
  enable_if_t<noexcept(::cuda::std::declval<_Env>().query(_Query{}, ::cuda::std::declval<_Args>()...))>;
#endif // _CCCL_HAS_EXCEPTIONS()

template <class _Ty>
extern _Ty __unwrap_ref;

#if !_CCCL_CUDA_COMPILER(NVRTC)
template <class _Ty>
extern _Ty& __unwrap_ref<::std::reference_wrapper<_Ty>>;
#endif // !_CCCL_CUDA_COMPILER(NVRTC)

template <class _Ty>
extern _Ty& __unwrap_ref<reference_wrapper<_Ty>>;

inline constexpr size_t __npos = static_cast<size_t>(-1);

[[nodiscard]] _CCCL_API constexpr auto __find_pos(bool const* const __begin, bool const* const __end) noexcept -> size_t
{
  size_t __result = __npos;
  for (bool const* __where = __begin; __where != __end; ++__where)
  {
    if (*__where)
    {
      __result = static_cast<size_t>(__where - __begin);
      break;
    }
  }
  return __result;
}
} // namespace __detail

template <class _Env, class _Query, class... _Args>
using __query_result_t _CCCL_NODEBUG =
  decltype(::cuda::std::execution::__detail::__query_result_<_Env, _Query, _Args...>());

template <class _Env, class _Query, class... _Args>
_CCCL_CONCEPT __queryable_with = _IsValidExpansion<__query_result_t, _Env, _Query, _Args...>::value;

namespace __detail
{
_CCCL_EXEC_CHECK_DISABLE
_CCCL_TEMPLATE(class _Query, class _Env, class... _Args)
_CCCL_REQUIRES(::cuda::std::__is_callable_v<_Query, const _Env&, _Args...>)
_CCCL_API constexpr decltype(auto) __invoke_property(const _Env& __env, _Args&&... __args) noexcept(
  noexcept(_Query{}(__env, static_cast<_Args&&>(__args)...)))
{
  // Deducing this return type also instantiates the CPO body, including its assertions.
  return _Query{}(__env, static_cast<_Args&&>(__args)...);
}

template <class _Env, class _PropertyQuery>
inline constexpr bool __is_valid_property_query_v = false;

template <class _Env, class _Query, class... _Args>
inline constexpr bool __is_valid_property_query_v<_Env, ::cuda::execution::property_query<_Query, _Args...>> =
  __queryable_with<const remove_cvref_t<_Env>&, _Query, _Args...>
  && ::cuda::std::__is_callable_v<_Query, const remove_cvref_t<_Env>&, _Args...>;

template <class _Env,
          class _Query,
          class... _Args,
          class = decltype(::cuda::std::execution::__detail::__invoke_property<_Query>(
            ::cuda::std::declval<const remove_cvref_t<_Env>&>(), ::cuda::std::declval<_Args>()...))>
_CCCL_API constexpr void __validate_property_query_body(::cuda::execution::property_query<_Query, _Args...>) noexcept
{}

template <class _Env, class _Query>
_CCCL_API constexpr void __validate_property_query() noexcept
{
  static_assert(__is_valid_property_query_v<_Env, __as_property_query_t<_Query>>,
                "The environment advertises a query expression that is not valid for a const environment.");
  if constexpr (__is_valid_property_query_v<_Env, __as_property_query_t<_Query>>)
  {
    ::cuda::std::execution::__detail::__validate_property_query_body<_Env>(__as_property_query_t<_Query>{});
  }
}

template <class _Env, class... _Queries>
_CCCL_API constexpr void __validate_property_keys(::cuda::execution::property_key_list<_Queries...>) noexcept
{
  // Validate each query in a separate template instantiation so that the failing query
  // appears in the diagnostic backtrace. The diagnostic quality is worth the compile-time
  // cost of fanning out the instantiations.
  (::cuda::std::execution::__detail::__validate_property_query<_Env, _Queries>(), ...);
}

// Keep the fallback less preferred than a conversion to an inherited env base.
_CCCL_API constexpr void __validate_env_components(__ignore_t) noexcept {}

template <class... _Envs>
_CCCL_API constexpr void __validate_env_components(env<_Envs...>*) noexcept;

template <class _Component>
_CCCL_API constexpr void __validate_env_component() noexcept
{
  if constexpr (__has_property_keys<_Component>)
  {
    // A single-component env preserves the member lookup and reference semantics of
    // composition. A CPO must not bypass that lookup through a leaf's getters or conversions.
    using __view _CCCL_NODEBUG = env<_Component>;
    ::cuda::std::execution::__detail::__validate_property_keys<__view>(__property_keys_t<_Component>{});
  }
  ::cuda::std::execution::__detail::__validate_env_components(static_cast<remove_cvref_t<_Component>*>(nullptr));
}

template <class... _Envs>
_CCCL_API constexpr void __validate_env_components(env<_Envs...>*) noexcept
{
  // Check each contribution even when an earlier provider answers the same query.
  (::cuda::std::execution::__detail::__validate_env_component<_Envs>(), ...);
}

template <class _Env>
_CCCL_API constexpr void __validate_env() noexcept
{
  static_assert(__has_property_keys<_Env>,
                "The type is not an environment because it has no valid property_keys list.");
  ::cuda::std::execution::__detail::__validate_env_components(static_cast<remove_cvref_t<_Env>*>(nullptr));
  using __property_keys _CCCL_NODEBUG = __property_keys_or_empty_t<_Env>;
  ::cuda::std::execution::__detail::__validate_property_keys<_Env>(__property_keys{});
}

template <class _Env, class _Query, class... _Args>
inline constexpr bool __advertises_query_v =
  __has_property_keys<_Env>
  && __property_key_list_contains_v<__property_keys_or_empty_t<_Env>,
                                    ::cuda::execution::property_query<_Query, _Args...>>;
} // namespace __detail

#if _CCCL_HAS_EXCEPTIONS()

template <class _Env, class _Query, class... _Args>
_CCCL_CONCEPT __nothrow_queryable_with =
  _IsValidExpansion<__detail::__nothrow_queryable_with_t, _Env, _Query, _Args...>::value;

#else // ^^^ _CCCL_HAS_EXCEPTIONS() ^^^ / vvv !_CCCL_HAS_EXCEPTIONS() vvv

template <class _Env, class _Query, class... _Args>
_CCCL_CONCEPT __nothrow_queryable_with = true;

#endif // !_CCCL_HAS_EXCEPTIONS()

template <class _Ty>
using __unwrap_reference_t _CCCL_NODEBUG = decltype(__detail::__unwrap_ref<_Ty>);

template <class _Query, class _DefaultFn = void>
struct __basic_query : __basic_query<_Query>
{
  static constexpr bool __is_nothrow = noexcept(_DefaultFn{}());

  using __basic_query<_Query>::operator();

  _CCCL_EXEC_CHECK_DISABLE
  template <class... _Args>
  [[nodiscard]] _CCCL_NODEBUG_API constexpr auto operator()(__ignore_t, _Args&&...) const noexcept(__is_nothrow)
    -> decltype(_DefaultFn{}())
  {
    static_assert(is_base_of_v<__basic_query, _Query>, "_Query must be derived from __basic_query<_Query>");
    return _DefaultFn{}();
  }
};

template <class _Query>
struct __basic_query<_Query, void>
{
  _CCCL_EXEC_CHECK_DISABLE
  template <class _Env, class... _Args>
  [[nodiscard]] _CCCL_NODEBUG_API constexpr auto operator()(_Env&& __env, _Args&&... __args) const
    noexcept(__nothrow_queryable_with<_Env, _Query, _Args...>) -> __query_result_t<_Env, _Query, _Args...>
  {
    static_assert(is_base_of_v<__basic_query, _Query>, "_Query must be derived from __basic_query<_Query>");
    return static_cast<_Env&&>(__env).query(_Query{}, static_cast<_Args&&>(__args)...);
  }
};

// nvvm/bin/cicc segfaults when `prop` uses [[no_unique_address]]
#if (_CCCL_HAS_ATTRIBUTE_NO_UNIQUE_ADDRESS() || defined(_CCCL_DOXYGEN_INVOKED)) && !_CCCL_CUDA_COMPILER(NVCC) \
  && !_CCCL_CUDA_COMPILER(NVRTC)

//! @brief A template structure representing a query with a query and a value.
//!
//! @tparam _Query The type of the query associated with the query.
//! @tparam _Value The type of the value associated with the query.
//!
//! This structure provides a mechanism to associate a query with a value
//! and allows querying the value using the query type.
//!
//! Members:
//! - _Query __query: The query object.
//! - _Value __value: The value associated with the query.
//!
//! Member Functions:
//! - constexpr auto query(_Query) const noexcept -> const _Value&:
//!   Returns the value associated with the query.
template <class _Query, class _Value>
struct _CCCL_TYPE_VISIBILITY_DEFAULT prop
{
  // Internal metadata consumed through cuda::execution::property_keys_t.
  using __property_keys _CCCL_NODEBUG = ::cuda::execution::property_key_list<_Query>;

  template <class... _Args>
  [[nodiscard]] _CCCL_NODEBUG_API constexpr auto query(_Query, _Args&&...) const noexcept -> const _Value&
  {
    return __value;
  }

  _CCCL_NO_UNIQUE_ADDRESS _Query __ignore;
  _CCCL_NO_UNIQUE_ADDRESS _Value __value;
};

#else // ^^^ _CCCL_HAS_ATTRIBUTE_NO_UNIQUE_ADDRESS() ^^^ / vvv !_CCCL_HAS_ATTRIBUTE_NO_UNIQUE_ADDRESS() vvv

template <class _Query, class _Value>
struct _CCCL_TYPE_VISIBILITY_DEFAULT _CCCL_DECLSPEC_EMPTY_BASES prop : _Query
{
  // Internal metadata consumed through cuda::execution::property_keys_t.
  using __property_keys _CCCL_NODEBUG = ::cuda::execution::property_key_list<_Query>;

  template <class... _Args>
  [[nodiscard]] _CCCL_NODEBUG_API constexpr auto query(_Query, _Args&&...) const noexcept -> const _Value&
  {
    return __value;
  }

  _Value __value;
};

#endif // !_CCCL_HAS_ATTRIBUTE_NO_UNIQUE_ADDRESS()

template <class _Query, class _Value>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES prop(_Query, _Value) -> prop<_Query, _Value>;

//! @brief A variadic template structure representing an environment.
//!
//! This structure encapsulates a tuple of environments and provides functionality to query
//! the first environment that satisfies a given query type.
//!
//! @tparam _Envs... Variadic template parameter pack representing the types of
//! environments.
template <class... _Envs>
struct _CCCL_TYPE_VISIBILITY_DEFAULT env
{
  // Internal metadata consumed through cuda::execution::property_keys_t. Components
  // without discoverable property-key metadata contribute no query expressions.
  using __property_keys _CCCL_NODEBUG =
    __detail::__merge_property_key_lists_t<__detail::__property_keys_or_empty_t<_Envs>...>;

  //!
  //! @brief Retrieves the first environment that satisfies the given query type.
  //!
  //! This static constexpr function checks each environment in the tuple to find
  //! the first one that is queryable with the specified query type. If such an
  //! environment is found, it is returned.
  //!
  //! @tparam _Query The type of the query to be performed.
  //! @tparam _Args The types of the arguments to be passed to the query.
  //! @param __self A constant reference to the current `env` instance.
  //! @return The first environment in the tuple that satisfies the query type.
  //! @note If no environment satisfies the query, the behavior is undefined.
  template <class _Query, class... _Args>
  [[nodiscard]] _CCCL_NODEBUG_API static constexpr decltype(auto) __get_1st(const env& __self) noexcept
  {
    // NOLINTNEXTLINE (modernize-avoid-c-arrays)
    constexpr bool __flags[] = {__queryable_with<_Envs, _Query, _Args...>..., false};
    constexpr size_t __idx   = ::cuda::std::execution::__detail::__find_pos(__flags, __flags + sizeof...(_Envs));
    if constexpr (__idx != __detail::__npos)
    {
      return ::cuda::std::__get<__idx>(__self.__envs_);
    }
    else
    {
      return;
    }
  }

  //! @brief Alias for the type of the first environment that satisfies the query type.
  //!
  //! This alias resolves to the type of the first environment in the tuple that
  //! satisfies the specified query type.
  //!
  //! @tparam _Query The type of the query to be performed.
  template <class _Query, class... _Args>
  using __1st_env_t _CCCL_NODEBUG = decltype(env::__get_1st<_Query, _Args...>(::cuda::std::declval<const env&>()));

  //! @brief Queries the first environment that satisfies the given query type.
  //!
  //! This function invokes the `query` method on the first environment in the tuple
  //! that satisfies the specified query type, passing the query object as an argument.
  //!
  //! @tparam _Query The type of the query to be performed.
  //! @param __query The query object to be passed to the environment's `query` method.
  //! @return The result of the `query` method on the first environment that satisfies the query type.
  //! @throws noexcept If the query operation is noexcept for the resolved environment and query type.
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Query, class... _Args)
  _CCCL_REQUIRES(__queryable_with<__1st_env_t<_Query, _Args...>, _Query, _Args...>)
  [[nodiscard]] _CCCL_NODEBUG_API constexpr auto query(_Query __query, _Args&&... __args) const
    noexcept(__nothrow_queryable_with<__1st_env_t<_Query, _Args...>, _Query, _Args...>)
      -> __query_result_t<__1st_env_t<_Query, _Args...>, _Query, _Args...>
  {
    return env::__get_1st<_Query, _Args...>(*this).query(__query, static_cast<_Args&&>(__args)...);
  }

  __tuple<_Envs...> __envs_;
};

template <class... _Envs>
_CCCL_DEDUCTION_GUIDE_ATTRIBUTES env(_Envs...) -> env<__unwrap_reference_t<_Envs>...>;

// Partial specialization for no env because NVCC segfaults trying to compile `__tuple<>`
template <>
struct _CCCL_TYPE_VISIBILITY_DEFAULT env<>
{
  // Internal metadata consumed through cuda::execution::property_keys_t.
  using __property_keys _CCCL_NODEBUG = ::cuda::execution::property_key_list<>;

  _CCCL_API auto query() const = delete;
};

#ifndef _CCCL_DOXYGEN_INVOKED
// Partial specialization for two environments so that the syntax `env(env0, env1)` is
// valid. That is, `env` can use CTAD with a parentesized list of arguments.
template <class _Env0, class _Env1>
struct _CCCL_TYPE_VISIBILITY_DEFAULT env<_Env0, _Env1>
{
  // Internal metadata consumed through cuda::execution::property_keys_t. Components
  // without discoverable property-key metadata contribute no query expressions.
  using __property_keys _CCCL_NODEBUG =
    __detail::__merge_property_key_lists_t<__detail::__property_keys_or_empty_t<_Env0>,
                                           __detail::__property_keys_or_empty_t<_Env1>>;

  _Env0 __env0_;
  _Env1 __env1_;

  template <class _Query, class... _Args>
  [[nodiscard]] _CCCL_NODEBUG_API static constexpr decltype(auto) __get_1st(const env& __self) noexcept
  {
    if constexpr (__queryable_with<_Env0, _Query, _Args...>)
    {
      return (__self.__env0_); // NOLINT(readability-redundant-parentheses)
    }
    else if constexpr (__queryable_with<_Env1, _Query, _Args...>)
    {
      return (__self.__env1_); // NOLINT(readability-redundant-parentheses)
    }
  }

  template <class _Query, class... _Args>
  using __1st_env_t _CCCL_NODEBUG = decltype(env::__get_1st<_Query, _Args...>(::cuda::std::declval<const env&>()));

  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Query, class... _Args)
  _CCCL_REQUIRES(__queryable_with<__1st_env_t<_Query, _Args...>, _Query, _Args...>)
  [[nodiscard]] _CCCL_NODEBUG_API constexpr auto query(_Query __query, _Args&&... __args) const
    noexcept(__nothrow_queryable_with<__1st_env_t<_Query, _Args...>, _Query, _Args...>)
      -> __query_result_t<__1st_env_t<_Query, _Args...>, _Query, _Args...>
  {
    return env::__get_1st<_Query, _Args...>(*this).query(__query, static_cast<_Args&&>(__args)...);
  }
};
#endif // _CCCL_DOXYGEN_INVOKED

//! @brief Provides utilities for extracting the execution environment from an object.
//!
//! This code defines a utility for obtaining the execution environment of a given object
//! through its `get_env` member function. It also provides a fallback for types that do
//! not have a `get_env` member function.
//!
//! @tparam _Ty The type of the object from which the environment is to be extracted.
//!
//! @details
//! - The first `operator()` is a callable operator that extracts the environment from an
//!   object of type `_Ty` by calling its `get_env` method. It ensures that the `get_env`
//!   method is `noexcept` and returns the deduced environment type.
//! - The second `operator()` is less preferred than the first. It accepts any argument and
//!   returns a default-constructed `env<>`.
//!
//! @throws None. Both `operator()` overloads are marked as `noexcept`.
struct get_env_t
{
  template <class _Ty>
  using __env_of _CCCL_NODEBUG = decltype(::cuda::std::declval<_Ty>().get_env());

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Ty>
  [[nodiscard]] _CCCL_NODEBUG_API constexpr auto operator()(const _Ty& __ty) const noexcept -> __env_of<const _Ty&>
  {
    static_assert(noexcept(__ty.get_env()));
    return __ty.get_env();
  }

  [[nodiscard]] _CCCL_NODEBUG_API constexpr auto operator()(__ignore_t) const noexcept -> env<>
  {
    return {};
  }
};

_CCCL_GLOBAL_CONSTANT get_env_t get_env{};

template <class _Ty>
using env_of_t _CCCL_NODEBUG = decltype(::cuda::std::execution::get_env(::cuda::std::declval<_Ty>()));

//////////////////////////////////////////////////////////////////////////////////////////
// forwarding_query_t
_CCCL_GLOBAL_CONSTANT struct forwarding_query_t
{
  template <class _Tag>
  [[nodiscard]] _CCCL_API constexpr auto operator()(_Tag) const noexcept -> bool
  {
    if constexpr (__queryable_with<_Tag, forwarding_query_t>)
    {
      static_assert(noexcept(_Tag().query(*this)));
      return _Tag().query(*this);
    }
    return ::cuda::std::derived_from<_Tag, forwarding_query_t>;
  }
} forwarding_query{};

template <class _Tag>
_CCCL_CONCEPT __forwarding_query = ::cuda::std::execution::forwarding_query(_Tag{});

//////////////////////////////////////////////////////////////////////////////////////////
// __query_or
namespace __detail
{
// query an environment, or return a default value if the query is not supported
struct __query_or_t
{
  _CCCL_EXEC_CHECK_DISABLE
  _CCCL_TEMPLATE(class _Env, class _Query, class _Default, class... _Args)
  _CCCL_REQUIRES(__queryable_with<const _Env&, _Query, _Args...>)
  [[nodiscard]] _CCCL_API constexpr auto
  operator()(const _Env& __env, _Query __query, _Default&&, _Args&&... __args) const
    noexcept(__nothrow_queryable_with<const _Env&, _Query, _Args...>) -> __query_result_t<const _Env&, _Query, _Args...>
  {
    return __env.query(__query, static_cast<_Args&&>(__args)...);
  }

  _CCCL_EXEC_CHECK_DISABLE
  template <class _Default, class... _Args>
  [[nodiscard]] _CCCL_API constexpr auto
  operator()(::cuda::std::__ignore_t, ::cuda::std::__ignore_t, _Default&& __default, _Args&&...) const
    noexcept(::cuda::std::is_nothrow_move_constructible_v<_Default>) -> _Default
  {
    return static_cast<_Default&&>(__default);
  }
};
} // namespace __detail

_CCCL_GLOBAL_CONSTANT __detail::__query_or_t __query_or{};

template <class _Env, class _Query, class _Default, class... _Args>
using __query_result_or_t _CCCL_NODEBUG = decltype(::cuda::std::execution::__query_or(
  ::cuda::std::declval<_Env>(),
  ::cuda::std::declval<_Query>(),
  ::cuda::std::declval<_Default>(),
  ::cuda::std::declval<_Args>()...));

_CCCL_END_NAMESPACE_CUDA_STD_EXECUTION

#ifdef _LIBCUDACXX_POP_MACRO_empty_bases
#  pragma pop_macro("empty_bases")
#  undef _LIBCUDACXX_POP_MACRO_empty_bases
#endif // defined(_LIBCUDACXX_POP_MACRO_empty_bases)

#include <cuda/std/__cccl/epilogue.h>

#endif // __CUDA_STD___EXECUTION_ENV_H
