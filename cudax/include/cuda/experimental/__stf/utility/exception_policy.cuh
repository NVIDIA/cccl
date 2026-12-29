//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 * @brief SCOPE guards and exception handling (error sinks)
 */

#pragma once

#include <cuda/__cccl_config>
#include <cuda/std/__algorithm/any_of.h>
#include <cuda/std/expected>
#include <cuda/std/span>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__type_traits/is_specialization_of.h>
#include <cuda/__type_traits/is_trivially_copyable.h>
#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__exception/exception_macros.h>
#include <cuda/std/__exception/nested_exception_macros.h>
#include <cuda/std/__functional/invoke.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/decay.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_arithmetic.h>
#include <cuda/std/__type_traits/is_base_of.h>
#include <cuda/std/__type_traits/is_convertible.h>
#include <cuda/std/__type_traits/is_default_constructible.h>
#include <cuda/std/__type_traits/is_enum.h>
#include <cuda/std/__type_traits/is_floating_point.h>
#include <cuda/std/__type_traits/is_integral.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_unsigned.h>
#include <cuda/std/__type_traits/is_valid_expansion.h>
#include <cuda/std/__type_traits/is_void.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/type_identity.h>
#include <cuda/std/__type_traits/underlying_type.h>
#include <cuda/std/__utility/declval.h>
#include <cuda/std/__utility/forward.h>
#include <cuda/std/__utility/move.h>
#include <cuda/std/__utility/typeid.h>
#include <cuda/std/source_location>

#include <cuda/experimental/__stf/utility/source_location.cuh>
#include <cuda/experimental/__stf/utility/traits.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <any>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <typeinfo>
#include <utility>

#ifdef UNITTESTED_FILE
#  include <cuda/std/__host_stdlib/new>
#  include <cuda/std/__host_stdlib/sstream>

#  include <type_traits>

#  include <cuda.h>
#  include <cuda_occupancy.h>
#endif // UNITTESTED_FILE

namespace cuda::experimental::stf
{
/**
 * @brief The bottom type: a type with no values, convertible to every type.
 *
 * A callable that declares `nullval` as its return type promises in the type system that it
 * never returns normally: keeping the promise any other way would require materializing a value
 * of a type that has none. `[[noreturn]]` makes the same promise to the optimizer, but not
 * reliably to overload resolution; a `nullval` result states it as a fact of the type, visible
 * to metaprogramming and impossible to fake.
 *
 * The conversion operator lets a `nullval` expression appear wherever a value of any type is
 * expected, references included: a never-returning call may be `return`ed from a function of
 * any result type, or supply one arm of a ternary whose other arm produces the legitimate
 * value. The operator can never run -- running it would
 * require an object that cannot exist -- so its body exists to satisfy the compiler, not to
 * execute.
 */
struct nullval final
{
  nullval()                          = delete;
  nullval(const nullval&)            = delete;
  nullval& operator=(const nullval&) = delete;

  // Two operators, because deduction for conversion functions strips the reference off the
  // target before matching: the rvalue one serves values and rvalue references, the lvalue one
  // serves lvalue references. A value target sees both and prefers the rvalue binding, so the
  // pair is not ambiguous. The bodies are unreachable rather than aborting: every `nullval`
  // prvalue is the result of a call that never returns, so control provably cannot arrive here
  // short of undefined behavior already committed elsewhere.
  template <class _Tp>
  [[noreturn]] _CCCL_HOST_DEVICE_API operator _Tp&&() const noexcept
  {
    _CCCL_UNREACHABLE();
  }
  template <class _Tp>
  [[noreturn]] _CCCL_HOST_DEVICE_API operator _Tp&() const noexcept
  {
    _CCCL_UNREACHABLE();
  }
};

/**
 * @brief Customization point that makes `_Status` a status: a value that reports success or
 * failure by itself, so that `policy << status` handles it on the code channel.
 *
 * The primary template is undefined, and a raw integer is never a status: a C API's result is
 * wrapped in a distinct type at the call site. A specialization provides
 * - `static _Status success() noexcept`, the success value: a status fails when it differs from
 *   it (the only work `<<` does on success), and a handled failure yields it;
 * - `static std::string name(_Status)`, a short name for reports (`notify`, `store` into text);
 * - `static auto to_exception(_Status, cuda::std::source_location)`, the `std::exception`
 *   derivative that `unwind` throws, `store(std::exception_ptr*)` stores, and a policy that
 *   only handles exceptions receives.
 *
 * `cuda_safe_call.cuh` specializes it for `cudaError_t`, `CUresult`, `cudaOccError`, and, when
 * their headers are available, `cublasStatus_t` and `cusolverStatus_t`.
 */
template <class _Status>
struct status_traits;

/**
 * @brief Policy vocabulary: the named error sinks, applied with `->*` and `<<` (see @ref sump::basic_sink).
 *
 * Nested and deliberately non-inline: the names are short English words, and
 * `using namespace cuda::experimental::stf;` is routine in user code -- it must not
 * acquire them. This is the `std::literals` design with the inline decision inverted:
 * whoever opens all of std wants its literals, while whoever opens stf is exactly who
 * this namespace protects from the policy vocabulary.
 */
namespace sump
{
class dynamic; // defined below; the composites consult its metadata when they are built

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
// What a composite or the exception bridge answers on the code channel, where passing through
// is decided at run time: the value the `->*` expression yields, and whether the status passed
// through unhandled (`|` then offers it to its right arm).
template <class _Status>
struct __status_answer
{
  _Status __value_ = {};
  bool __passed_   = {};
};

// Whether a status reports a failure: it differs from its success value.
template <class _Status>
[[nodiscard]] _CCCL_HOST_API bool __status_failed(const _Status __status) noexcept
{
  return __status != ::cuda::experimental::stf::status_traits<_Status>::success();
}

// --- Static properties, derived through composition -----------------------------------------
//
// The channels a policy has a treatment for: an exception (thrown) or a failing status
// (returned). Passing through on purpose (`fwd`) is a treatment; a selector passing a
// failure through because it is on the other channel is not. Channel-neutral policies cover both.
//
// Each property has a default in `basic_sink`, which a sink overrides with a member constant of
// the same name (`static constexpr bool __produces_value = true;`); a composite computes its
// members from its arms'.
inline constexpr unsigned __on_thrown   = 1;
inline constexpr unsigned __on_returned = 2;
#endif // _CCCL_DOXYGEN_INVOKED

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
// The left operand of a sink's `<<` and `->*`, built by implicit conversion from the sink.
// Overloaded operators cannot take a defaulted `source_location`, so the converting constructor
// captures the call site. It accepts exactly `_Self`: a type that converts to `_Self` (any sink
// converts to `dynamic`, say) must not reach `_Self`'s operators.
template <class _Self>
struct __sink_at
{
  template <class _U, ::cuda::std::enable_if_t<::cuda::std::is_same_v<::cuda::std::remove_cvref_t<_U>, _Self>, int> = 0>
  _CCCL_HOST_API // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  __sink_at(_U&& __u, const ::cuda::std::source_location __loc = ::cuda::std::source_location::current()) noexcept(
    ::cuda::std::is_nothrow_constructible_v<_Self, _U&&>)
      : __sink_(::cuda::std::forward<_U>(__u))
      , __loc_(__loc)
  {}

  _Self __sink_;
  ::cuda::std::source_location __loc_;
};
#endif // _CCCL_DOXYGEN_INVOKED

/**
 * @brief The base of every sink: `struct my_sink : basic_sink<my_sink> { hooks... };` gives the
 * type the two application operators and the tag that `&`, `|`, `*` and the identity rules look
 * for. A sink is its own carrier: every named policy and every composite accepts the two operators
 * directly, and records the location of the expression that applies it; `s.at(loc)` reports a
 * different site. Two operators apply a sink:
 * - `policy ->* x` evaluates and yields, for when you want the value. An action runs
 *   under the policy, so its throws are handled, and its return comes back verbatim, whatever its
 *   type: it is never checked and no trait is consulted, even for a registered status type. The
 *   right operand must be a callable; a status value goes to the right of `<<`. `->*` never chains.
 * - `policy << x` feeds, possibly several operands: `store(&err) << a() << b()`.
 *   A status value is offered to the policy as with `->*`. An action runs under the policy, and
 *   what it returns is an error code: a status is fed in turn (a successful one only fixes the
 *   chain's status type), `void` feeds nothing, and a type without `status_traits` is a compile
 *   error. The expression is a carrier, which records the chain. A sink applied by name is copied
 *   into each expression; the library's stateful sinks keep their state behind a pointer, so the
 *   copies share it. Copies of a `dynamic` share its model, so one model serves every expression
 *   that names it; a custom model with mutable state synchronizes its own concurrent use. To keep
 *   one chain across statements, name the carrier the first `<<` returns:
 *   `auto s = p << a; s << b;`.
 *   C++17 sequences the left side of `<<`, its handling included, before the right, so each
 *   operand runs after the previous one was handled. The carrier records the first status that
 *   was forwarded, read with `status<S>()` (the success value if none was), and `forwarded()`
 *   says whether one was. The first `<<` fixes the chain's status type, and a later operand of
 *   another status type, or `status<S>()` with another `S`, is a programming error checked with
 *   `_CCCL_VERIFY`. The carrier converts to nothing implicitly, and a `<<` statement whose
 *   `status<S>()` nobody reads drops a forwarded status: write `->*` to keep it.
 *
 * Both operators bind tighter than `&` and `|`, so a composite on their left is parenthesized:
 * `(notify & abort) << cudaFree(p)`. `->*` binds tighter than `<<`, so `s << a ->* b` parses as
 * `s << (a ->* b)` and does not compile; write `(s << a).status<S>()`, or split the statement.
 *
 * A policy is an object exposing any of two optional capabilities, discovered by compile-time
 * introspection: the exception hook
 * `(const std::exception*, source_location, Fn&)` whose return value is its answer on the throw
 * path (the callable may be re-invoked by policies like `retry`; most policies ignore it), and
 * a success hook `on_success(...)` that observes the result while preserving its type. The named policies
 * include @ref sump::notify_t "notify", @ref sump::subst_t "subst", @ref sump::defer_t "defer",
 * @ref sump::fwd_t "fwd", @ref sump::unwind_t "unwind", @ref sump::retry_t "retry",
 * @ref sump::as_expected_t "as_expected", @ref sump::noop_t "noop", @ref sump::if_isa,
 * @ref sump::if_monomorphic, @ref sump::if_equal, @ref sump::thrown, @ref sump::returned,
 * @ref sump::when "when", @ref sump::translate_t "translate" / @ref sump::nest,
 * @ref sump::delay_t "delay", @ref sump::backoff, @ref sump::remember_t "remember",
 * @ref sump::circuit_breaker_t "circuit_breaker", and @ref sump::always. Guards forward what they
 * do not claim; translators forward with a different exception; delay/backoff/retry re-run; remember serves the last
 * success. Policies compose with `&` (sequence; the last element answers; non-final answers are
 * discarded) and `|` (alternation; the left may forward: a guard, translator or predicate on
 * the left forwards by a returned claim, at no cost beyond its own test; any other policy
 * forwards by throwing, at one unwind), and with `*` (n-fold `|`).
 *
 * An operand of `&` or `|` need not be a sink when the other one is: a raw hook of the shape
 * above is a policy, and anything else is taken as a substitution value, exactly as
 * `subst(value)` (including a user's nullary `nullval`-returning ending, which dies silently --
 * pair with `notify &` to opt the report back in). A substitution passed as an lvalue can serve
 * a reference result, which the policy refers to rather than copies:
 *
 * @code
 * int fallback = 42;
 * int& x = subst(fallback) ->* [] { return returns_a_reference(); }; // x is fallback on a throw
 * @endcode
 *
 * The callable itself must not be `noexcept`: an exception raised inside one ends the program
 * where it stands, leaving the policy unreachable, so such a pairing is rejected instead of
 * standing there looking like protection. Call such a callable directly.
 *
 * Vocabulary visibility: the named policies live in the non-inline namespace
 * `sump`. Blessed patterns are a block-scope
 * `using namespace cuda::experimental::stf::sump;` at the function that
 * configures sinks, or a namespace alias (`namespace pol = cuda::experimental::stf::sump;`):
 *
 * @code
 * using namespace cuda::experimental::stf::sump;
 * (notify & retry * 3 | subst(-1)) ->* flaky;
 *
 * namespace pol = cuda::experimental::stf::sump;
 * pol::subst(0) ->* flaky;
 * @endcode
 *
 * @note When querying `noexcept(p ->* f)` in a constant expression, write `p.at(loc) ->* f` with a
 * location: nvcc's front-end with a gcc host reports the defaulted
 * `source_location::current()` argument as potentially throwing, tainting the query (the
 * call itself is `noexcept` either way).
 *
 * The right operand may also be a status, a value for which @ref status_traits is
 * specialized (`cudaError_t`, `CUresult`, ... once `cuda_safe_call.cuh` is included):
 * `policy << cudaFree(p)`. A status is a past result handled on the code channel, and `<<` is
 * the only way to feed one. The carrier then yields it: `status<S>()` is the first failing status
 * the chain yielded, one an arm forwarded or left unchanged, and `forwarded()` says whether any
 * arm forwarded. A value an arm substitutes stands in for the status, and `unwind` turns the
 * status into an exception. Policies that only handle exceptions see the status's
 * exception, `status_traits<S>::to_exception(status, loc)`. With exceptions disabled, such a
 * policy that may forward (`if_isa`, a typed `store`, `translate`, a user policy without
 * a code-channel hook) reports and aborts on the first failing status, since reaching its hook
 * means throwing; policies with a code-channel hook are unaffected.
 *
 * The operators are hidden friends, found by ADL for an operand of type `_Self` alone; the left
 * operand arrives as `__sink_at<_Self>`, built by an implicit conversion that records the call
 * site (an overloaded operator cannot take a defaulted `source_location`). The bodies call
 * helpers declared further down, found by ADL through `__sink_at` at instantiation. An aggregate
 * sink lists the base first when brace-initialized: `my_sink{{}, args...}`.
 */
template <class _Self>
struct basic_sink
{
  using __exception_sink_tag _CCCL_NODEBUG = void;

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
  // The static properties' defaults (see "Static properties" above).
  // The channels the sink has a treatment for.
  static constexpr unsigned __domain = __on_thrown | __on_returned;
  // Whether the sink re-runs the action, which a past result does not have (rule 3).
  static constexpr bool __needs_future = false;
  // Whether the sink's answer is a value standing in for the expression's (rule 3: at most one
  // per `&`, since the left one would be discarded).
  static constexpr bool __produces_value = false;
  // Whether the sink always diverges (unwind, abort, terminate): its hook never returns and never
  // passes the failure on. Not detectable from the hook's type, since unwind and fwd both rethrow,
  // so the leaves are marked and `&` carries the mark when its left side always reaches the right.
  // Rule 1b: such a sink cannot stand on the left of `|` or be repeated.
  static constexpr bool __diverges = false;
  // Whether the sink contains a selector that matches exceptions by type, or failing statuses by
  // value or type (rule 4: each must match a kind the operand can produce).
  static constexpr bool __selects_thrown   = false;
  static constexpr bool __selects_returned = false;
#endif // _CCCL_DOXYGEN_INVOKED

  //! @brief The sink applied from `__loc` rather than from the call site: `s.at(loc) ->* f`.
  _CCCL_HOST_API __sink_at<_Self> at(const ::cuda::std::source_location __loc) const
    noexcept(::cuda::std::is_nothrow_copy_constructible_v<_Self>)
  {
    return {static_cast<const _Self&>(*this), __loc};
  }

  template <class _X>
  _CCCL_HOST_API friend auto operator<<(__sink_at<_Self> __s, _X&& __x) noexcept(
    noexcept(__sink_shift(::cuda::std::move(__s), ::cuda::std::forward<_X>(__x)))) // NOLINT(cccl-avoid-adl)
  {
    return __sink_shift(::cuda::std::move(__s), ::cuda::std::forward<_X>(__x)); // NOLINT(cccl-avoid-adl)
  }

  template <class _X>
  _CCCL_HOST_API friend decltype(auto) operator->*(__sink_at<_Self> __s, _X&& __x) noexcept(
    noexcept(__sink_yield(::cuda::std::move(__s), ::cuda::std::forward<_X>(__x)))) // NOLINT(cccl-avoid-adl)
  {
    return __sink_yield(::cuda::std::move(__s), ::cuda::std::forward<_X>(__x)); // NOLINT(cccl-avoid-adl)
  }
};

// A selecting policy's answer to "would your hook take the active exception?" (see the claim
// protocol below): yes, no, or unknown from the funnel pointer alone.
enum class __claim : unsigned char
{
  __no,
  __yes,
  __unknown,
};

/**
 * @brief A handler policy that reports an error and decides nothing: on its own, the expression
 * takes its default value and a status is left unchanged.
 *
 * `notify ->* callable` reports on `stderr`. A configured copy reports elsewhere:
 * `notify(file)` writes to a `FILE*`, `notify(stream)` to a `std::ostream`. An object rather
 * than a function because it is an overload set, which must travel as one value.
 *
 * The report carries the location and the exception's message, or "nonstandard exception" for
 * an exception that does not derive from `std::exception` (which reaches a handler as
 * `nullptr`). On the code channel it carries `status_traits<S>::name(status)` and no exception
 * is built. Both hooks answer `void`.
 */
struct notify_t : basic_sink<notify_t>
{
  // Destination: `__os_` wins if set, otherwise `__file_` (default `stderr`).
  ::FILE* __file_       = stderr;
  ::std::ostream* __os_ = nullptr;

  //! @brief Returns a copy configured to report on `__file` instead of `stderr`.
  _CCCL_HOST_API notify_t operator()(::FILE* __file) const
  {
    notify_t __copy;
    __copy.__file_ = __file;
    return __copy;
  }

  //! @brief Returns a copy configured to report on `__os` instead of `stderr`.
  _CCCL_HOST_API notify_t operator()(::std::ostream& __os) const
  {
    notify_t __copy;
    __copy.__os_ = &__os;
    return __copy;
  }

  //! @brief Reports the exception and decides nothing. Writes to the configured `std::ostream` if any,
  //! else `__file_` (default `stderr`). The ostream write is best-effort: a stream configured
  //! to throw does not get to end the program from inside a handler.
  template <class _Fn>
  _CCCL_HOST_API void
  on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn&) const noexcept
  {
    __report(__exception ? __exception->what() : "nonstandard exception", __loc);
  }

  //! @brief The code-channel hook: reports `status_traits<_Status>::name(__status)`; the status is
  //! handled and left unchanged.
  //! A name that cannot be formatted (its allocation failed) is reported as such.
  template <class _Status, class _Fn>
  _CCCL_HOST_API void on_returned(const _Status __status, const ::cuda::std::source_location __loc, _Fn&) const noexcept
  {
    _CCCL_TRY
    {
      const ::std::string __name = ::cuda::experimental::stf::status_traits<_Status>::name(__status);
      __report(__name.c_str(), __loc);
    }
    _CCCL_CATCH_ALL
    {
      __report("status whose name could not be formatted", __loc);
    }
  }

private:
  _CCCL_HOST_API void __report(const char* __what, const ::cuda::std::source_location __loc) const noexcept
  {
    if (__os_)
    {
      _CCCL_TRY
      {
        *__os_ << "errsink: " << __loc.file_name() << '(' << __loc.line() << ") in " << __loc.function_name() << ": "
               << __what << '\n';
        __os_->flush();
      }
      _CCCL_CATCH_ALL {}
    }
    else
    {
      ::fprintf(__file_, "errsink: %s(%u) in %s: %s\n", __loc.file_name(), __loc.line(), __loc.function_name(), __what);
      ::fflush(__file_);
    }
  }
};
// const rather than constexpr: the default destination `stderr` is not a constant expression.
inline const notify_t notify{};

/**
 * @brief An effect: run a callable on the failure and decide nothing (answer `void`).
 *
 * `effect(f)` is the general effect-only sink, of which `notify` and `store` are the named cases.
 * `f` may take nothing, or the failure: on the exception channel a `const std::exception*`
 * (null for a non-standard exception), on the code channel the status value. On its own the
 * operation goes on (the default value, the status unchanged); inside `&` whatever follows
 * decides. A throw from `f` forwards, as from any hook.
 *
 * @code
 * int level = 0;
 * auto evict = effect([&] { reclaim(place, -size, prereqs); ++level; });
 * ((evict & retry) * 5 | unwind) ->* [&] { return allocator.allocate(place, size, prereqs); };
 * @endcode
 */
template <class _F>
struct effect_t : basic_sink<effect_t<_F>>
{
  _F __f_;

  // maybe_unused: when f is nullary, only the discarded constexpr branch reads the failure;
  // gcc 9 reports it as set-but-unused.
  template <class _Status, class _Fn>
  _CCCL_HOST_API void on_returned(
    [[maybe_unused]] const _Status __status,
    const ::cuda::std::source_location,
    _Fn&) noexcept(::cuda::std::is_nothrow_invocable_v<_F&, _Status> || ::cuda::std::is_nothrow_invocable_v<_F&>)
  {
    if constexpr (::cuda::std::is_invocable_v<_F&, _Status>)
    {
      __f_(__status);
    }
    else
    {
      static_assert(::cuda::std::is_invocable_v<_F&>, "effect(f): f takes nothing or the failure");
      __f_();
    }
  }

  // The exception channel's failure is the exception pointer, handled as the code channel
  // handles a status. Declared after on_returned: GCC 9 resolves a noexcept-specifier's names
  // at the point of declaration rather than in the complete class.
  template <class _Fn>
  _CCCL_HOST_API void on_thrown(const ::std::exception* __exception,
                                const ::cuda::std::source_location __loc,
                                _Fn& __fn) noexcept(noexcept(on_returned(__exception, __loc, __fn)))
  {
    on_returned(__exception, __loc, __fn);
  }
};

//! @brief Build an effect-only sink from a callable; see @ref effect_t.
template <class _F>
_CCCL_HOST_API effect_t<::cuda::std::decay_t<_F>> effect(_F&& __f)
{
  return {{}, ::cuda::std::forward<_F>(__f)};
}

/**
 * @brief Reporting ending: report through `notify`, then `std::abort`. Usable as
 * `abort ->* callable`. The policy acts through its hook only; it has no bare-call
 * form, so `sump::abort()` as a plain statement does not compile. Ending a
 * program directly remains `std::abort()`.
 *
 * Inside `sump`, plain `abort` finds this object before the C library's function.
 * Code that sees both through using-directives gets an ambiguity error rather than a silent
 * pick, and disambiguates with a using-declaration:
 * `using cuda::experimental::stf::sump::abort;`. A block-scope using-declaration
 * still hides `::abort`.
 *
 * `notify & abort` reports twice (documented). `abort | p` is a dead-| error (hook is
 * noexcept); `abort & p` is a dead-& error (answers `nullval`).
 */
struct abort_t : basic_sink<abort_t>
{
  static constexpr bool __diverges = true;

  //! @brief The exception hook: report, then die.
  template <class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval
  on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn) const noexcept
  {
    notify.on_thrown(__exception, __loc, __fn);
    ::std::abort();
  }

  //! @brief The code-channel hook: report the status's name, then die.
  template <class _Status, class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval
  on_returned(const _Status __status, const ::cuda::std::source_location __loc, _Fn& __fn) const noexcept
  {
    notify.on_returned(__status, __loc, __fn);
    ::std::abort();
  }
};
inline constexpr abort_t abort{};

//! @brief Like @ref abort_t "abort", but ends via `std::terminate`.
struct terminate_t : basic_sink<terminate_t>
{
  static constexpr bool __diverges = true;

  template <class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval
  on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn) const noexcept
  {
    notify.on_thrown(__exception, __loc, __fn);
    ::std::terminate();
  }

  //! @brief The code-channel hook: report the status's name, then terminate.
  template <class _Status, class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval
  on_returned(const _Status __status, const ::cuda::std::source_location __loc, _Fn& __fn) const noexcept
  {
    notify.on_returned(__status, __loc, __fn);
    ::std::terminate();
  }
};
inline constexpr terminate_t terminate{};

/**
 * @brief The identity element of `&`: a policy with no capabilities at all.
 *
 * `noop & p` and `p & noop` both behave as `p`; on its own, `noop` does nothing and the
 * operation goes on. Its use is also to head a chain so that every
 * binary application contains a policy this header defines, as in `noop & effect1 & effect2`,
 * since a chain of plain lambdas is not itself composable.
 */
struct noop_t : basic_sink<noop_t>
{
  //! @brief The exception hook: do nothing, decide nothing (Nothing). As the whole policy the
  //! expression takes its default value.
  template <class _Fn>
  _CCCL_HOST_API void on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn&) const noexcept
  {}

  //! @brief The code-channel hook: decide nothing, which on a status means "keep". The status is
  //! handled and yielded unchanged, so a `|` stops here: `if_equal(cudaErrorNotReady)(noop) | unwind`
  //! yields the not-ready code.
  template <class _Status, class _Fn>
  _CCCL_HOST_API void on_returned(const _Status, const ::cuda::std::source_location, _Fn&) const noexcept
  {}
};
inline constexpr noop_t noop{};

/**
 * @brief Capturing policy: on a throw, answers with the active `std::exception_ptr`, ready for
 * storage and a later `std::rethrow_exception`. This is the policy for boundaries that must
 * not unwind but cannot decide either -- the exception's fate is somebody else's, later.
 *
 * The callable owns the expression type, so it must return `std::exception_ptr` on success:
 * `return std::exception_ptr();`. A throw-only callable spells that return type explicitly.
 *
 * Inside a catch block, `defer` captures the exception thrown by its own guarded
 * body (the newest exception, current inside its own catch), never the exception the
 * surrounding handler is handling; for that one, call `std::current_exception()` directly.
 *
 * `defer` applies to exceptions only: no status expression can take an `exception_ptr`. To keep
 * a failing status's exception, use `store(&eptr)`.
 */
struct defer_t : basic_sink<defer_t>
{
  static constexpr bool __produces_value = true;
  static constexpr unsigned __domain     = __on_thrown;

  //! @brief Captures the in-flight exception; the answer converts to the expression's type.
  template <class _Fn>
  _CCCL_HOST_API ::std::exception_ptr
  on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn&) const noexcept
  {
    return ::std::current_exception();
  }
};
inline constexpr defer_t defer{};

/**
 * @brief The identity element of `|` and the forwarding primitive: the error leaves the sink
 * unhandled and continues on its native channel.
 *
 * On the exception channel it re-throws the in-flight exception from inside the catch. Its
 * answer type is `nullval`, so it never has to produce a value; being non-`noexcept` is how it
 * forwards, handing the exception to the next `|` arm or letting it propagate. On the code
 * channel no exception is active, so it answers itself, a `fwd_t` value: the `<<` chain yields the
 * status unchanged for the caller to propagate, and records it as forwarded.
 */
struct fwd_t : basic_sink<fwd_t>
{
  template <class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn&) const
  {
    _CCCL_RETHROW;
  }

  //! @brief The code-channel hook: answers `fwd_t`, so the status is yielded unchanged.
  template <class _Status, class _Fn>
  _CCCL_HOST_API fwd_t on_returned(const _Status, const ::cuda::std::source_location, _Fn&) const noexcept
  {
    return {};
  }
};
inline constexpr fwd_t fwd{};

/**
 * @brief Forces the exception channel: the error leaves the sink as an exception.
 *
 * On the exception channel it re-throws the in-flight exception, which coincides with
 * `fwd`. On the code channel it throws `status_traits<S>::to_exception(status, loc)`
 * (for CUDA statuses a `cuda_exception`); with exceptions disabled that throw reports and
 * aborts. It never returns, so `unwind & p` is rejected like `abort & p`. The polling idiom
 * `if_equal(cudaErrorNotReady)(noop) | unwind` yields the not-ready code and
 * throws on anything else.
 */
struct unwind_t : basic_sink<unwind_t>
{
  static constexpr bool __diverges = true;

  template <class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn&) const
  {
    _CCCL_RETHROW;
  }

  //! @brief The code-channel hook: throws the exception the status's traits build.
  template <class _Status, class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval
  on_returned(const _Status __status, const ::cuda::std::source_location __loc, _Fn&) const
  {
    using _Exception = decltype(::cuda::experimental::stf::status_traits<_Status>::to_exception(__status, __loc));
    _CCCL_THROW(_Exception, status_traits<_Status>::to_exception(__status, __loc));
    _CCCL_UNREACHABLE();
  }
};

inline constexpr unwind_t unwind{};

/**
 * @brief Value-substitution policy; `subst(v)` is the documented spelling for what a bare
 * value standing in a composite also means.
 *
 * On either channel the answer is the result of invoking the stored value as a nullary
 * callable, a lazy fallback computed only on failure (`subst([]{ return expensive(); })`, whose
 * throw forwards, as from any hook); else the stored value itself, forwarded out and owned if the
 * policy owns it, referred to if it holds an lvalue reference (so a replacement passed as an
 * lvalue can stand in for a reference result). A reaction that inspects the exception is a raw hook instead:
 * `noop & [](const std::exception* e, auto, auto&) { ... }`, or `thrown(hook)` on its own.
 */
template <class _V>
struct subst_t : basic_sink<subst_t<_V>>
{
  static constexpr bool __produces_value = true;

  _V __v_;

  //! @brief The hook on either channel: answers the stored value, or the result of invoking a
  //! stored nullary callable. On a status the answer must be of the status type
  //! (`subst(cudaSuccess)`, not `subst(0)`).
  template <class _Failure, class _Fn>
  _CCCL_HOST_API decltype(auto) on_returned(const _Failure, const ::cuda::std::source_location, _Fn&) noexcept(
    !::cuda::std::is_invocable_v<_V&> || ::cuda::std::is_nothrow_invocable_v<_V&>)
  {
    if constexpr (::cuda::std::is_invocable_v<_V&>)
    {
      return __v_();
    }
    else
    {
      return ::cuda::std::forward<_V>(__v_);
    }
  }

  // The exception channel's failure is the exception pointer, answered as on the code channel.
  // The specifier repeats on_returned's rather than calling it: GCC 9 evaluates a
  // noexcept-specifier at the point of declaration, where a call to a decltype(auto) member
  // needs that member's body.
  template <class _Fn>
  _CCCL_HOST_API decltype(auto)
  on_thrown(const ::std::exception* __exception,
            const ::cuda::std::source_location __loc,
            _Fn& __fn) noexcept(!::cuda::std::is_invocable_v<_V&> || ::cuda::std::is_nothrow_invocable_v<_V&>)
  {
    return on_returned(__exception, __loc, __fn);
  }
};

//! @brief Creates a value-substitution policy; see @ref subst_t.
template <class _V>
_CCCL_HOST_API auto subst(_V&& __v)
{
  return subst_t<_V>{{}, ::cuda::std::forward<_V>(__v)};
}

/**
 * @brief The unit re-attempt: re-runs the callable once; if the re-run throws, passes that
 * exception through. Counts come from repetition: `retry * 3` re-attempts up to three times
 * and `retry * 3 | subst(fallback)` answers the spent failure. `retry` alone is `retry * 1`.
 *
 * Answers what `__fn()` returns, `void` included. A re-attempt chooses a value, so it cannot
 * stand on the left of `&`: `retry & subst(0)` is rejected, and `retry | subst(0)` is the
 * fallback after one re-run.
 *
 * On the code channel the re-run's status decides: a success is handled, a failure passes
 * through, carrying the latest status. A past result has no action to re-run, so `retry` on
 * a status operand is rejected at compile time.
 */
struct retry_t : basic_sink<retry_t>
{
  static constexpr bool __needs_future   = true;
  static constexpr bool __produces_value = true;

  // decltype(auto), not auto: a reference-returning callable must re-run to the same object,
  // not to a copy. A throw from the re-run is the forward, so the hook is never noexcept: a
  // nothrow exception hook reads as never forwarding (unlike `on_returned`, which forwards by value).
  template <class _Fn>
  _CCCL_HOST_API decltype(auto) on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn& __fn)
  {
    return __fn();
  }

  //! @brief The code-channel hook: one re-run of a status-returning action; its status decides.
  template <class _Status, class _Fn>
  _CCCL_HOST_API __status_answer<_Status> on_returned(const _Status, const ::cuda::std::source_location, _Fn& __fn) const
    noexcept(::cuda::std::is_nothrow_invocable_v<_Fn&>)
  {
    static_assert(::cuda::std::is_same_v<::cuda::std::remove_cvref_t<decltype(__fn())>, _Status>,
                  "re-running on the code channel needs an action that returns the same status type");
    const _Status __latest = __fn();
    return {__latest, ::cuda::experimental::stf::sump::__status_failed(__latest)};
  }
};
inline constexpr retry_t retry{};

/**
 * @brief Converts an exception into the error channel of the callable's `cuda::std::expected`
 * result.
 *
 * The callable must return a `cuda::std::expected<T, E>` specialization. `E` is deduced from
 * that return type and constructed first from `std::exception_ptr`, when possible, otherwise
 * from the funneled `const std::exception&`. A nonstandard exception forwards when only the
 * latter construction is available.
 */
struct as_expected_t : basic_sink<as_expected_t>
{
  static constexpr bool __produces_value = true;

  template <class _Fn, class _Raw = decltype(::cuda::std::declval<_Fn&>()())>
  _CCCL_HOST_API auto on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location, _Fn&) const
    -> _Raw
  {
    using _Expected = ::cuda::std::remove_cvref_t<_Raw>;
    static_assert(::cuda::__is_specialization_of_v<_Expected, ::cuda::std::expected>,
                  "as_expected requires the callable to return a cuda::std::expected instantiation");

    if constexpr (::cuda::__is_specialization_of_v<_Expected, ::cuda::std::expected>)
    {
      using _E = typename _Expected::error_type;
      if constexpr (::cuda::std::is_constructible_v<_E, ::std::exception_ptr>)
      {
        return _Raw{::cuda::std::unexpect, _E(::std::current_exception())};
      }
      else if constexpr (::cuda::std::is_constructible_v<_E, const ::std::exception&>)
      {
        if (__exception)
        {
          return _Raw{::cuda::std::unexpect, _E(*__exception)};
        }
        _CCCL_RETHROW; // nonstandard exception, no lossless construction rung: decline
      }
      else
      {
        static_assert(::cuda::std::is_constructible_v<_E, ::std::exception_ptr>
                        || ::cuda::std::is_constructible_v<_E, const ::std::exception&>,
                      "as_expected requires the error type constructible from exception_ptr or const std::exception&");
      }
    }
    _CCCL_UNREACHABLE();
  }
};
inline constexpr as_expected_t as_expected{};

template <class _R>
_CCCL_HOST_API auto __normalize(_R&& __r);

/**
 * @brief Predicate guard: `when(pred)(s)` restricts the sink `s` to the cases where `pred` holds.
 *
 * `when(pred)` is itself a sink, the guard; applying it to a sink `s` yields `when(pred) & s`.
 * There is no runtime "nop" answer on the exception path: a hook either accepts or forwards.
 * A true predicate contributes a void effect answer so `&` continues; false forwards by
 * throwing. As a `|` arm this means "not applicable, try the next arm"; inside `&`, false
 * passes the whole sequence through. The predicate takes either nothing or the
 * `const std::exception*` of the failure in flight. A guard can be named and applied to
 * several sinks: `auto transient = when(is_transient); transient(retry * 3) | transient(notify(log))`.
 * The guard holds the predicate by value: an lvalue predicate is copied, so later changes to the
 * original do not reach the guard; pass `std::ref(pred)` to share one predicate object. Each
 * application copies the predicate into the guarded sink.
 * `if_isa` remains separate because its typed claims support the starved-arm theorem, while
 * arbitrary predicates do not.
 */
template <class _Pred>
struct when : basic_sink<when<_Pred>>
{
  _Pred __pred_;

  _CCCL_HOST_API explicit when(_Pred __pred)
      : __pred_(::cuda::std::move(__pred))
  {}

  //! @brief Applies the guard to a sink: `when(pred)(s)` is `when(pred) & s`.
  template <class _P>
  _CCCL_HOST_API auto operator()(_P&& __p) const&
  {
    return *this & ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_P>(__p));
  }

  template <class _P>
  _CCCL_HOST_API auto operator()(_P&& __p) &&
  {
    return ::cuda::std::move(*this) & ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_P>(__p));
  }

  static constexpr bool __nothrow_pred =
    ::cuda::std::is_invocable_v<_Pred&, const ::std::exception*>
      ? ::cuda::std::is_nothrow_invocable_v<_Pred&, const ::std::exception*>
      : ::cuda::std::is_nothrow_invocable_v<_Pred&>;

  // The claim is the predicate. It is not pure: a composite asks it only where the hook would
  // have run, and after a yes the hook body (`__claimed`) has nothing left to do, so the
  // predicate is evaluated exactly once either way. A predicate may throw; a composite that
  // asks the claim outside its try treats the throw as the hook's forward (see `__policy_or`).
  // maybe_unused: when the predicate is nullary, only the discarded constexpr
  // branch reads __exception; gcc 9 reports it as set-but-unused.
  _CCCL_HOST_API __claim __claims([[maybe_unused]] const ::std::exception* __exception) noexcept(__nothrow_pred)
  {
    if constexpr (::cuda::std::is_invocable_v<_Pred&, const ::std::exception*>)
    {
      return __pred_(__exception) ? __claim::__yes : __claim::__no;
    }
    else
    {
      return __pred_() ? __claim::__yes : __claim::__no;
    }
  }

  template <class _Fn>
  _CCCL_HOST_API void __claimed(const ::std::exception*, const ::cuda::std::source_location, _Fn&) noexcept
  {}

  template <class _Fn>
  _CCCL_HOST_API void on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location, _Fn&)
  {
    if (__claims(__exception) == __claim::__yes)
    {
      return;
    }
    _CCCL_RETHROW; // pass through: the guard does not apply
  }

  //! @brief The code-channel hook for a nullary predicate: true contributes an effect, false
  //! passes the status through. A predicate over `const std::exception*` receives the status's
  //! exception instead.
  template <class _Status,
            class _Fn,
            class _Self                                                        = _Pred,
            ::cuda::std::enable_if_t<::cuda::std::is_invocable_v<_Self&>, int> = 0>
  _CCCL_HOST_API __status_answer<_Status> on_returned(const _Status __status, const ::cuda::std::source_location, _Fn&)
  {
    if (__pred_())
    {
      return {__status, false};
    }
    return {__status, true};
  }
};

/**
 * @brief Boundary translation. `translate<To>` replaces every failure by a `To` built from it;
 * `translate<From, To>` does so only for a `From` (catch-clause rules: same or publicly
 * derived) and forwards anything else untouched. `nest<To>` and `nest<From, To>` are the same
 * with the original failure kept as the `To`'s cause, through `std::throw_with_nested`;
 * `std::rethrow_if_nested` recovers it.
 *
 * `To` is a `std::exception` derivative, constructed from the caught exception when such a
 * constructor exists, from its `what()` otherwise, default-constructed failing both. The
 * one-type forms claim everything, a non-standard exception included, for which `To` is
 * built from the message "non-standard exception" when it takes a `const char*`, and
 * default-constructed otherwise. Restrict the source with a selector, as in
 * `if_isa<cuda_error>(translate<device_error>)`. A following `|` arm sees the `To`, so
 * `translate<low, high> | if_isa<high>(...)` ladders compose.
 *
 * `translate<To>(args...)` and `nest<To>(args...)` replace every failure by `To(args...)`
 * instead, built once up front and copied at each throw: `nest<config_error>("while loading")`.
 *
 * Two consequences of `std::throw_with_nested`: the object `nest<To>` throws has a type derived
 * from both `To` and `std::nested_exception`, so a following `if_isa<To>` matches it and
 * `if_monomorphic<To>` does not, unless `To` itself derives from `std::nested_exception`; and a
 * `final` `To` is thrown as is, without the cause. So is a `To` that cannot be copied, which
 * `std::throw_with_nested` does not accept. A `To` derived from `std::nested_exception` records
 * its cause when constructed, so the argument forms, which construct it up front, reject it.
 *
 * The template arguments are `<To>` or `<From, To>`, then `_Stored`: `_To` for the argument forms,
 * which throw a copy of it, and `void` for the forms that build the `To` from the failure. Whether
 * the cause is kept is the run-time member `__nested_`, set in `nest`.
 */
template <class _A, class _B = void, class _Stored = void>
struct translate_t : basic_sink<translate_t<_A, _B, _Stored>>
{
  static constexpr bool __accepts_any = ::cuda::std::is_void_v<_B>; // one-type form: every failure is replaced
  using _To _CCCL_NODEBUG             = ::cuda::std::conditional_t<__accepts_any, _A, _B>;

  // The target must be a std::exception: the rest of the algebra reports through what(), and so
  // does _CCCL_THROW in a build without exceptions.
  static_assert(::cuda::std::is_base_of_v<::std::exception, _To>,
                "translate: the target type must derive from std::exception");

  using __pure_claim_tag _CCCL_NODEBUG = void;

  // What a throw names: `__thrown_t(__stored_)` is the stored `_To` itself, so the exception is
  // copied from it and never moved from a temporary, whose move could throw.
  using __thrown_t _CCCL_NODEBUG = ::cuda::std::conditional_t<::cuda::std::is_void_v<_Stored>, _To, const _To&>;

  bool __nested_ = false; // keep the failure as the cause of the `_To`

  _CCCL_NO_UNIQUE_ADDRESS ::cuda::std::conditional_t<::cuda::std::is_void_v<_Stored>, ::cuda::std::false_type, _Stored>
    __stored_;

  // The `_A` in a std-derived exception, null when it is not one. A non-class `_A` never is.
  _CCCL_HOST_API static const _A* __as_from([[maybe_unused]] const ::std::exception* __e) noexcept
  {
    if constexpr (::cuda::std::is_class_v<_A>)
    {
      return dynamic_cast<const _A*>(__e);
    }
    else
    {
      return nullptr;
    }
  }

  // The one-type form claims everything. The two-type form lets the funnel pointer decide for
  // std-derived exceptions; a non-std exception is re-observed by the hook.
  _CCCL_HOST_API __claim __claims(const ::std::exception* __e) const noexcept
  {
    if constexpr (__accepts_any)
    {
      return __claim::__yes;
    }
    else
    {
      if (__e)
      {
        return __as_from(__e) != nullptr ? __claim::__yes : __claim::__no;
      }
      return __claim::__unknown;
    }
  }

  template <class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval
  __claimed(const ::std::exception* __e, const ::cuda::std::source_location, _Fn&) const
  {
    if constexpr (__accepts_any)
    {
      if (__e)
      {
        __throw_translated(*__e);
      }
      __throw_translated();
    }
    else
    {
      // The claim was answered yes, so the cast holds.
      __throw_translated(*__as_from(__e));
    }
    _CCCL_UNREACHABLE(); // nvcc's front end does not propagate [[noreturn]] through the calls above
  }

  template <class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval on_thrown(
    const ::std::exception* __e,
    [[maybe_unused]] const ::cuda::std::source_location __loc,
    [[maybe_unused]] _Fn& __fn) const
  {
    if constexpr (__accepts_any)
    {
      __claimed(__e, __loc, __fn);
    }
    else
    {
      if (__e)
      {
        // The funnel pointer decides for std-derived exceptions, no rethrow needed.
        if (const auto* __from = __as_from(__e))
        {
          __throw_translated(*__from);
        }
        _CCCL_RETHROW; // decline: a std exception that is not a _From
      }
      // A non-std exception: re-observe at _From.
      _CCCL_TRY
      {
        _CCCL_RETHROW;
      }
      _CCCL_CATCH (const _A& __from)
      {
        __throw_translated(__from);
      }
      _CCCL_CATCH_FALLTHROUGH // decline: not a _From either
    }
    _CCCL_UNREACHABLE();
  }

  //! @brief `translate<To>(args...)` / `nest<To>(args...)`: replace every failure by `To(args...)`.
  //! At least one argument, so the sink is never mistaken for a nullary callable.
  template <class... _Args,
            ::cuda::std::enable_if_t<::cuda::std::is_void_v<_Stored> && (sizeof...(_Args) > 0)
                                       && ::cuda::std::is_constructible_v<_To, _Args&&...>,
                                     int> = 0>
  _CCCL_HOST_API translate_t<_A, _B, _To> operator()(_Args&&... __args) const
  {
    static_assert(::cuda::std::is_copy_constructible_v<_To>,
                  "translate<To>(args...) and nest<To>(args...) require a copyable exception object");
    static_assert(!::cuda::std::is_base_of_v<::std::nested_exception, _To>,
                  "translate<To>(args...) and nest<To>(args...) build the To before any failure, so a To derived "
                  "from std::nested_exception would carry no cause");
    return {{}, __nested_, _To(::cuda::std::forward<_Args>(__args)...)};
  }

  // Throws `_To(args...)` or the stored `_To`, with the active exception nested beneath it when
  // `__nested_`.
  template <class... _Args>
  [[noreturn]] _CCCL_HOST_API void __throw(_Args&&... __args) const
  {
    // std::throw_with_nested requires a copyable `_To`; one that is not is thrown as is.
    if constexpr (::cuda::std::is_copy_constructible_v<_To>)
    {
      if (__nested_)
      {
        _CCCL_THROW_WITH_NESTED(__thrown_t, ::cuda::std::forward<_Args>(__args)...);
      }
    }
    _CCCL_THROW(__thrown_t, ::cuda::std::forward<_Args>(__args)...);
    _CCCL_UNREACHABLE(); // NVHPC's front end does not see the throw above as terminating
  }

  // Throws the stored `_To`, or builds one: from the caught `_From` when such a constructor
  // exists, from its `what()` otherwise, default-constructed failing both.
  template <class _From>
  [[noreturn]] _CCCL_HOST_API void __throw_translated(const _From& __from) const
  {
    if constexpr (!::cuda::std::is_void_v<_Stored>)
    {
      __throw(__stored_);
    }
    else if constexpr (::cuda::std::is_constructible_v<_To, const _From&>)
    {
      __throw(__from);
    }
    else if constexpr (::cuda::std::is_base_of_v<::std::exception, _From>
                       && ::cuda::std::is_constructible_v<_To, const char*>)
    {
      __throw(__from.what()); // carry the message across the translation
    }
    else
    {
      static_assert(::cuda::std::is_default_constructible_v<_To>,
                    "translate: To must be constructible from the caught exception, from its what(), or "
                    "default-constructible");
      __throw();
    }
    _CCCL_UNREACHABLE();
  }

  // The `_To` for a non-standard exception, which offers nothing to build from: say so when
  // `_To` takes a message, default-construct otherwise.
  [[noreturn]] _CCCL_HOST_API void __throw_translated() const
  {
    if constexpr (!::cuda::std::is_void_v<_Stored>)
    {
      __throw(__stored_);
    }
    else if constexpr (::cuda::std::is_constructible_v<_To, const char*>)
    {
      __throw("non-standard exception");
    }
    else
    {
      static_assert(::cuda::std::is_default_constructible_v<_To>,
                    "translate<To>: To must be constructible from a const char* or default-constructible to stand "
                    "in for a non-standard exception");
      __throw();
    }
    _CCCL_UNREACHABLE();
  }
};

//! @brief Translates: `translate<To>` replaces every exception by a `To` built from it;
//! `translate<From, To>` replaces a `From` and forwards anything else. See @ref translate_t.
template <class _A, class _B = void>
inline constexpr translate_t<_A, _B> translate{};

//! @brief Nests: `nest<To>` replaces every exception by a `To` built from it and carrying it as
//! the cause; `nest<To>(args...)` does so with `To(args...)`. See @ref translate_t.
template <class _A, class _B = void>
inline constexpr translate_t<_A, _B> nest{{}, true, {}};

/**
 * @brief Effect policy that sleeps before the next element of an `&` sequence.
 *
 * `(delay(100ms) & retry) * 3` pauses before each re-attempt.
 */
template <class _Duration>
struct delay_t : basic_sink<delay_t<_Duration>>
{
  _Duration __duration_;

  template <class _Fn>
  _CCCL_HOST_API void on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    on_returned(__exception, __loc, __fn);
  }

  //! @brief The hook on either channel: sleep, an effect. The exception channel's failure is
  //! the exception pointer.
  template <class _Failure, class _Fn>
  _CCCL_HOST_API void on_returned(const _Failure, const ::cuda::std::source_location, _Fn&)
  {
    ::std::this_thread::sleep_for(__duration_);
  }
};

//! @brief Creates a sleeping effect policy; see @ref delay_t.
template <class _Duration>
_CCCL_HOST_API auto delay(_Duration&& __duration)
{
  return delay_t<_Duration>{{}, ::cuda::std::forward<_Duration>(__duration)};
}

/**
 * @brief Re-attempts with decorrelated-jitter delays.
 *
 * Uses the AWS "Exponential Backoff and Jitter" decorrelated algorithm: plain exponential
 * backoff synchronizes clients into retry storms. Randomness is hook-local xorshift state;
 * there is no global state and no `<random>` dependency.
 */
struct backoff_t : basic_sink<backoff_t>
{
  static constexpr bool __needs_future   = true;
  static constexpr bool __produces_value = true;

  int __n_;
  ::std::chrono::milliseconds __initial_;

  template <class _Fn>
  _CCCL_HOST_API decltype(auto) on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn& __fn)
  {
    if (__n_ == 0)
    {
      _CCCL_RETHROW;
    }

    const auto __base = __initial_.count();
    // maybe_unused: referenced only inside _CCCL_CATCH_ALL, which the device pass
    // expands to a discarded branch; CTK <= 12.9's cudafe then reports #177.
    [[maybe_unused]] const auto __cap = __base * 64;
    auto __sleep                      = __base; // NOLINT(misc-const-correctness) written by __jitter in the catch arm
    auto __state = static_cast<unsigned long long>(::std::chrono::steady_clock::now().time_since_epoch().count());
    if (__state == 0)
    {
      __state = 1;
    }

    // maybe_unused: like __cap above, __left is referenced only inside
    // _CCCL_CATCH_ALL, so CTK <= 12.9's cudafe reports #177 without it.
    // NOLINTNEXTLINE(misc-const-correctness) -- decremented in the catch arm, which some instantiations never reach
    for ([[maybe_unused]] int __left = __n_;;)
    {
      ::std::this_thread::sleep_for(::std::chrono::milliseconds{__sleep});
      _CCCL_TRY
      {
        return __fn();
      }
      _CCCL_CATCH_ALL
      {
        if (--__left == 0)
        {
          _CCCL_RETHROW;
        }
        __jitter(__state, __sleep, __base, __cap);
      }
    }
    _CCCL_UNREACHABLE();
  }

  //! @brief The code-channel hook: re-runs a status-returning action after each delay while its
  //! result fails; exhaustion passes the latest status through. An exception from a re-run escapes.
  template <class _Status, class _Fn>
  _CCCL_HOST_API __status_answer<_Status>
  on_returned(_Status __status, const ::cuda::std::source_location, _Fn& __fn) const
  {
    static_assert(::cuda::std::is_same_v<::cuda::std::remove_cvref_t<decltype(__fn())>, _Status>,
                  "re-running on the code channel needs an action that returns the same status type");
    const auto __base = __initial_.count();
    const auto __cap  = __base * 64;
    auto __sleep      = __base;
    auto __state      = static_cast<unsigned long long>(::std::chrono::steady_clock::now().time_since_epoch().count());
    if (__state == 0)
    {
      __state = 1;
    }
    for (int __left = __n_; __left > 0; --__left)
    {
      ::std::this_thread::sleep_for(::std::chrono::milliseconds{__sleep});
      __status = __fn();
      if (!::cuda::experimental::stf::sump::__status_failed(__status))
      {
        return {__status, false};
      }
      __jitter(__state, __sleep, __base, __cap);
    }
    return {__status, true};
  }

private:
  // One step of the decorrelated jitter: the next sleep lies between the base and three times the
  // current sleep, capped.
  template <class _Rep>
  _CCCL_HOST_API static void
  __jitter(unsigned long long& __state, _Rep& __sleep, const _Rep __base, const _Rep __cap) noexcept
  {
    __state ^= __state << 13;
    __state ^= __state >> 7;
    __state ^= __state << 17;
    const auto __tripled = __sleep * 3;
    const auto __upper   = __tripled < __cap ? __tripled : __cap;
    const auto __span    = __upper - __base + 1;
    __sleep              = __base + static_cast<_Rep>(__state % static_cast<unsigned long long>(__span));
  }
};

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
#endif // _CCCL_DOXYGEN_INVOKED

//! @brief Creates a decorrelated-jitter retry policy.
_CCCL_HOST_API inline backoff_t backoff(int __n, ::std::chrono::milliseconds __initial)
{
  _CCCL_ASSERT(__n >= 0, "backoff requires a non-negative retry count");
  return backoff_t{{}, __n, __initial};
}

/**
 * @brief Serves the last successful value when a later call throws.
 *
 * The cell is designated by pointer -- a raw `T*` for a caller-owned variable, or a
 * `shared_ptr<T>` when the policy should share ownership; the two are distinguished
 * statically by overload. Success updates the cell and passes the result through; failure
 * substitutes the stored value (an lvalue: it can serve reference results).
 */
template <class _Ptr>
struct remember_t : basic_sink<remember_t<_Ptr>>
{
  static constexpr bool __produces_value = true;

  _Ptr __cell_; // a raw pointer or a shared_ptr; *__cell_ is the last-known-good value

  template <class _R>
  _CCCL_HOST_API ::cuda::std::
    conditional_t<::cuda::std::is_lvalue_reference_v<_R&&>, _R&&, ::cuda::std::remove_cvref_t<_R>>
    on_success(_R&& __result)
  {
    *__cell_ = __result;
    return ::cuda::std::forward<_R>(__result);
  }

  template <class _Fn>
  _CCCL_HOST_API decltype(auto)
  on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn&) const noexcept
  {
    return *__cell_;
  }
};

//! @brief Creates a last-known-good policy over a caller-owned cell.
template <class _T>
_CCCL_HOST_API auto remember(_T* __cell)
{
  _CCCL_ASSERT(__cell, "remember requires a non-null cell");
  return remember_t<_T*>{{}, __cell};
}

//! @brief Creates a last-known-good policy that shares ownership of its cell.
template <class _T>
_CCCL_HOST_API auto remember(::std::shared_ptr<_T> __cell)
{
  _CCCL_ASSERT(__cell, "remember requires a non-null cell");
  return remember_t<::std::shared_ptr<_T>>{{}, ::cuda::std::move(__cell)};
}

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
// A re-attempt answers the re-run's result, so it chooses a value too.
#endif // _CCCL_DOXYGEN_INVOKED

//! @brief Thrown by @ref circuit_breaker_t "circuit_breaker" to refuse an attempt while the
//! circuit is open. It escapes the whole guarded expression: the policy that raises it never
//! handles it.
struct circuit_open : ::std::runtime_error
{
  _CCCL_HOST_API circuit_open()
      : ::std::runtime_error("circuit breaker open: the failure budget is spent")
  {}
};

/**
 * @brief Counter-based circuit breaker over a caller-owned failure budget.
 *
 * The budget is a `shared_ptr<int>` holding the number of failures the circuit absorbs before
 * opening. Each exception decrements it (the hook is an effect and answers `void`); a
 * success restores it to the value it held at creation. Once the budget is spent, the entry
 * gate refuses further attempts by throwing @ref circuit_open before the callable runs: the
 * failing dependency gets quiet instead of hammering, and callers fail fast instead of piling
 * up. The budget is shared and caller-owned, so several call sites may gate on one circuit,
 * and writing to the `int` administers the breaker externally (a monitor may re-close the
 * circuit by refilling it).
 *
 * Use as an `&` arm ahead of the recovery, e.g.
 * `circuit_breaker(budget) & retry * 2 | notify & subst(fallback)`.
 */
struct circuit_breaker_t : basic_sink<circuit_breaker_t>
{
  ::std::shared_ptr<int> __budget_;
  int __initial_;

  //! @brief The entry gate: refuses the attempt once the budget is spent.
  _CCCL_HOST_API void on_enter() const
  {
    if (*__budget_ <= 0)
    {
      _CCCL_THROW(circuit_open);
    }
  }

  //! @brief The exception hook: record the failure, answer as an effect.
  template <class _Fn>
  _CCCL_HOST_API void on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn&) const noexcept
  {
    --*__budget_;
  }

  //! @brief Success restores the budget to its creation-time value.
  template <class _R>
  _CCCL_HOST_API ::cuda::std::
    conditional_t<::cuda::std::is_lvalue_reference_v<_R&&>, _R&&, ::cuda::std::remove_cvref_t<_R>>
    on_success(_R&& __result) const
  {
    *__budget_ = __initial_;
    return ::cuda::std::forward<_R>(__result);
  }

  _CCCL_HOST_API void on_success() const
  {
    *__budget_ = __initial_;
  }
};

//! @brief Creates a counter-based circuit breaker; see @ref circuit_breaker_t. The initial
//! `*__budget` is the failure allowance restored on success.
_CCCL_HOST_API inline circuit_breaker_t circuit_breaker(::std::shared_ptr<int> __budget)
{
  _CCCL_ASSERT(__budget, "circuit_breaker requires a non-null budget");
  const int __initial = *__budget;
  return circuit_breaker_t{{}, ::std::move(__budget), __initial};
}

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
// Whether a store target's variant can decline: only typed-exception targets do (on a
// dynamic-type mismatch or a throwing copy). exception_ptr, span, and string never decline;
// their pointer forms fall through these specializations to false.
template <class _Target>
inline constexpr bool __store_may_decline = false;
template <class _E>
inline constexpr bool __store_may_decline<_E*> = ::cuda::std::is_base_of_v<::std::exception, _E>;
template <class _E>
inline constexpr bool __store_may_decline<::std::shared_ptr<_E>> = ::cuda::std::is_base_of_v<::std::exception, _E>;
#endif // _CCCL_DOXYGEN_INVOKED

/**
 * @brief Storing effect: puts the active exception into a caller-owned target, then lets the
 * chain continue. The boundary pattern's missing name. (Named `store`, not `capture`: that word
 * already means stream capture in CUDA and lambda capture in C++.)
 *
 * Four target families, selected by the target's type:
 * - `std::exception_ptr*` (or `shared_ptr` of one): stores `std::current_exception()`,
 *   full dynamic type preserved, rethrowable later. Never fails.
 * - `cuda::std::span<char>`: stores the `what()` text (or a fixed note for a nonstandard
 *   exception), allocation-free via `snprintf`. Fit for a thread-local buffer at a C ABI
 *   boundary where `bad_alloc` may be the very exception in flight. Never fails. The span is
 *   a view; the buffer's lifetime stays the caller's.
 * - `std::string*` (or `shared_ptr` of one): stores the `what()` text, allocating. If the
 *   assignment itself throws, the target is left unchanged and the chain continues: store
 *   never substitutes its own storage problems for the exception being handled.
 * - a `std::exception` derivative `_E*` (or `shared_ptr` of one): copy-assigns the caught
 *   object when its dynamic type is EXACTLY `_E` (no slicing, same discipline as typed
 *   catches elsewhere in this file); any other type forwards by rethrowing, so
 *   `store(&typed) | store(&eptr)` is a ladder whose fallback cannot fail. If `_E`'s
 *   copy assignment throws, the store forwards the ORIGINAL exception, never with its
 *   own bookkeeping failure.
 *
 * The hook answers `void`, Nothing: store has its effect and makes no decision, so it stands
 * on the left of `&`, as an `always` finalizer, and on its own (`store(&e) << f`
 * keeps the failure and goes on). The `exception_ptr`, span, and string variants are
 * `noexcept`, so the
 * alternation dead-arm theorem correctly rejects them as non-final `|` arms; the typed
 * variant may forward and composes there deliberately.
 *
 * The two canonical boundary spellings:
 * @code
 * store(&last_exc) & store(msg_span) & subst(nullptr)  // a C API entry's whole guard
 * always(subst(fallback), store(&first_error))           // callback: safe result now, rethrow later
 * @endcode
 */
template <class _Target>
struct store_t : basic_sink<store_t<_Target>>
{
  _Target __target_;

  template <class _Fn>
  _CCCL_HOST_API void on_thrown([[maybe_unused]] const ::std::exception* __e,
                                const ::cuda::std::source_location,
                                _Fn&) noexcept(!__store_may_decline<_Target>)
  {
    if constexpr (::cuda::std::is_same_v<_Target, ::cuda::std::span<char>>)
    {
      if (!__target_.empty())
      {
        ::std::snprintf(__target_.data(), __target_.size(), "%s", __e ? __e->what() : "nonstandard exception");
      }
    }
    else
    {
      auto& __t   = *__target_; // raw pointer and shared_ptr alike
      using _Held = ::cuda::std::remove_reference_t<decltype(__t)>;
      if constexpr (::cuda::std::is_same_v<_Held, ::std::exception_ptr>)
      {
        // current_exception, deliberately: building from `*__e` would slice to the static
        // type; this preserves the full dynamic exception (and is the cheaper call besides).
        __t = ::std::current_exception();
      }
      else if constexpr (::cuda::std::is_same_v<_Held, ::std::string>)
      {
        _CCCL_TRY
        {
          __t.assign(__e ? __e->what() : "nonstandard exception");
        }
        _CCCL_CATCH_ALL
        {
          // Best effort: storage failure leaves the target unchanged, the chain continues.
        }
      }
      else
      {
        // Typed store: exact dynamic type only; anything else declines by rethrowing.
        if (__e == nullptr || typeid(*__e) != typeid(_Held))
        {
          _CCCL_RETHROW;
        }
        bool __stored = false;
        _CCCL_TRY
        {
          // dynamic_cast, not static_cast: the exact-type check above guarantees success, and
          // unlike static_cast it is well-formed when std::exception is a virtual base of _Held.
          __t      = dynamic_cast<const _Held&>(*__e);
          __stored = true;
        }
        _CCCL_CATCH_ALL
        {
          // Swallow the copy failure; the decline below re-raises the ORIGINAL exception
          // (outside this handler, the enclosing catch's exception is current again).
        }
        if (!__stored)
        {
          _CCCL_RETHROW;
        }
      }
    }
  }

  //! @brief The code-channel hook for the targets that never forward: an `exception_ptr`
  //! target receives `status_traits<_Status>::to_exception(__status, __loc)` (or the failure to
  //! build it), a text target receives `status_traits<_Status>::name(__status)` (best effort, as
  //! on the exception channel). Typed-exception targets receive the status's exception instead.
  template <class _Status, class _Fn, class _Self = _Target, ::cuda::std::enable_if_t<!__store_may_decline<_Self>, int> = 0>
  // maybe_unused: only the exception_ptr target reads the location; gcc 9 flags the others.
  _CCCL_HOST_API void
  on_returned(const _Status __status, [[maybe_unused]] const ::cuda::std::source_location __loc, _Fn&) noexcept
  {
    if constexpr (::cuda::std::is_same_v<_Target, ::cuda::std::span<char>>)
    {
      if (!__target_.empty())
      {
        _CCCL_TRY
        {
          ::std::snprintf(__target_.data(),
                          __target_.size(),
                          "%s",
                          ::cuda::experimental::stf::status_traits<_Status>::name(__status).c_str());
        }
        _CCCL_CATCH_ALL
        {
          ::std::snprintf(__target_.data(), __target_.size(), "%s", "status whose name could not be formatted");
        }
      }
    }
    else
    {
      auto& __t   = *__target_;
      using _Held = ::cuda::std::remove_reference_t<decltype(__t)>;
      if constexpr (::cuda::std::is_same_v<_Held, ::std::exception_ptr>)
      {
        _CCCL_TRY
        {
          __t =
            ::std::make_exception_ptr(::cuda::experimental::stf::status_traits<_Status>::to_exception(__status, __loc));
        }
        _CCCL_CATCH_ALL
        {
          __t = ::std::current_exception();
        }
      }
      else
      {
        _CCCL_TRY
        {
          __t = ::cuda::experimental::stf::status_traits<_Status>::name(__status);
        }
        _CCCL_CATCH_ALL
        {
          // Best effort: storage failure leaves the target unchanged, the chain continues.
        }
      }
    }
  }
};

//! @brief Store the active exception, full dynamic type preserved, into `*__target`.
_CCCL_HOST_API inline auto store(::std::exception_ptr* __target)
{
  _CCCL_ASSERT(__target != nullptr, "store requires a non-null target");
  return store_t<::std::exception_ptr*>{{}, __target};
}

//! @brief See @ref store. Shared-ownership form.
_CCCL_HOST_API inline auto store(::std::shared_ptr<::std::exception_ptr> __target)
{
  _CCCL_ASSERT(__target, "store requires a non-null target");
  return store_t<::std::shared_ptr<::std::exception_ptr>>{{}, ::cuda::std::move(__target)};
}

//! @brief Store the active exception's message into a caller-owned buffer, allocation-free.
_CCCL_HOST_API inline auto store(::cuda::std::span<char> __target)
{
  return store_t<::cuda::std::span<char>>{{}, __target};
}

//! @brief Store the active exception's message into `*__target`, allocating; best effort.
_CCCL_HOST_API inline auto store(::std::string* __target)
{
  _CCCL_ASSERT(__target != nullptr, "store requires a non-null target");
  return store_t<::std::string*>{{}, __target};
}

//! @brief See @ref store. Shared-ownership form.
_CCCL_HOST_API inline auto store(::std::shared_ptr<::std::string> __target)
{
  _CCCL_ASSERT(__target, "store requires a non-null target");
  return store_t<::std::shared_ptr<::std::string>>{{}, ::cuda::std::move(__target)};
}

//! @brief Store an exception of dynamic type exactly `_E` into `*__target`; forward otherwise.
template <
  class _E,
  ::cuda::std::enable_if_t<::cuda::std::is_base_of_v<::std::exception, _E> && !::cuda::std::is_const_v<_E>, int> = 0>
_CCCL_HOST_API auto store(_E* __target)
{
  _CCCL_ASSERT(__target != nullptr, "store requires a non-null target");
  return store_t<_E*>{{}, __target};
}

//! @brief See @ref store. Shared-ownership form.
template <
  class _E,
  ::cuda::std::enable_if_t<::cuda::std::is_base_of_v<::std::exception, _E> && !::cuda::std::is_const_v<_E>, int> = 0>
_CCCL_HOST_API auto store(::std::shared_ptr<_E> __target)
{
  _CCCL_ASSERT(__target, "store requires a non-null target");
  return store_t<::std::shared_ptr<_E>>{::cuda::std::move(__target)};
}

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
// --- The policy protocol: two optional capabilities discovered by introspection ------------
//
// Each capability is one archetype alias + `_IsValidExpansion`. The exception hook is the named
// member `on_thrown(const std::exception*, source_location, Fn&)`; a raw callable with that
// signature is accepted too and is wrapped by `__normalize` into a named policy. Fn-independent
// probes use a throwaway `void (&)()`. `__hook_answer_t` IS the hook archetype -- one
// definition, both roles.

template <class _P, class _Fn>
using __named_hook_of _CCCL_NODEBUG = decltype(::cuda::std::declval<_P&>().on_thrown(
  ::cuda::std::declval<const ::std::exception*>(),
  ::cuda::std::declval<::cuda::std::source_location>(),
  ::cuda::std::declval<_Fn&>()));

template <class _P, class _Fn>
using __raw_hook_of _CCCL_NODEBUG = decltype(::cuda::std::declval<_P&>()(
  ::cuda::std::declval<const ::std::exception*>(),
  ::cuda::std::declval<::cuda::std::source_location>(),
  ::cuda::std::declval<_Fn&>()));

template <class _P, class _Fn>
inline constexpr bool __has_named_hook = ::cuda::std::_IsValidExpansion<__named_hook_of, _P, _Fn>::value;

template <class _P, class _Fn, class = void>
struct __exception_hook_impl
{};
template <class _P, class _Fn>
struct __exception_hook_impl<_P, _Fn, ::cuda::std::enable_if_t<__has_named_hook<_P, _Fn>>>
{
  using type _CCCL_NODEBUG = __named_hook_of<_P, _Fn>;
};
template <class _P, class _Fn>
struct __exception_hook_impl<
  _P,
  _Fn,
  ::cuda::std::enable_if_t<!__has_named_hook<_P, _Fn> && ::cuda::std::_IsValidExpansion<__raw_hook_of, _P, _Fn>::value>>
{
  using type _CCCL_NODEBUG = __raw_hook_of<_P, _Fn>;
};

template <class _P, class _Fn>
using __exception_hook_of _CCCL_NODEBUG = typename __exception_hook_impl<_P, _Fn>::type;

template <class _P, class _Fn = void (&)()>
inline constexpr bool __has_exception_hook =
  ::cuda::std::_IsValidExpansion<__exception_hook_of, ::cuda::std::remove_reference_t<_P>, _Fn>::value;

template <class _P, class _Fn = void (&)()>
using __hook_answer_t _CCCL_NODEBUG = __exception_hook_of<::cuda::std::remove_reference_t<_P>, _Fn>;

// Capability 1b: the claim protocol. A policy that selects on the active exception may expose
// `__claims(const std::exception*)`, answering whether its hook would take the exception
// (`__yes`), decline it (`__no`), or cannot tell from the funnel pointer alone (`__unknown`: a
// non-std exception the funnel cannot name, or a listed non-class type). Beside it,
// `__claimed(e, loc, fn)` is the hook body to run once the claim was answered `__yes`, so the
// selection is made once and a predicate is evaluated once. `|` and `*` ask the claim before
// invoking the arm: a `__no` sends the exception to the next arm by return, where the hook would
// have declined by `throw;`, at one unwind per declined arm. A claim marked pure
// (`__pure_claim_tag`) depends on the exception's type alone, so a composite may ask it ahead
// of its position; a predicate's claim is not pure and is asked only where the hook would have
// run, after the effects that precede it. The `__claim` enumeration itself is declared at the
// top of `sump`, since the predicate and translator policies answer it before
// this namespace opens.

template <class _P>
using __claims_of _CCCL_NODEBUG =
  decltype(::cuda::std::declval<_P&>().__claims(::cuda::std::declval<const ::std::exception*>()));

template <class _P>
inline constexpr bool __has_claim =
  ::cuda::std::_IsValidExpansion<__claims_of, ::cuda::std::remove_reference_t<_P>>::value;

// Whether asking the claim can throw: only a predicate's can, since a predicate is user code.
// Defined for every policy (true without a claim), and `__ask_claim` answers `__unknown` for a
// policy without one, so code that names neither `__claims` nor the trait's operand directly
// compiles inside generic lambdas, where nvcc 12.0 instantiates discarded constexpr branches.
template <class _P>
_CCCL_HOST_API constexpr bool __nothrow_claim_impl()
{
  if constexpr (__has_claim<_P>)
  {
    return noexcept(::cuda::std::declval<_P&>().__claims(::cuda::std::declval<const ::std::exception*>()));
  }
  else
  {
    return true;
  }
}

template <class _P>
inline constexpr bool __nothrow_claim = ::cuda::experimental::stf::sump::__nothrow_claim_impl<_P>();

template <class _P>
_CCCL_HOST_API _CCCL_FORCEINLINE __claim
__ask_claim(_P& __p, [[maybe_unused]] const ::std::exception* __exception) noexcept(__nothrow_claim<_P>)
{
  if constexpr (__has_claim<_P>)
  {
    return __p.__claims(__exception);
  }
  else
  {
    return __claim::__unknown;
  }
}

template <class _P>
using __pure_claim_tag_of _CCCL_NODEBUG = typename _P::__pure_claim_tag;

template <class _P>
inline constexpr bool __has_pure_claim =
  __has_claim<_P> && ::cuda::std::_IsValidExpansion<__pure_claim_tag_of, ::cuda::std::remove_reference_t<_P>>::value;

// Runs the hook body of a policy whose claim was answered `__yes`. Shaped like a policy so the
// answer interpreter reads its answer type the usual way.
template <class _P>
struct __claimed_view
{
  _P& __p_;

  template <class _Fn>
  _CCCL_HOST_API _CCCL_FORCEINLINE decltype(auto)
  on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    return __p_.__claimed(__exception, __loc, __fn);
  }
};

// Capability 2a: the success hook `p.on_success(R&&)` for a given result type.
template <class _P, class _R>
using __on_success_with_of _CCCL_NODEBUG = decltype(::cuda::std::declval<_P&>().on_success(::cuda::std::declval<_R>()));

template <class _P, class _R>
inline constexpr bool __has_on_success_with =
  ::cuda::std::_IsValidExpansion<__on_success_with_of, ::cuda::std::remove_reference_t<_P>, _R>::value;

// Capability 2b: the nullary success hook `p.on_success()` (the void-result channel).
template <class _P>
using __on_success_void_of _CCCL_NODEBUG = decltype(::cuda::std::declval<_P&>().on_success());

template <class _P>
inline constexpr bool __has_on_success_void =
  ::cuda::std::_IsValidExpansion<__on_success_void_of, ::cuda::std::remove_reference_t<_P>>::value;

// Capability 2c: the entry hook `p.on_enter()`, run once per attempt expression, before the
// callable and outside the policy's own catch. It answers nothing: it either admits the
// attempt or refuses it by throwing.
template <class _P>
using __on_enter_of _CCCL_NODEBUG = decltype(::cuda::std::declval<_P&>().on_enter());

template <class _P>
inline constexpr bool __has_on_enter =
  ::cuda::std::_IsValidExpansion<__on_enter_of, ::cuda::std::remove_reference_t<_P>>::value;

// Nothrow-ness of the entry hook, vacuously true when absent (two-step form: `&&` does not
// short-circuit template instantiation).
template <class _P, bool = __has_on_enter<_P>>
inline constexpr bool __on_enter_nothrow_v = true;

template <class _P>
inline constexpr bool __on_enter_nothrow_v<_P, true> =
  noexcept(::cuda::std::declval<::cuda::std::remove_reference_t<_P>&>().on_enter());

// A policy is anything exposing at least one capability (exception hook probed with a throwaway).
template <class _P>
inline constexpr bool __has_any_capability = __has_exception_hook<_P> || __has_on_success_void<_P>;

// Whether a type is one this header defines as an exception-sink policy, marked by the
// __exception_sink_tag member. This is what &/| require of at least one operand, so they do
// not hijack unrelated types.
template <class _P>
using __exception_sink_tag_of _CCCL_NODEBUG = typename _P::__exception_sink_tag;

template <class _P>
inline constexpr bool __is_exception_sink_v =
  ::cuda::std::_IsValidExpansion<__exception_sink_tag_of, ::cuda::std::remove_cvref_t<_P>>::value;

// Whether a policy's answer type is `nullval` -- it never returns from the exception path. The
// two-step form keeps `__hook_answer_t` from being named for a hookless policy: `&&` does not
// short-circuit template instantiation, so the answer is probed only in the `true` partial.
template <bool _HasHook, class _P, class _Fn>
inline constexpr bool __answers_nothing_impl = false;

template <class _P, class _Fn>
inline constexpr bool __answers_nothing_impl<true, _P, _Fn> =
  ::cuda::std::is_same_v<::cuda::std::remove_cvref_t<__hook_answer_t<_P, _Fn>>, nullval>;

template <class _P, class _Fn = void (&)()>
inline constexpr bool __answers_nothing = __answers_nothing_impl<__has_exception_hook<_P, _Fn>, _P, _Fn>;

// Whether a policy never passes an exception through: its exception path is nothrow -- the same
// computation that `operator<<`'s conditional noexcept uses. Passing through from `|` means
// throwing from that path, so a nothrow left side of `|` leaves the right unreachable.
template <class _P, class _Fn, bool = __has_named_hook<::cuda::std::remove_reference_t<_P>, _Fn>>
inline constexpr bool __hook_nothrow_v =
  noexcept(::cuda::std::declval<::cuda::std::remove_reference_t<_P>&>().on_thrown(
    ::cuda::std::declval<const ::std::exception*>(),
    ::cuda::std::declval<::cuda::std::source_location>(),
    ::cuda::std::declval<_Fn&>()));
template <class _P, class _Fn>
inline constexpr bool __hook_nothrow_v<_P, _Fn, false> =
  ::cuda::std::is_nothrow_invocable_v<::cuda::std::remove_reference_t<_P>&,
                                      const ::std::exception*,
                                      ::cuda::std::source_location,
                                      _Fn&>;

template <class _P, class _Fn = void (&)()>
inline constexpr bool __never_passes_through_v = __has_exception_hook<_P, _Fn> && __hook_nothrow_v<_P, _Fn>;

// Invoke the exception hook of a policy (`on_thrown`) or of a raw callable (its call operator).
template <class _P, class _Fn>
_CCCL_HOST_API _CCCL_FORCEINLINE decltype(auto)
__call_hook(_P& __p, const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn) noexcept(
  __hook_nothrow_v<_P, _Fn>)
{
  if constexpr (__has_named_hook<::cuda::std::remove_reference_t<_P>, _Fn>)
  {
    return __p.on_thrown(__exception, __loc, __fn);
  }
  else
  {
    return __p(__exception, __loc, __fn);
  }
}

// Former name of `__never_passes_through_v`.
template <class _P, class _Fn = void (&)()>
inline constexpr bool __exception_path_nothrow_v = __never_passes_through_v<_P, _Fn>;

// --- The code channel: a status operand ----------------------------------------------------
//
// A status is a value whose `status_traits` say whether it failed. A failing status is offered
// to the policy's code-channel hook `p.on_returned(status, source_location, Fn&)`, whose answers are
// those of the exception hook plus `fwd_t` (the status leaves unhandled; no exception is
// active, so passing through is a returned value, never a throw). A policy with only an
// exception hook is reached through the exception bridge below.

template <class _Status>
using __status_success_of _CCCL_NODEBUG = decltype(::cuda::experimental::stf::status_traits<_Status>::success());

// Whether `_Status` is a status: `status_traits<_Status>::success` is well-formed.
template <class _Status>
inline constexpr bool __is_status_v = ::cuda::std::_IsValidExpansion<__status_success_of, _Status>::value;

// The callable that legacy hooks receive for a past result: the status is already there, so
// "running the action again" yields it again.
template <class _Status>
struct __past_result
{
  _Status __status_;

  _CCCL_HOST_API _Status operator()() const noexcept
  {
    return __status_;
  }
};

template <class _P, class _Status, class _Fn>
using __status_hook_of _CCCL_NODEBUG = decltype(::cuda::std::declval<_P&>().on_returned(
  ::cuda::std::declval<_Status>(), ::cuda::std::declval<::cuda::std::source_location>(), ::cuda::std::declval<_Fn&>()));

// Capability 3: the code-channel hook.
template <class _P, class _Status, class _Fn>
inline constexpr bool __has_status_hook =
  ::cuda::std::_IsValidExpansion<__status_hook_of, ::cuda::std::remove_reference_t<_P>, _Status, _Fn>::value;

// Whether a policy reaches a status at all: natively, or through the bridge over its exception hook.
template <class _P, class _Status, class _Fn>
inline constexpr bool __has_status_path = __has_status_hook<_P, _Status, _Fn> || __has_exception_hook<_P, _Fn>;

// Nothrow-ness of the code channel. A policy with no path passes the status through by returning;
// the bridge is nothrow only over a nothrow hook and a nothrow exception construction.
template <class _P,
          class _Status,
          class _Fn,
          bool = __has_status_hook<_P, _Status, _Fn>,
          bool = __has_exception_hook<_P, _Fn>>
inline constexpr bool __status_path_nothrow_v = true;

template <class _P, class _Status, class _Fn, bool _HasHook>
inline constexpr bool __status_path_nothrow_v<_P, _Status, _Fn, true, _HasHook> =
  noexcept(::cuda::std::declval<::cuda::std::remove_reference_t<_P>&>().on_returned(
    ::cuda::std::declval<_Status>(),
    ::cuda::std::declval<::cuda::std::source_location>(),
    ::cuda::std::declval<_Fn&>()));

template <class _P, class _Status, class _Fn>
inline constexpr bool __status_path_nothrow_v<_P, _Status, _Fn, false, true> =
  __never_passes_through_v<_P, _Fn>
  && noexcept(::cuda::experimental::stf::status_traits<_Status>::to_exception(
    ::cuda::std::declval<_Status>(), ::cuda::std::declval<::cuda::std::source_location>()));

// Offer a failing status to a policy (defined with the answer interpretation below).
template <class _Status, bool _Final = true, class _P, class _Fn>
_CCCL_HOST_API __status_answer<_Status>
__offer_status(_P& __policy, _Status __status, ::cuda::std::source_location __loc, _Fn& __fn) noexcept(
  __status_path_nothrow_v<_P, _Status, _Fn>);

// --- Adapters: normalize the historical reactions into policies ----------------------------

// Success-hook forwarding shared by the single-policy wrappers (`__if_isa_t`,
// `__as_policy`, `__policy_pow`): both arities delegate to the wrapped policy. The outer
// `operator<<` enforces that the forwarded answer preserves the callable's expression type.
template <class _P>
struct __forwards_success
{
  _P __p_;

  template <class _R, ::cuda::std::enable_if_t<__has_on_success_with<_P, _R>, int> = 0>
  _CCCL_HOST_API decltype(auto) on_success(_R&& __r)
  {
    return __p_.on_success(::cuda::std::forward<_R>(__r));
  }

  template <class _Self = _P, ::cuda::std::enable_if_t<__has_on_success_void<_Self>, int> = 0>
  _CCCL_HOST_API decltype(auto) on_success()
  {
    return __p_.on_success();
  }

  template <class _Self = _P, ::cuda::std::enable_if_t<__has_on_enter<_Self>, int> = 0>
  _CCCL_HOST_API void on_enter() noexcept(__on_enter_nothrow_v<_P>)
  {
    __p_.on_enter();
  }
};

// `_A` claims `_B` when a `catch (const _A&)` clause would take a thrown `_B`: same type, or
// publicly derived. is_same covers non-class types (is_base_of_v<int, int> is false).
template <class _A, class _B>
inline constexpr bool __claims = ::cuda::std::is_same_v<_A, _B> || ::cuda::std::is_base_of_v<_A, _B>;

template <class _B, class... _As>
inline constexpr bool __claimed_by_any = (__claims<_As, _B> || ...);

// Intra-pack subsumption: reject when any listed type claims another (duplicates included).
// Message names the dead Derived entry.
template <class...>
inline constexpr bool __if_isa_pack_ok = true;

template <class _Head, class... _Tail>
inline constexpr bool __if_isa_pack_ok<_Head, _Tail...> =
  (!__claims<_Head, _Tail> && ...) && (!__claims<_Tail, _Head> && ...) && __if_isa_pack_ok<_Tail...>;

// `if_isa<E1, E2, ...>(p)`: run `p`'s exception path when the active exception matches ANY
// listed type by catch-clause rules (same or publicly derived), else decline: by a returned
// claim when `|` or `*` asks first, by rethrowing when invoked directly. The listed types may
// be anything catchable, std::exception heritage or not; matching is by re-observation, since
// a pack cannot expand into sibling catch clauses. Native C++ has no multi-type catch clause;
// this adds expressivity the language lacks. Policy parameter leads so the exception-type pack
// trails.
template <class _P, class... _Es>
struct __if_isa_t
    : basic_sink<__if_isa_t<_P, _Es...>>
    , __forwards_success<_P>
{
  static constexpr unsigned __domain       = __on_thrown & _P::__domain;
  static constexpr bool __produces_value   = _P::__produces_value;
  static constexpr bool __selects_thrown   = true;
  static constexpr bool __selects_returned = _P::__selects_returned;

  using __pure_claim_tag _CCCL_NODEBUG = void;

  // The claim is decided by the funnel pointer alone when every listed type is a class and the
  // active exception is std-derived; otherwise unknown, and the hook re-observes. A guard over a
  // hookless policy has no hook to claim for, so it has no claim either.
  template <class _Self = _P, ::cuda::std::enable_if_t<__has_exception_hook<_Self>, int> = 0>
  _CCCL_HOST_API __claim __claims([[maybe_unused]] const ::std::exception* __exception) const noexcept
  {
    if constexpr ((::cuda::std::is_class_v<_Es> && ...))
    {
      if (__exception)
      {
        return ((dynamic_cast<const _Es*>(__exception) != nullptr) || ...) ? __claim::__yes : __claim::__no;
      }
    }
    return __claim::__unknown;
  }

  template <class _Fn, class _Self = _P, ::cuda::std::enable_if_t<__has_exception_hook<_Self>, int> = 0>
  _CCCL_HOST_API _CCCL_FORCEINLINE decltype(auto)
  __claimed(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    return ::cuda::experimental::stf::sump::__call_hook(this->__p_, __exception, __loc, __fn);
  }

  // Does the active exception match any listed type? A recursive ladder of re-observations;
  // the binding must be named for the no-exceptions expansion of _CCCL_CATCH.
  template <class _E0, class... _Rest>
  _CCCL_HOST_API static bool __matches_active(const ::std::exception* __e)
  {
    // Fast path: for a class target and a std-derived active exception, the funnel pointer
    // decides via dynamic_cast -- no rethrow. (dynamic_cast agrees with catch matching:
    // ambiguous or non-public bases yield null, and a catch clause would not match either.)
    if constexpr (::cuda::std::is_class_v<_E0>)
    {
      if (__e)
      {
        if (dynamic_cast<const _E0*>(__e))
        {
          return true;
        }
        if constexpr (sizeof...(_Rest) > 0)
        {
          return __matches_active<_Rest...>(__e);
        }
        else
        {
          return false;
        }
      }
    }
    // Slow path: a non-class target, or a non-std active exception -- re-observe.
    _CCCL_TRY
    {
      _CCCL_RETHROW;
    }
    _CCCL_CATCH ([[maybe_unused]] const _E0& __match)
    {
      return true;
    }
    _CCCL_CATCH_ALL
    {
      if constexpr (sizeof...(_Rest) > 0)
      {
        return __matches_active<_Rest...>(__e);
      }
      else
      {
        return false;
      }
    }
  }

  template <class _Fn, class _Self = _P, ::cuda::std::enable_if_t<__has_exception_hook<_Self>, int> = 0>
  _CCCL_HOST_API _CCCL_FORCEINLINE decltype(auto)
  on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    if (__matches_active<_Es...>(__exception))
    {
      // A matching non-std exception still reaches `_P` as a null pointer, per the funnel.
      return ::cuda::experimental::stf::sump::__call_hook(this->__p_, __exception, __loc, __fn);
    }
    _CCCL_RETHROW; // decline: no listed type claims the active exception
  }

  // A type selector has nothing to match on the code channel: the status passes through.
  template <class _Status, class _Fn>
  _CCCL_HOST_API fwd_t on_returned(const _Status, const ::cuda::std::source_location, _Fn&) const noexcept
  {
    return {};
  }
};

// Intra-pack duplicates are dead for exact matching; cone relations are fine (Base and
// Derived may both be listed, each matching only its own dynamic type).
template <class...>
inline constexpr bool __if_monomorphic_pack_ok = true;

template <class _Head, class... _Tail>
inline constexpr bool __if_monomorphic_pack_ok<_Head, _Tail...> =
  (!::cuda::std::is_same_v<_Head, _Tail> && ...) && __if_monomorphic_pack_ok<_Tail...>;

// Is `_B` textually one of `_As...`? The exact-guard analogue of `__claimed_by_any`.
template <class _B, class... _As>
inline constexpr bool __listed_exactly = (::cuda::std::is_same_v<_As, _B> || ...);

// `if_monomorphic<E1, E2, ...>(p)`: run `p`'s exception path when the active exception's
// DYNAMIC type is exactly one of the listed types, else decline by rethrowing. Monomorphic
// where `if_isa` is polymorphic: derived types do not match, so a handler accepts a type
// without inheriting its cone. Matching reads typeid through the std::exception funnel, so
// listed types must derive std::exception (enforced by the factory); a non-std active
// exception (null funnel) always declines.
template <class _P, class... _Es>
struct __if_monomorphic_t
    : basic_sink<__if_monomorphic_t<_P, _Es...>>
    , __forwards_success<_P>
{
  static constexpr unsigned __domain       = __on_thrown & _P::__domain;
  static constexpr bool __produces_value   = _P::__produces_value;
  static constexpr bool __selects_thrown   = true;
  static constexpr bool __selects_returned = _P::__selects_returned;

  using __pure_claim_tag _CCCL_NODEBUG = void;

  // Exact matching reads typeid through the funnel, so the claim is always decided: a null
  // funnel is a non-std exception, which this guard declines. Hookless guards have no claim.
  template <class _Self = _P, ::cuda::std::enable_if_t<__has_exception_hook<_Self>, int> = 0>
  _CCCL_HOST_API __claim __claims(const ::std::exception* __exception) const noexcept
  {
    return (__exception != nullptr && ((typeid(*__exception) == typeid(_Es)) || ...)) ? __claim::__yes : __claim::__no;
  }

  template <class _Fn, class _Self = _P, ::cuda::std::enable_if_t<__has_exception_hook<_Self>, int> = 0>
  _CCCL_HOST_API _CCCL_FORCEINLINE decltype(auto)
  __claimed(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    return ::cuda::experimental::stf::sump::__call_hook(this->__p_, __exception, __loc, __fn);
  }

  template <class _Fn, class _Self = _P, ::cuda::std::enable_if_t<__has_exception_hook<_Self>, int> = 0>
  _CCCL_HOST_API _CCCL_FORCEINLINE decltype(auto)
  on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    if (__claims(__exception) == __claim::__yes)
    {
      return ::cuda::experimental::stf::sump::__call_hook(this->__p_, __exception, __loc, __fn);
    }
    _CCCL_RETHROW; // decline: the active exception's dynamic type is not listed
  }

  // A type selector has nothing to match on the code channel: the status passes through.
  template <class _Status, class _Fn>
  _CCCL_HOST_API fwd_t on_returned(const _Status, const ::cuda::std::source_location, _Fn&) const noexcept
  {
    return {};
  }
};

// Tags a raw capability-bearing callable so normal forms are uniformly sink-typed.
// Forwards every capability it wraps; adds none. Storage follows the `subst_t<_R>`
// convention: an lvalue reaction is held by reference, an rvalue moved in.
template <class _P>
struct __as_policy
    : basic_sink<__as_policy<_P>>
    , __forwards_success<_P>
{
  template <class _Fn, class _Self = _P, ::cuda::std::enable_if_t<__has_exception_hook<_Self>, int> = 0>
  _CCCL_HOST_API _CCCL_FORCEINLINE decltype(auto)
  on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    return ::cuda::experimental::stf::sump::__call_hook(this->__p_, __exception, __loc, __fn);
  }
};

// Normalize any reaction into a policy object, returned by value (first match wins). A
// value stored inside carries its own ref-ness (e.g. subst_t<int&> for a reference result).
// Every normal form is sink-tagged: raw capability-bearing callables wrap in `__as_policy`.
template <class _R>
_CCCL_HOST_API auto __normalize(_R&& __r)
{
  using _P = ::cuda::std::remove_cvref_t<_R>;
  if constexpr (__is_exception_sink_v<_P>)
  {
    // Already sink-tagged (named policies, composites, adapters, noop, ...).
    return static_cast<_P>(::cuda::std::forward<_R>(__r));
  }
  else if constexpr (__has_any_capability<_P>)
  {
    // Raw callable with a capability: tag it so identity elimination and &/| stay ADL-findable.
    return __as_policy<_R>{{}, {::cuda::std::forward<_R>(__r)}};
  }
  else
  {
    return subst_t<_R>{{}, ::cuda::std::forward<_R>(__r)};
  }
}

// The type `__normalize` would produce for `_R`. After `__as_policy`, every normal form is
// sink-tagged, so identity elimination fires for every operand (ADDENDUM-1 §A.5 superseded).
template <class _R>
using __normalized_t _CCCL_NODEBUG = decltype(::cuda::experimental::stf::sump::__normalize(::cuda::std::declval<_R>()));

template <class _R>
inline constexpr bool __normalizes_to_exception_sink_v = __is_exception_sink_v<__normalized_t<_R>>;

// Success-hook forwarding shared by the `&` and `|` composites: rightmost-wins. The outer
// `operator<<` enforces that the selected hook preserves the callable's expression type. The
// exception hook -- where the two composites differ -- lives in the derived types.
template <class _L, class _R>
struct __composite_hooks
{
  _L __l_;
  _R __r_;

  template <class _Rr,
            ::cuda::std::enable_if_t<__has_on_success_with<_R, _Rr> || __has_on_success_with<_L, _Rr>, int> = 0>
  _CCCL_HOST_API decltype(auto) on_success(_Rr&& __r)
  {
    if constexpr (__has_on_success_with<_R, _Rr>)
    {
      return __r_.on_success(::cuda::std::forward<_Rr>(__r));
    }
    else
    {
      return __l_.on_success(::cuda::std::forward<_Rr>(__r));
    }
  }

  template <class _LL                                                                               = _L,
            class _RR                                                                               = _R,
            ::cuda::std::enable_if_t<__has_on_success_void<_RR> || __has_on_success_void<_LL>, int> = 0>
  _CCCL_HOST_API decltype(auto) on_success()
  {
    if constexpr (__has_on_success_void<_R>)
    {
      return __r_.on_success();
    }
    else
    {
      return __l_.on_success();
    }
  }

  // Entry gates run left to right: each side may refuse the attempt before it starts.
  template <class _LL = _L, class _RR = _R, ::cuda::std::enable_if_t<__has_on_enter<_LL> || __has_on_enter<_RR>, int> = 0>
  _CCCL_HOST_API void on_enter() noexcept(__on_enter_nothrow_v<_L> && __on_enter_nothrow_v<_R>)
  {
    if constexpr (__has_on_enter<_L>)
    {
      __l_.on_enter();
    }
    if constexpr (__has_on_enter<_R>)
    {
      __r_.on_enter();
    }
  }
};

// The sequencing composite `_L & _R`: on the exception path run `_L` then `_R`. The last answer
// given decides: `_R`'s answer if it has one, else `_L`'s. The left side may not choose a value
// (subst, defer, as_expected, retry, a converter): `&` would discard or override it, which is
// never what the author meant; the value-producing policy goes on the right, or into a `|`.
template <class _L, class _R>
struct __policy_and
    : basic_sink<__policy_and<_L, _R>>
    , __composite_hooks<_L, _R>
{
  // `&` stops at the left's fwd, so it treats only the channels both sides treat.
  static constexpr unsigned __domain       = _L::__domain & _R::__domain;
  static constexpr bool __needs_future     = _L::__needs_future || _R::__needs_future;
  static constexpr bool __diverges         = __never_passes_through_v<_L> && _R::__diverges;
  static constexpr bool __produces_value   = _L::__produces_value || _R::__produces_value;
  static constexpr bool __selects_thrown   = _L::__selects_thrown || _R::__selects_thrown;
  static constexpr bool __selects_returned = _L::__selects_returned || _R::__selects_returned;

  // A code-channel selector never returns on the exception channel (it passes through by
  // rethrowing) but may handle a status, so the right side is reachable there.
  static_assert(!__answers_nothing<_L> || _L::__selects_returned,
                "policies after a never-returning policy are unreachable");
  static_assert(!_L::__produces_value,
                "the left side of & chooses a value (subst, as_expected, defer, retry, a converter) that & would "
                "discard or override; put the value-producing policy on the right, or use | for a fallback");

  // Present iff either side has a hook. `_L` fires for its effect (it cannot choose a value, see
  // the assertion above), then `_R` answers; `_R`'s answer is the composite's. With no `_R` hook
  // the composite answers `void`, Nothing, which as the whole policy resumes with the default.
  template <class _Fn,
            class _LL                                                                             = _L,
            class _RR                                                                             = _R,
            ::cuda::std::enable_if_t<__has_exception_hook<_LL> || __has_exception_hook<_RR>, int> = 0>
  _CCCL_HOST_API _CCCL_FORCEINLINE decltype(auto)
  on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    if constexpr (__has_exception_hook<_L>)
    {
      static_cast<void>(::cuda::experimental::stf::sump::__call_hook(this->__l_, __exception, __loc, __fn)); // an
                                                                                                             // effect;
                                                                                                             // the
                                                                                                             // right
                                                                                                             // decides
    }
    if constexpr (__has_exception_hook<_R>)
    {
      return ::cuda::experimental::stf::sump::__call_hook(this->__r_, __exception, __loc, __fn);
    }
  }

  // The sequence's claim is its first element's: a first element that declines declines the
  // whole sequence before anything has run, and it is the only element that runs nothing before
  // deciding. A later selector is asked in its own position, after the effects before it.
  template <class _LL = _L, ::cuda::std::enable_if_t<__has_claim<_LL>, int> = 0>
  _CCCL_HOST_API __claim __claims(const ::std::exception* __exception) noexcept(__nothrow_claim<_LL>)
  {
    return this->__l_.__claims(__exception);
  }

  template <class _Fn, class _LL = _L, ::cuda::std::enable_if_t<__has_claim<_LL>, int> = 0>
  _CCCL_HOST_API _CCCL_FORCEINLINE decltype(auto)
  __claimed(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    static_cast<void>(this->__l_.__claimed(__exception, __loc, __fn));
    if constexpr (__has_exception_hook<_R>)
    {
      return ::cuda::experimental::stf::sump::__call_hook(this->__r_, __exception, __loc, __fn);
    }
  }

  // The code channel, as on the exception channel: `_L` runs first, and a status it passes
  // through leaves the composite without reaching `_R` (which is what makes `when(gate)(p)` a
  // gate); otherwise `_R` answers. A throw from either side ends the matter.
  template <
    class _Status,
    class _Fn,
    class _LL                                                                                                   = _L,
    class _RR                                                                                                   = _R,
    ::cuda::std::enable_if_t<__has_status_path<_LL, _Status, _Fn> || __has_status_path<_RR, _Status, _Fn>, int> = 0>
  _CCCL_HOST_API __status_answer<_Status> on_returned(
    const _Status __status,
    const ::cuda::std::source_location __loc,
    _Fn& __fn) noexcept(__status_path_nothrow_v<_L, _Status, _Fn> && __status_path_nothrow_v<_R, _Status, _Fn>)
  {
    if constexpr (__has_status_path<_L, _Status, _Fn>)
    {
      const __status_answer<_Status> __left =
        ::cuda::experimental::stf::sump::__offer_status<_Status, false>(this->__l_, __status, __loc, __fn);
      if (__left.__passed_)
      {
        return __left;
      }
    }
    if constexpr (__has_status_path<_R, _Status, _Fn>)
    {
      return ::cuda::experimental::stf::sump::__offer_status<_Status>(this->__r_, __status, __loc, __fn);
    }
    else
    {
      return {::cuda::experimental::stf::status_traits<_Status>::success(), false};
    }
  }
};

template <class _L, class _R>
inline constexpr bool __has_pure_claim<__policy_and<_L, _R>> = __has_pure_claim<_L>;

// Forward declaration: `|` and `*` reuse this for arm answer interpretation (defined below).
template <class _Expr, class _P, class _Fn>
_CCCL_HOST_API _CCCL_FORCEINLINE _Expr
__interpret_answer(_P& __policy, const ::std::exception* __exception, ::cuda::std::source_location __loc, _Fn& __fn);

// The answer type of `|` and `*` is fixed by the callable alone: the callable's result. The
// composites below spell it as their declared return type
// rather than `decltype(auto)`. The difference matters for the capability probes
// (`__has_exception_hook`, `__hook_answer_t`), which call a hook with the `void (&)()` archetype:
// a deduced return type forces the body to be instantiated under that archetype, and the body's
// `__interpret_answer<void>` of a value-answering arm is a hard static_assert, not a substitution
// failure. With the type declared, the probe reads the declaration and the body is instantiated
// only at a real guard. Without this, `notify & (if_isa<E>(subst(1)) | subst(2))` and any
// three-arm `a | b | subst(v)` fail to compile while the same alternation outermost compiles.
template <class _Fn>
using __composite_answer_t _CCCL_NODEBUG = decltype(::cuda::std::declval<_Fn&>()());

// The left arm of `|` provably starves the right when both are if_isa wrappers, the left's
// guard list claims every type the right lists, and the left's inner policy never declines a
// claimed exception. Sound and incomplete, like every dead-code theorem here: nested
// composites and raw guards escape the pattern; an inner policy that can decline (nothrow
// test fails) keeps the right arm live.
template <class _L, class _R>
inline constexpr bool __right_arm_starved = false;

template <class _P1, class... _As, class _P2, class... _Bs>
inline constexpr bool __right_arm_starved<__if_isa_t<_P1, _As...>, __if_isa_t<_P2, _Bs...>> =
  __never_passes_through_v<_P1> && (__claimed_by_any<_Bs, _As...> && ...);

// A cone on the left starves an exact entry inside it on the right; an exact entry on the
// left starves only its own repetitions. The converse (exact left, cone right) never starves:
// the cone always has more members.
template <class _P1, class... _As, class _P2, class... _Bs>
inline constexpr bool __right_arm_starved<__if_isa_t<_P1, _As...>, __if_monomorphic_t<_P2, _Bs...>> =
  __never_passes_through_v<_P1> && (__claimed_by_any<_Bs, _As...> && ...);

template <class _P1, class... _As, class _P2, class... _Bs>
inline constexpr bool __right_arm_starved<__if_monomorphic_t<_P1, _As...>, __if_monomorphic_t<_P2, _Bs...>> =
  __never_passes_through_v<_P1> && (__listed_exactly<_Bs, _As...> && ...);

// The alternation composite `_L | _R`: `_L` claims first; if it declines, `_R` handles the
// original exception. A left arm that selects on the exception (a type guard, a translator, a
// predicate, or a composite headed by one) is asked for its claim before it is invoked, so its
// decline is a returned `__no` and `_R` runs with the funnel pointer already in hand; any other
// decline is a `throw;`, caught once here and re-observed for `_R`. Each arm is called at the
// uniform 3-arg shape; acceptance is interpreted at `decltype(fn())`.
template <class _L, class _R>
struct __policy_or
    : basic_sink<__policy_or<_L, _R>>
    , __composite_hooks<_L, _R>
{
  static constexpr unsigned __domain       = _L::__domain | _R::__domain;
  static constexpr bool __needs_future     = _L::__needs_future || _R::__needs_future;
  static constexpr bool __produces_value   = _L::__produces_value || _R::__produces_value;
  static constexpr bool __selects_thrown   = _L::__selects_thrown || _R::__selects_thrown;
  static constexpr bool __selects_returned = _L::__selects_returned || _R::__selects_returned;

  static_assert(__has_exception_hook<_L> && __has_exception_hook<_R>,
                "both sides of | must answer the exception path (have an exception hook)");
  static_assert(!__never_passes_through_v<_L>,
                "the left policy never passes through; alternatives after it are unreachable");
  static_assert(!_L::__diverges,
                "the left policy always diverges (unwind, abort, terminate); alternatives after it are unreachable");
  static_assert(!__right_arm_starved<_L, _R>,
                "the left type guard already claims every exception type the right arm lists; "
                "the right alternative is unreachable");

  template <class _Fn,
            class _LL                                                                             = _L,
            class _RR                                                                             = _R,
            ::cuda::std::enable_if_t<__has_exception_hook<_LL> && __has_exception_hook<_RR>, int> = 0>
  _CCCL_HOST_API _CCCL_FORCEINLINE __composite_answer_t<_Fn>
  on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    // A selecting left arm is asked first. `__no` is the decline, by return: the right arm runs
    // with the same funnel pointer and nothing is thrown. `__yes` runs the arm's hook body past
    // its selection. `__unknown` (a non-std exception, or a non-class listed type) takes the
    // general path, where the arm re-observes and declines by rethrowing.
    [[maybe_unused]] bool __use_claimed = false; // NOLINT(misc-const-correctness): set only when the arm has a claim
    if constexpr (__has_claim<_L>)
    {
      __claim __c = __claim::__unknown;
      if constexpr (__nothrow_claim<_L>)
      {
        __c = this->__l_.__claims(__exception);
      }
      else
      {
        // A predicate that throws is a hook that throws, which is the forward: the right arm
        // sees the predicate's exception, as it does when the predicate runs inside the hook.
        _CCCL_TRY
        {
          __c = this->__l_.__claims(__exception);
        }
        _CCCL_CATCH (const ::std::exception& __e)
        {
          return __right(&__e, __loc, __fn);
        }
        _CCCL_CATCH_ALL
        {
          return __right(nullptr, __loc, __fn);
        }
      }
      if (__c == __claim::__no)
      {
        return __right(__exception, __loc, __fn);
      }
      __use_claimed = (__c == __claim::__yes);
    }

    // Typed catch clauses on this try: a declined exception is caught once, with its
    // `std::exception` funnel pointer recovered by the clause itself, instead of caught by a
    // catch-all, rethrown, and caught again to recover it. One unwind per declined arm
    // instead of two. No lambdas here: with the hooks inlined, a lambda-free body lets the
    // compiler keep the policy, the location and the callable in registers on the path
    // where nothing throws, which brings a composite guard to the same code as a hand-written
    // try/catch.
    _CCCL_TRY
    {
      if constexpr (__has_claim<_L>)
      {
        if (__use_claimed)
        {
          __claimed_view<_L> __claimed_left{this->__l_};
          return __answer<_Fn>(__claimed_left, __exception, __loc, __fn);
        }
      }
      return __answer<_Fn>(this->__l_, __exception, __loc, __fn);
    }
    _CCCL_CATCH (const ::std::exception& __e)
    {
      return __right(&__e, __loc, __fn);
    }
    _CCCL_CATCH_ALL
    {
      return __right(nullptr, __loc, __fn);
    }
  }

  // The code channel: `_L` gets first claim; a status it passes through goes to `_R`. Passing
  // through is a returned answer here, so there is nothing to re-observe.
  template <class _Status, class _Fn>
  _CCCL_HOST_API __status_answer<_Status> on_returned(
    const _Status __status,
    const ::cuda::std::source_location __loc,
    _Fn& __fn) noexcept(__status_path_nothrow_v<_L, _Status, _Fn> && __status_path_nothrow_v<_R, _Status, _Fn>)
  {
    const __status_answer<_Status> __left =
      ::cuda::experimental::stf::sump::__offer_status<_Status>(this->__l_, __status, __loc, __fn);
    if (!__left.__passed_)
    {
      return __left;
    }
    // The status as the left passed it, which a re-running policy may have replaced.
    return ::cuda::experimental::stf::sump::__offer_status<_Status>(this->__r_, __left.__value_, __loc, __fn);
  }

  // The alternation's own claim, so it can head a larger `|` or `*`: yes if either arm claims,
  // no if both decline, unknown otherwise. Only when both arms' claims are pure, since the
  // composite asks ahead of position; `__claimed` then takes the general path, where the arms'
  // type tests are repeated at the price of a dynamic_cast each, not of an unwind.
  template <class _LL                                                                     = _L,
            class _RR                                                                     = _R,
            ::cuda::std::enable_if_t<__has_pure_claim<_LL> && __has_pure_claim<_RR>, int> = 0>
  _CCCL_HOST_API __claim
  __claims(const ::std::exception* __exception) noexcept(__nothrow_claim<_LL> && __nothrow_claim<_RR>)
  {
    const __claim __l = this->__l_.__claims(__exception);
    if (__l == __claim::__yes)
    {
      return __claim::__yes;
    }
    const __claim __r = this->__r_.__claims(__exception);
    if (__r == __claim::__yes)
    {
      return __claim::__yes;
    }
    return (__l == __claim::__no && __r == __claim::__no) ? __claim::__no : __claim::__unknown;
  }

  template <class _Fn,
            class _LL                                                                     = _L,
            class _RR                                                                     = _R,
            ::cuda::std::enable_if_t<__has_pure_claim<_LL> && __has_pure_claim<_RR>, int> = 0>
  _CCCL_HOST_API _CCCL_FORCEINLINE __composite_answer_t<_Fn>
  __claimed(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    return this->on_thrown(__exception, __loc, __fn);
  }

private:
  // One arm's answer at the composite's answer type.
  template <class _Fn, class _Arm>
  _CCCL_HOST_API static _CCCL_FORCEINLINE __composite_answer_t<_Fn>
  __answer(_Arm& __arm, const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    using _Raw = decltype(__fn());
    return ::cuda::experimental::stf::sump::__interpret_answer<_Raw>(__arm, __exception, __loc, __fn);
  }

  template <class _Fn>
  _CCCL_HOST_API _CCCL_FORCEINLINE __composite_answer_t<_Fn>
  __right(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    return __answer<_Fn>(this->__r_, __exception, __loc, __fn);
  }
};

template <class _L, class _R>
inline constexpr bool __has_pure_claim<__policy_or<_L, _R>> = __has_pure_claim<_L> && __has_pure_claim<_R>;

// `p * n`: behaviorally the n-fold `|` of p with itself. One stored policy, invoked up to n
// times; a selecting policy is asked for its claim before each repetition exactly as
// `__policy_or` asks its left arm, and otherwise the active exception is caught once per
// iteration exactly as `__policy_or` does between arms. `n == 0` declines immediately (the empty
// fold is fwd). The stored policy's hook is invoked up to n times; with the inventory now
// stateless this needs no copying -- user-defined policies should likewise tolerate re-invocation.
template <class _P>
struct __policy_pow
    : basic_sink<__policy_pow<_P>>
    , __forwards_success<_P>
{
  static constexpr unsigned __domain       = _P::__domain;
  static constexpr bool __needs_future     = _P::__needs_future;
  static constexpr bool __produces_value   = _P::__produces_value;
  static constexpr bool __selects_thrown   = _P::__selects_thrown;
  static constexpr bool __selects_returned = _P::__selects_returned;

  int __n_;

  static_assert(__has_exception_hook<_P>,
                "the repeated policy must answer the exception path (have an exception hook)");
  static_assert(!__never_passes_through_v<_P>,
                "the repeated policy never passes through; repetitions after the first are unreachable");
  static_assert(!_P::__diverges,
                "the repeated policy always diverges (unwind, abort, terminate); repetitions after the first are "
                "unreachable");

  // maybe_unused: `retry`'s loop reads neither the exception nor the location.
  template <class _Fn>
  _CCCL_HOST_API _CCCL_FORCEINLINE __composite_answer_t<_Fn>
  on_thrown([[maybe_unused]] const ::std::exception* __exception,
            [[maybe_unused]] const ::cuda::std::source_location __loc,
            _Fn& __fn)
  {
    using _Expr = decltype(__fn());
    if (__n_ == 0)
    {
      _CCCL_RETHROW; // empty fold: decline with the still-active exception
    }

    if constexpr (::cuda::std::is_same_v<_P, retry_t>)
    {
      // `retry` never reads the exception, so its repetition loops: the recursion below would
      // buy it nothing but a stack frame per failed attempt.
      // maybe_unused: referenced only inside _CCCL_CATCH_ALL, which the device pass expands to a
      // discarded branch; CTK <= 12.9's cudafe then reports #177.
      // NOLINTNEXTLINE(misc-const-correctness) -- decremented in the catch arm, which some instantiations never reach
      for ([[maybe_unused]] int __left = __n_;;)
      {
        _CCCL_TRY
        {
          return __fn();
        }
        _CCCL_CATCH_ALL
        {
          if (--__left == 0)
          {
            _CCCL_RETHROW;
          }
        }
      }
      _CCCL_UNREACHABLE();
    }
    else
    {
      // Recurse inside the catch so the exception pointer the clause recovered stays alive for
      // the next arm (same lifetime rule as `__policy_or`); typed clauses catch once per arm. The recursion is bounded:
      // `__left` decreases every level and `__left == 1` declines by rethrowing. gcc 14.3+/15's -Winfinite-recursion is
      // blind to exceptional exits and misreads instantiations whose only normal returns are the recursive calls (e.g.
      // a never-returning repeated policy).
      _CCCL_DIAG_PUSH
      _CCCL_DIAG_SUPPRESS_GCC("-Wpragmas") // gcc < 12 does not know the warning below; without this
                                           // line the unknown name itself trips -Werror=pragmas
      _CCCL_DIAG_SUPPRESS_GCC("-Winfinite-recursion")
      const auto __go = [&](auto& __self, const ::std::exception* __cur, int __left) -> _Expr {
        // A selecting policy is asked before each repetition. A type-based (pure) claim that says
        // no would say no to every repetition, so the whole repetition declines at once; a
        // predicate's no declines this repetition only, since the predicate may have state.
        [[maybe_unused]] bool __use_claimed = false; // NOLINT(misc-const-correctness): set only when the arm has a
                                                     // claim
        if constexpr (__has_claim<_P>)
        {
          __claim __c = __claim::__unknown;
          if constexpr (__nothrow_claim<_P>)
          {
            __c = ::cuda::experimental::stf::sump::__ask_claim(this->__p_, __cur);
          }
          else
          {
            // A throwing predicate declines this repetition with its own exception, as a throw
            // from the hook does below.
            _CCCL_TRY
            {
              __c = ::cuda::experimental::stf::sump::__ask_claim(this->__p_, __cur);
            }
            _CCCL_CATCH (const ::std::exception& __e)
            {
              if (__left == 1)
              {
                _CCCL_RETHROW;
              }
              return __self(__self, &__e, __left - 1);
            }
            _CCCL_CATCH_ALL
            {
              if (__left == 1)
              {
                _CCCL_RETHROW;
              }
              return __self(__self, nullptr, __left - 1);
            }
          }
          if (__c == __claim::__no)
          {
            if constexpr (__has_pure_claim<_P>)
            {
              _CCCL_RETHROW;
            }
            else
            {
              if (__left == 1)
              {
                _CCCL_RETHROW;
              }
              return __self(__self, __cur, __left - 1);
            }
          }
          __use_claimed = (__c == __claim::__yes);
        }
        _CCCL_TRY
        {
          if constexpr (__has_claim<_P>)
          {
            if (__use_claimed)
            {
              __claimed_view<_P> __claimed_policy{this->__p_};
              return ::cuda::experimental::stf::sump::__interpret_answer<_Expr>(__claimed_policy, __cur, __loc, __fn);
            }
          }
          return ::cuda::experimental::stf::sump::__interpret_answer<_Expr>(this->__p_, __cur, __loc, __fn);
        }
        _CCCL_CATCH (const ::std::exception& __e)
        {
          if (__left == 1)
          {
            _CCCL_RETHROW;
          }
          return __self(__self, &__e, __left - 1);
        }
        _CCCL_CATCH_ALL
        {
          if (__left == 1)
          {
            _CCCL_RETHROW;
          }
          return __self(__self, nullptr, __left - 1);
        }
      };
      return __go(__go, __exception, __n_);
      _CCCL_DIAG_POP
    }
  }

  // The repetition's claim is the repeated policy's, when pure: a no is a no for every
  // repetition.
  template <class _PP = _P, ::cuda::std::enable_if_t<__has_pure_claim<_PP>, int> = 0>
  _CCCL_HOST_API __claim __claims(const ::std::exception* __exception) noexcept(__nothrow_claim<_PP>)
  {
    return this->__p_.__claims(__exception);
  }

  template <class _Fn, class _PP = _P, ::cuda::std::enable_if_t<__has_pure_claim<_PP>, int> = 0>
  _CCCL_HOST_API _CCCL_FORCEINLINE __composite_answer_t<_Fn>
  __claimed(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    return this->on_thrown(__exception, __loc, __fn);
  }

  // The code channel: offer the status up to `__n_` times while it passes through; `n == 0`
  // passes it through at once.
  template <class _Status, class _Fn>
  _CCCL_HOST_API __status_answer<_Status>
  on_returned(const _Status __status,
              const ::cuda::std::source_location __loc,
              _Fn& __fn) noexcept(__status_path_nothrow_v<_P, _Status, _Fn>)
  {
    _Status __latest = __status;
    for (int __i = 0; __i < __n_; ++__i)
    {
      const __status_answer<_Status> __answer =
        ::cuda::experimental::stf::sump::__offer_status<_Status>(this->__p_, __latest, __loc, __fn);
      if (!__answer.__passed_)
      {
        return __answer;
      }
      __latest = __answer.__value_;
    }
    return {__latest, true};
  }
};

template <class _P>
inline constexpr bool __has_pure_claim<__policy_pow<_P>> = __has_pure_claim<_P>;

// --- The conversion law (SPEC-ADDENDUM-7 commit 4) -----------------------------------------
//
// One law at three horizons: value-preserving conversions only. Enforced here at compile time
// for concrete policies; the erased sink enforces the same law by type range at first use and
// by the actual value at first throw. Integrals convert when the destination's range contains
// the source's; anything arithmetic converts to floating (precision loss is tolerated where
// range loss is not); floating never converts to integral; non-arithmetic pairs follow the
// ordinary implicit-conversion rules. When narrowing is intended, write the conversion in the
// policy -- subst(0xffffffffu), not subst(-1) -- so the intent is visible at the callsite.

template <class _T, bool = ::cuda::std::is_enum_v<_T>>
struct __integral_base
{
  using type _CCCL_NODEBUG = _T;
};
template <class _T>
struct __integral_base<_T, true>
{
  using type _CCCL_NODEBUG = ::cuda::std::underlying_type_t<_T>;
};

template <class _From, class _To>
_CCCL_HOST_API constexpr bool __value_preserving_impl()
{
  using _F = typename __integral_base<::cuda::std::remove_cvref_t<_From>>::type;
  using _T = ::cuda::std::remove_cvref_t<_To>;
  if constexpr (!::cuda::std::is_arithmetic_v<_F> || !::cuda::std::is_arithmetic_v<_T>
                || ::cuda::std::is_floating_point_v<_T>)
  {
    // Non-arithmetic pairs: the is_convertible baseline is the whole law. A floating target:
    // precision loss is tolerated where range loss is not.
    return true;
  }
  else if constexpr (::cuda::std::is_floating_point_v<_F>)
  {
    return false; // floating never converts to integral
  }
  else
  {
    // Integral range containment, sign-aware. A signed source holds negatives an unsigned
    // destination cannot; equal signedness compares widths; unsigned-to-signed needs strictly
    // more width to cover the source's maximum.
    constexpr bool __f_signed = ::cuda::std::is_signed_v<_F>;
    constexpr bool __t_signed = ::cuda::std::is_signed_v<_T>;
    if constexpr (__f_signed && !__t_signed)
    {
      return false;
    }
    else if constexpr (__f_signed == __t_signed)
    {
      return sizeof(_F) <= sizeof(_T);
    }
    else
    {
      return sizeof(_F) < sizeof(_T);
    }
  }
}

template <class _From, class _To>
inline constexpr bool __value_preserving_v =
  ::cuda::std::is_convertible_v<_From, _To> && ::cuda::experimental::stf::sump::__value_preserving_impl<_From, _To>();

// Interpret a code-channel answer, produced by `__call()`, as what the `->*` expression yields.
// `_Final` is false where `&` discards the answer: only "passed through" matters there.
// maybe_unused: only the fwd answer reads the status; gcc 9 flags the other instantiations.
template <bool _Final, class _Status, class _Call>
_CCCL_HOST_API __status_answer<_Status> __interpret_status([[maybe_unused]] const _Status __status, _Call&& __call)
{
  using _Answer = decltype(__call());
  using _A      = ::cuda::std::remove_cvref_t<_Answer>;
  if constexpr (::cuda::std::is_same_v<_A, nullval>)
  {
    __call();
    _CCCL_UNREACHABLE();
  }
  else if constexpr (::cuda::std::is_void_v<_Answer>)
  {
    // Nothing: the status is handled and left unchanged (`subst(success)` is the spelling for
    // mapping it to success).
    static_cast<void>(__call());
    return {__status, false};
  }
  else if constexpr (::cuda::std::is_same_v<_A, fwd_t>)
  {
    static_cast<void>(__call());
    return {__status, true};
  }
  else if constexpr (::cuda::std::is_same_v<_A, __status_answer<_Status>>)
  {
    return __call();
  }
  else if constexpr (!_Final)
  {
    static_cast<void>(__call()); // a non-final value answer is discarded
    return {::cuda::experimental::stf::status_traits<_Status>::success(), false};
  }
  else
  {
    static_assert(::cuda::std::is_convertible_v<_Answer, _Status>,
                  "on a status operand the policy's value answer must convert to the status type: "
                  "subst(cudaSuccess), not subst(0)");
    static_assert(__value_preserving_v<_Answer, _Status>,
                  "on a status operand the policy's value answer does not preserve the status type's range");
    return {static_cast<_Status>(__call()), false};
  }
}

// The bridge for a policy that only handles exceptions: build the status's exception and offer it
// to the exception hook. A nothrow hook gets it directly. A hook that may pass through runs inside
// a handler of that exception, since passing through rethrows: a rethrow re-activates the very
// object caught ([except.throw]), so identity tells passing through from a new exception, which
// escapes. Exceptions that do not derive from std::exception cannot be compared and escape too.
template <bool _Final, class _Status, class _P, class _Fn>
_CCCL_HOST_API __status_answer<_Status>
__handle_via_exception(_P& __policy, const _Status __status, const ::cuda::std::source_location __loc, _Fn& __fn)
{
  using _Exception = decltype(::cuda::experimental::stf::status_traits<_Status>::to_exception(__status, __loc));
  static_assert(::cuda::std::is_base_of_v<::std::exception, ::cuda::std::remove_cvref_t<_Exception>>,
                "status_traits<S>::to_exception must return a std::exception derivative");
  if constexpr (__never_passes_through_v<_P, _Fn>)
  {
    const auto __exception = ::cuda::experimental::stf::status_traits<_Status>::to_exception(__status, __loc);
    return ::cuda::experimental::stf::sump::__interpret_status<_Final>(__status, [&]() -> decltype(auto) {
      return ::cuda::experimental::stf::sump::__call_hook(__policy, &__exception, __loc, __fn);
    });
  }
  else
  {
    _CCCL_TRY
    {
      _CCCL_THROW(_Exception, status_traits<_Status>::to_exception(__status, __loc));
    }
    _CCCL_CATCH (const ::std::exception& __current)
    {
      _CCCL_TRY
      {
        return ::cuda::experimental::stf::sump::__interpret_status<_Final>(__status, [&]() -> decltype(auto) {
          return ::cuda::experimental::stf::sump::__call_hook(__policy, &__current, __loc, __fn);
        });
      }
      _CCCL_CATCH (const ::std::exception& __again)
      {
        if (&__again != &__current)
        {
          _CCCL_RETHROW; // a new exception (unwind, translate, nest, ...): it escapes
        }
      }
      _CCCL_CATCH_FALLTHROUGH
      return {__status, true};
    }
    _CCCL_CATCH_FALLTHROUGH
    _CCCL_UNREACHABLE();
  }
}

// Offer a failing status to a policy: its code-channel hook, else the bridge over its exception
// hook, else nothing answers and the status passes through (reading only the status, which gcc 9
// flags without the attributes).
template <class _Status, bool _Final, class _P, class _Fn>
_CCCL_HOST_API __status_answer<_Status> __offer_status(
  [[maybe_unused]] _P& __policy,
  const _Status __status,
  [[maybe_unused]] const ::cuda::std::source_location __loc,
  [[maybe_unused]] _Fn& __fn) noexcept(__status_path_nothrow_v<_P, _Status, _Fn>)
{
  static_assert(
    !(_P::__needs_future && ::cuda::__is_specialization_of_v<::cuda::std::remove_cvref_t<_Fn>, __past_result>),
    "retry needs an action to repeat; pass a lambda");
  static_assert(!::cuda::std::is_same_v<::cuda::std::remove_cvref_t<_P>, defer_t>,
                "defer answers an exception_ptr, which no status expression can take; store(&eptr) keeps a "
                "status's exception");
  if constexpr (__has_status_hook<_P, _Status, _Fn>)
  {
    return ::cuda::experimental::stf::sump::__interpret_status<_Final>(__status, [&]() -> decltype(auto) {
      return __policy.on_returned(__status, __loc, __fn);
    });
  }
  else if constexpr (__has_exception_hook<_P, _Fn>)
  {
    return ::cuda::experimental::stf::sump::__handle_via_exception<_Final>(__policy, __status, __loc, __fn);
  }
  else
  {
    return {__status, true};
  }
}

// Interpret the final element's answer as the expression's value, converting to `_Expr`.
template <class _Expr, class _P, class _Fn>
_CCCL_HOST_API _CCCL_FORCEINLINE _Expr __interpret_answer(
  _P& __policy, const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
{
  using _Answer = __hook_answer_t<_P, _Fn>;

  if constexpr (::cuda::std::is_same_v<::cuda::std::remove_cvref_t<_Answer>, nullval>)
  {
    // Never returns: no backstop beyond the unreachable marker.
    ::cuda::experimental::stf::sump::__call_hook(__policy, __exception, __loc, __fn);
    _CCCL_UNREACHABLE();
  }
  else if constexpr (::cuda::std::is_void_v<_Answer>)
  {
    // Nothing (a void hook: the effect ran, no decision) or a completed void expression: the
    // expression takes its default value.
    if constexpr (::cuda::std::is_void_v<_Answer>)
    {
      ::cuda::experimental::stf::sump::__call_hook(__policy, __exception, __loc, __fn);
    }
    else
    {
      static_cast<void>(::cuda::experimental::stf::sump::__call_hook(__policy, __exception, __loc, __fn));
    }
    if constexpr (!::cuda::std::is_void_v<_Expr>)
    {
      static_assert(!::cuda::std::is_reference_v<_Expr>,
                    "a sink that resumes has nothing to refer to for a reference result");
      static_assert(::cuda::std::is_default_constructible_v<_Expr>,
                    "a sink that resumes requires a default-constructible result");
      return _Expr{};
    }
  }
  else
  {
    // Substitute: convert the answer to the expression's type. A reference result may be served
    // only by an lvalue answer of a compatible type; anything else dies with the call.
    static_assert(
      !::cuda::std::is_reference_v<_Expr>
        || (::cuda::std::is_lvalue_reference_v<_Answer> && ::cuda::std::is_lvalue_reference_v<_Expr>
            && ::cuda::std::is_convertible_v<::cuda::std::remove_reference_t<_Answer>*,
                                             ::cuda::std::remove_reference_t<_Expr>*>),
      "a reference result needs a reaction passed as an lvalue of the same "
      "type, anything else dying with the call");
    static_assert(::cuda::std::is_convertible_v<_Answer, _Expr>,
                  "a reaction is a policy, a never-returning callable (one returning "
                  "nullval, like abort and terminate), or a value convertible to the result of "
                  "the callable");
    static_assert(__value_preserving_v<_Answer, _Expr>,
                  "the policy's answer does not preserve the callable's value range (for example "
                  "an int answer under an unsigned result); write the conversion in the policy -- "
                  "subst(0xffffffffu), not subst(-1) -- if the narrowing is intended");
    return static_cast<_Expr>(::cuda::experimental::stf::sump::__call_hook(__policy, __exception, __loc, __fn));
  }
}

// Walk the chain on the exception path: with no answering hook anywhere, propagate; else
// interpret. The parameters go unread in the propagate instantiation, which gcc 9 flags
// without the attribute.
template <class _Expr, class _P, class _Fn>
_CCCL_HOST_API _CCCL_FORCEINLINE _Expr __on_exception(
  _P& __policy,
  [[maybe_unused]] const ::std::exception* __exception,
  [[maybe_unused]] const ::cuda::std::source_location __loc,
  [[maybe_unused]] _Fn& __fn)
{
  if constexpr (!__has_exception_hook<_P, _Fn>)
  {
    _CCCL_RETHROW; // no element answered: let the exception propagate
  }
  else
  {
    return ::cuda::experimental::stf::sump::__interpret_answer<_Expr>(__policy, __exception, __loc, __fn);
  }
}

// The status side of a `<<` chain, kept type-erased: `<<` hands back the carrier, so a named sink
// works across statements and the carrier's type is fixed before any status arrives. The first
// feed fixes the chain's status type and every later feed verifies it. The chain keeps the first
// failing status it yielded, whether an arm forwarded it or left it unchanged (Nothing), and
// whether any status was forwarded at all.
class __chain_state
{
  alignas(long long) unsigned char __bytes_[16] = {};
  ::cuda::std::__type_info_ptr __type_          = nullptr;
  bool __recorded_                              = false;
  bool __forwarded_                             = false;

public:
  template <class _Status>
  _CCCL_HOST_API void __fix_type() noexcept
  {
    static_assert(
      ::cuda::is_trivially_copyable_v<_Status> && sizeof(_Status) <= sizeof(__bytes_)
        && alignof(_Status) <= alignof(long long),
      "a chained status must be trivially copyable, at most 16 bytes, and aligned no more than a long long");
    if (__type_ == nullptr)
    {
      __type_ = &_CCCL_TYPEID(_Status);
      return;
    }
    _CCCL_VERIFY(*__type_ == _CCCL_TYPEID(_Status),
                 "a chain is homogeneous; use ->* or a second sink for another status family");
  }

  template <class _Status>
  _CCCL_HOST_API void __record(const __status_answer<_Status> __answer) noexcept
  {
    __forwarded_ |= __answer.__passed_;
    if (!__recorded_ && __answer.__value_ != ::cuda::experimental::stf::status_traits<_Status>::success())
    {
      ::std::memcpy(__bytes_, &__answer.__value_, sizeof(_Status));
      __recorded_ = true;
    }
  }

  template <class _Status>
  [[nodiscard]] _CCCL_HOST_API _Status __first() const noexcept
  {
    _CCCL_VERIFY(__type_ == nullptr || *__type_ == _CCCL_TYPEID(_Status),
                 "status<S>(): S is not the chain's status type");
    _Status __status = ::cuda::experimental::stf::status_traits<_Status>::success();
    if (__recorded_)
    {
      ::std::memcpy(&__status, __bytes_, sizeof(_Status));
    }
    return __status;
  }

  [[nodiscard]] _CCCL_HOST_API bool __passed() const noexcept
  {
    return __forwarded_;
  }
};

// The policy carrier, `policy`. ADL finds `operator->*` and `operator<<` here since the
// type lives in this namespace.
template <class _Reaction>
struct __on_throw_policy
{
  _Reaction __reaction_;
  const ::cuda::std::source_location __loc_;
  __chain_state __chain_;

  _CCCL_HOST_API __on_throw_policy(_Reaction __reaction, const ::cuda::std::source_location __loc)
      : __reaction_(::cuda::std::move(__reaction))
      , __loc_(__loc)
  {}

  //! @brief The first failing status a `<<` chain yielded, or the success value if none did.
  //!
  //! A status is yielded when an arm forwards it or leaves it unchanged (an effect-only arm, or
  //! `noop`); a value an arm substitutes stands in for it. At the top level Nothing and Forward
  //! have the same outcome, as in the paper; `forwarded()` tells them apart.
  //! @tparam _Status The chain's status type, verified with `_CCCL_VERIFY`.
  //! @return The first yielded failing status, or `status_traits<_Status>::success()`.
  template <class _Status>
  [[nodiscard]] _CCCL_HOST_API _Status status() const noexcept
  {
    return __chain_.template __first<_Status>();
  }

  //! @brief Whether any status fed to the chain forwarded.
  //! @return `true` if one did.
  [[nodiscard]] _CCCL_HOST_API bool forwarded() const noexcept
  {
    return __chain_.__passed();
  }
};

template <class _R>
__on_throw_policy(_R, ::cuda::std::source_location) -> __on_throw_policy<_R>;

// A re-run, on the code channel, of an action that can throw: it runs under the same dispatch as
// the first attempt, so a throw is offered to the policy's exception path, whose answer stands in
// for the re-run's result (and whose fwd rethrows).
template <class _Reaction, class _Fn>
struct __guarded_action
{
  using _Expr _CCCL_NODEBUG = decltype(::cuda::std::declval<_Fn&>()());

  __on_throw_policy<_Reaction>& __policy_;
  _Fn& __fn_;

  _CCCL_HOST_API _Expr operator()() const
  {
    _CCCL_TRY
    {
      return __fn_();
    }
    _CCCL_CATCH (const ::std::exception& __exception)
    {
      return ::cuda::experimental::stf::sump::__on_exception<_Expr>(
        __policy_.__reaction_, &__exception, __policy_.__loc_, __fn_);
    }
    _CCCL_CATCH_ALL
    {
      return ::cuda::experimental::stf::sump::__on_exception<_Expr>(
        __policy_.__reaction_, nullptr, __policy_.__loc_, __fn_);
    }
  }
};

// Nothrow-ness of the callable runner: the exception path matters only for a callable that can
// throw, the code path only when `<<` feeds a returned status (`_Feed`).
template <class _Reaction,
          class _Fn,
          bool _Feed  = false,
          class _Expr = decltype(::cuda::std::declval<_Fn&>()()),
          bool        = _Feed && __is_status_v<_Expr>>
inline constexpr bool __callable_runner_nothrow_v =
  (noexcept(::cuda::std::declval<_Fn&>()()) || __never_passes_through_v<_Reaction, _Fn>)
  && __on_enter_nothrow_v<_Reaction>;

template <class _Reaction, class _Fn, bool _Feed, class _Expr>
inline constexpr bool __callable_runner_nothrow_v<_Reaction, _Fn, _Feed, _Expr, true> =
  __callable_runner_nothrow_v<_Reaction, _Fn, _Feed, _Expr, false>
  && __status_path_nothrow_v<
    _Reaction,
    _Expr,
    ::cuda::std::conditional_t<noexcept(::cuda::std::declval<_Fn&>()()),
                               ::cuda::std::remove_reference_t<_Fn>,
                               __guarded_action<_Reaction, ::cuda::std::remove_reference_t<_Fn>>>>;

// A status the action returned: success costs one test (and the success hook, if any), a failure
// goes to the policy's code channel with the action itself, which re-running policies call again.
// The answer says whether the policy forwarded, which `<<` records.
template <class _P, class _Status, class _Fn>
_CCCL_HOST_API __status_answer<_Status>
__on_returned_status(_P& __policy, const _Status __status, const ::cuda::std::source_location __loc, _Fn& __fn)
{
  if (::cuda::experimental::stf::sump::__status_failed(__status))
  {
    return ::cuda::experimental::stf::sump::__offer_status<_Status>(__policy, __status, __loc, __fn);
  }
  if constexpr (__has_on_success_with<_P, _Status>)
  {
    using _Answer = decltype(::cuda::std::declval<_P&>().on_success(::cuda::std::declval<_Status>()));
    static_assert(::cuda::std::is_same_v<_Answer, _Status>,
                  "a policy's on_success must preserve the expression type; policies no "
                  "longer own it (SPEC-ADDENDUM-7)");
    return {__policy.on_success(__status), false};
  }
  else
  {
    return {__status, false};
  }
}

// `_Feed` is true under `<<`, where a returned status is an error code for the code channel and the
// runner answers a `__status_answer` for `<<` to record; under `->*` the return is yielded verbatim
// and never checked.
template <bool _Feed = false,
          class _Reaction,
          class _Fn,
          ::cuda::std::enable_if_t<!__is_status_v<::cuda::std::remove_cvref_t<_Fn>> && ::cuda::std::is_invocable_v<_Fn&>,
                                   int> = 0>
// A resuming chain reads neither exception nor location in some instantiations; gcc 9 flags the
// unread policy without the attribute.
// In clang-tidy's device pass _CCCL_TRY/_CCCL_CATCH expand to no handler, so bugprone-exception-escape
// sees the callable's throw escape this runner in every instantiation whose policy makes it noexcept.
// NOLINTNEXTLINE(bugprone-exception-escape)
_CCCL_HOST_API decltype(auto) __run_under([[maybe_unused]] __on_throw_policy<_Reaction>& __policy,
                                          _Fn&& __fn) noexcept(__callable_runner_nothrow_v<_Reaction, _Fn, _Feed>)
{
  // Bind as a non-const lvalue: a hook may invoke it again later, and a mutable callable needs it.
  // NOLINTNEXTLINE(misc-const-correctness)
  _Fn& __f = __fn;

  using _Expr = decltype(__f());
  using _P    = _Reaction;

  // The kinds of failure the operand can produce: an exception unless the callable is
  // `noexcept`, and, under `<<`, a failing status if it returns one.
  constexpr bool __may_throw         = !noexcept(__f());
  constexpr bool __may_return_status = _Feed && __is_status_v<_Expr>;

  // A `noexcept` callable whose return is not fed puts the policy out of reach: an exception
  // raised inside it ends the program where it stands, so the catch below could never run and
  // the policy would be a promise nobody keeps.
  static_assert(__may_throw || __may_return_status,
                "a sink has nothing to do for a noexcept callable, which terminates rather than "
                "throws; call such a callable directly; under <<, a noexcept action must return a status to be fed");
  static_assert(_Feed || !_P::__selects_returned,
                "under ->* an action's return is yielded unchecked, so a status selector (if_equal, returned) "
                "never matches; use << to read the return as an error code");
  static_assert(!_Feed || __may_return_status || !_P::__selects_returned,
                "a status selector (if_equal, returned) never matches an operand that returns no status; "
                "remove it, or make the callable return a status");
  static_assert(!__may_throw || (_P::__domain & __on_thrown) != 0,
                "the callable can throw, but the policy has no treatment for exceptions; add a thrown(...) arm "
                "or a channel-neutral policy with |, or make the callable noexcept");
  static_assert(!__may_return_status || (_P::__domain & __on_returned) != 0,
                "the callable returns a status, but the policy has no treatment for a failing status; add a "
                "returned(...) arm or a channel-neutral policy with |");

  // The entry gate runs before the attempt and outside the policy's own catch: an exception
  // thrown here (a gate refusing the attempt) belongs to the enclosing scope, never to the
  // policy that raised it.
  if constexpr (__has_on_enter<_P>)
  {
    static_assert(::cuda::std::is_void_v<__on_enter_of<_P>>,
                  "on_enter answers nothing: it admits the attempt or refuses it by throwing");
    __policy.__reaction_.on_enter();
  }

  if constexpr (::cuda::std::is_void_v<_Expr>)
  {
    _CCCL_TRY
    {
      __f();
      if constexpr (__has_on_success_void<_P>)
      {
        using _Answer = decltype(::cuda::std::declval<_P&>().on_success());
        static_assert(::cuda::std::is_same_v<_Answer, _Expr>,
                      "a policy's on_success must preserve the expression type; policies no "
                      "longer own it (SPEC-ADDENDUM-7)");
        __policy.__reaction_.on_success();
      }
    }
    _CCCL_CATCH (const ::std::exception& __exception)
    {
      return ::cuda::experimental::stf::sump::__on_exception<_Expr>(
        __policy.__reaction_, &__exception, __policy.__loc_, __f);
    }
    _CCCL_CATCH_ALL
    {
      return ::cuda::experimental::stf::sump::__on_exception<_Expr>(__policy.__reaction_, nullptr, __policy.__loc_, __f);
    }
  }
  else if constexpr (__may_return_status)
  {
    // The code channel runs outside the catch: a throw from it (unwind, a converter) ends the
    // matter instead of reaching the policy's exception path.
    if constexpr (__may_throw)
    {
      _Expr __status = ::cuda::experimental::stf::status_traits<_Expr>::success();
      // Set when the exception path answered the status: it is fed like a returned one, but it
      // is no success of the action's, so the success hook does not see it.
      // Set only in the catch clauses, which the device pass discards.
      bool __answered = false; // NOLINT(misc-const-correctness)
      _CCCL_TRY
      {
        __status = __f();
      }
      _CCCL_CATCH (const ::std::exception& __exception)
      {
        __status = ::cuda::experimental::stf::sump::__on_exception<_Expr>(
          __policy.__reaction_, &__exception, __policy.__loc_, __f);
        __answered = true;
      }
      _CCCL_CATCH_ALL
      {
        __status =
          ::cuda::experimental::stf::sump::__on_exception<_Expr>(__policy.__reaction_, nullptr, __policy.__loc_, __f);
        __answered = true;
      }
      // Re-runs go through the same dispatch as this first attempt.
      __guarded_action<_Reaction, ::cuda::std::remove_reference_t<_Fn>> __rerun{__policy, __f};
      if (__answered)
      {
        if (!::cuda::experimental::stf::sump::__status_failed(__status))
        {
          return __status_answer<_Expr>{__status, false};
        }
        return ::cuda::experimental::stf::sump::__offer_status<_Expr>(
          __policy.__reaction_, __status, __policy.__loc_, __rerun);
      }
      return ::cuda::experimental::stf::sump::__on_returned_status(
        __policy.__reaction_, __status, __policy.__loc_, __rerun);
    }
    else
    {
      return ::cuda::experimental::stf::sump::__on_returned_status(__policy.__reaction_, __f(), __policy.__loc_, __f);
    }
  }
  else
  {
    _CCCL_TRY
    {
      if constexpr (__has_on_success_with<_P, _Expr>)
      {
        using _Answer = decltype(::cuda::std::declval<_P&>().on_success(::cuda::std::declval<_Expr>()));
        static_assert(::cuda::std::is_same_v<_Answer, _Expr>,
                      "a policy's on_success must preserve the expression type; policies no "
                      "longer own it (SPEC-ADDENDUM-7)");
        return __policy.__reaction_.on_success(__f());
      }
      else
      {
        return __f();
      }
    }
    _CCCL_CATCH (const ::std::exception& __exception)
    {
      return ::cuda::experimental::stf::sump::__on_exception<_Expr>(
        __policy.__reaction_, &__exception, __policy.__loc_, __f);
    }
    _CCCL_CATCH_ALL
    {
      return ::cuda::experimental::stf::sump::__on_exception<_Expr>(__policy.__reaction_, nullptr, __policy.__loc_, __f);
    }
  }
}

// The status operand: a past result, offered to the policy. The answer carries both the yield and
// whether the policy forwarded, which `<<` records; a success is never offered. Success costs one
// `failed` test and nothing else: no entry gate and no success hook run, since the action has
// already happened.
template <class _Reaction, class _Status>
// In clang-tidy's device pass _CCCL_TRY/_CCCL_CATCH expand to no handler, so bugprone-exception-escape
// sees a throw from the exception bridge escape this runner in instantiations whose policy makes it noexcept.
// NOLINTNEXTLINE(bugprone-exception-escape)
_CCCL_HOST_API __status_answer<_Status>
__offer_past(__on_throw_policy<_Reaction>& __policy,
             const _Status __status) noexcept(__status_path_nothrow_v<_Reaction, _Status, __past_result<_Status>>)
{
  static_assert(!_Reaction::__selects_thrown,
                "a type selector (if_isa, if_monomorphic, thrown) never matches a status operand, which cannot "
                "throw; select statuses with if_equal or returned");
  static_assert((_Reaction::__domain & __on_returned) != 0,
                "a status operand needs a policy with a treatment for a failing status; thrown(...) and defer "
                "apply to exceptions only (store(&eptr) keeps a status's exception)");
  if (!::cuda::experimental::stf::sump::__status_failed(__status))
  {
    return {__status, false};
  }
  __past_result<_Status> __fn{__status};
  return ::cuda::experimental::stf::sump::__offer_status<_Status>(__policy.__reaction_, __status, __policy.__loc_, __fn);
}

// The status operand's yield: `status_traits<_Status>::success()` for a handled status, the status
// itself for a forwarded one, for the caller to propagate with `return`.
template <class _Reaction, class _Status, ::cuda::std::enable_if_t<__is_status_v<_Status>, int> = 0>
// NOLINTNEXTLINE(bugprone-exception-escape)
_CCCL_HOST_API _Status __run_under(__on_throw_policy<_Reaction>& __policy, const _Status __status) noexcept(
  __status_path_nothrow_v<_Reaction, _Status, __past_result<_Status>>)
{
  return ::cuda::experimental::stf::sump::__offer_past(__policy, __status).__value_;
}

// Neither a callable nor a status: rejected with a message rather than a failed call.
template <class _Reaction,
          class _X,
          ::cuda::std::enable_if_t<!__is_status_v<::cuda::std::remove_cvref_t<_X>> && !::cuda::std::is_invocable_v<_X&>,
                                   int> = 0>
_CCCL_HOST_API void __run_under(__on_throw_policy<_Reaction>&, _X&&)
{
  static_assert(!::cuda::std::is_same_v<_X, _X>,
                "the right operand of policy ->* ... is a callable; the right operand of << ... is a callable "
                "or a status (a type with a status_traits specialization); a raw integer is never a status");
}

// `p ->* x`: evaluate and yield. A callable yields its own value; a status yields what
// the policy made of it.
template <class _Reaction, class _Fn, ::cuda::std::enable_if_t<!__is_status_v<::cuda::std::remove_cvref_t<_Fn>>, int> = 0>
// NOLINTNEXTLINE(bugprone-exception-escape)
_CCCL_HOST_API decltype(auto) operator->*(__on_throw_policy<_Reaction> __policy, _Fn&& __fn) noexcept(
  noexcept(::cuda::experimental::stf::sump::__run_under(__policy, ::cuda::std::forward<_Fn>(__fn))))
{
  return ::cuda::experimental::stf::sump::__run_under(__policy, ::cuda::std::forward<_Fn>(__fn));
}

// `p ->* status` is ill-formed: `->*` yields the value of a callable; a status (whose
// value is of no interest once handled) goes on the right of `<<`.
template <class _Reaction, class _Status, ::cuda::std::enable_if_t<__is_status_v<_Status>, int> = 0>
_CCCL_HOST_API void operator->*(__on_throw_policy<_Reaction>, const _Status)
{
  static_assert(!::cuda::std::is_same_v<_Status, _Status>,
                "policy ->* x: x must be a callable; feed a status with << instead");
}

// Fails, inside `<<`, for an action whose return type is not a status; the diagnostic's
// instantiation context names that type.
template <class _Returned>
struct __sink_unknown_return
{
  static_assert(!::cuda::std::is_same_v<_Returned, _Returned>,
                "sink << action: I don't know how to handle 'S' as an error code; register status_traits<S> "
                "or use ->* to yield the value");
};

// `p << x`: feed and chain. A status operand is offered to the policy exactly as `->*`
// does. An action runs under the policy, and what it returns is an error code: a status is fed in
// turn, `void` feeds nothing, and any other type is ill-formed. A status the policy forwards is
// recorded if it is the chain's first; one it handles is not, whatever it yields. Returns the
// carrier itself.
//
// The noexcept surface of `<<`: a status operand keeps the code channel's; an action keeps the
// runner's for what it returns; anything else reads as potentially throwing (and does not compile).
template <class _Reaction, class _X>
_CCCL_HOST_API constexpr bool __feed_nothrow()
{
  using _T = ::cuda::std::remove_cvref_t<_X>;
  if constexpr (__is_status_v<_T>)
  {
    return __status_path_nothrow_v<_Reaction, _T, __past_result<_T>>;
  }
  else if constexpr (::cuda::std::is_invocable_v<_X&>)
  {
    using _Expr = decltype(::cuda::std::declval<_X&>()());
    if constexpr (::cuda::std::is_void_v<_Expr>)
    {
      return __callable_runner_nothrow_v<_Reaction, _X, false>;
    }
    else if constexpr (__is_status_v<::cuda::std::remove_cvref_t<_Expr>>)
    {
      return __callable_runner_nothrow_v<_Reaction, _X, true>;
    }
    else
    {
      return false;
    }
  }
  else
  {
    return false;
  }
}

template <class _Reaction, class _X>
// NOLINTNEXTLINE(bugprone-exception-escape)
_CCCL_HOST_API void __feed(__on_throw_policy<_Reaction>& __sink,
                           _X&& __x) noexcept(::cuda::experimental::stf::sump::__feed_nothrow<_Reaction, _X>())
{
  if constexpr (__is_status_v<::cuda::std::remove_cvref_t<_X>>)
  {
    using _Status = ::cuda::std::remove_cvref_t<_X>;
    __sink.__chain_.template __fix_type<_Status>();
    __sink.__chain_.__record(::cuda::experimental::stf::sump::__offer_past(__sink, static_cast<_Status>(__x)));
  }
  else
  {
    using _Expr     = decltype(::cuda::std::declval<_X&>()());
    using _Returned = ::cuda::std::remove_cvref_t<_Expr>;
    if constexpr (::cuda::std::is_void_v<_Expr>)
    {
      ::cuda::experimental::stf::sump::__run_under(__sink, ::cuda::std::forward<_X>(__x));
    }
    else if constexpr (__is_status_v<_Returned>)
    {
      // The runner offers a failing status to the policy's code channel, its re-runs included.
      __sink.__chain_.template __fix_type<_Returned>();
      __sink.__chain_.__record(
        ::cuda::experimental::stf::sump::__run_under<true>(__sink, ::cuda::std::forward<_X>(__x)));
    }
    else
    {
      static_cast<void>(sizeof(__sink_unknown_return<_Returned>));
    }
  }
}

template <class _Reaction, class _X>
_CCCL_HOST_API __on_throw_policy<_Reaction>& operator<<(__on_throw_policy<_Reaction>& __sink, _X&& __x) noexcept(
  ::cuda::experimental::stf::sump::__feed_nothrow<_Reaction, _X>())
{
  ::cuda::experimental::stf::sump::__feed(__sink, ::cuda::std::forward<_X>(__x));
  return __sink;
}

// A temporary carrier is handed back by value, so that `auto&& c = p << a;` does not dangle.
template <class _Reaction, class _X>
_CCCL_HOST_API __on_throw_policy<_Reaction> operator<<(__on_throw_policy<_Reaction>&& __sink, _X&& __x) noexcept(
  ::cuda::experimental::stf::sump::__feed_nothrow<_Reaction, _X>())
{
  ::cuda::experimental::stf::sump::__feed(__sink, ::cuda::std::forward<_X>(__x));
  return ::cuda::std::move(__sink);
}

// A fixed set of status values, all of one status type.
template <class _Status, ::cuda::std::size_t _Count>
struct __status_set
{
  _Status __values_[_Count];

  [[nodiscard]] _CCCL_HOST_API bool __contains(const _Status __status) const noexcept
  {
    return ::cuda::std::any_of(__values_, __values_ + _Count, [&__status](const _Status& __value) {
      return __value == __status;
    });
  }
};

// `if_equal(values...)(p)`: offer a status to `p` when it equals one of the values, else pass it
// through. A value selector has nothing to match on the exception channel, where it passes
// through by rethrowing (so it can head a `|`).
template <class _P, class _Status, ::cuda::std::size_t _Count>
struct __if_equal_t
    : basic_sink<__if_equal_t<_P, _Status, _Count>>
    , __forwards_success<_P>
{
  static constexpr unsigned __domain       = __on_returned & _P::__domain;
  static constexpr bool __needs_future     = _P::__needs_future;
  static constexpr bool __produces_value   = _P::__produces_value;
  static constexpr bool __selects_thrown   = _P::__selects_thrown;
  static constexpr bool __selects_returned = true;

  __status_set<_Status, _Count> __set_;

  template <class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn&) const
  {
    _CCCL_RETHROW;
  }

  template <class _Operand, class _Fn>
  _CCCL_HOST_API __status_answer<_Operand>
  on_returned(const _Operand __status,
              const ::cuda::std::source_location __loc,
              _Fn& __fn) noexcept(__status_path_nothrow_v<_P, _Operand, _Fn>)
  {
    static_assert(::cuda::std::is_same_v<_Operand, _Status>,
                  "if_equal(values...) matches a status of the values' own type; the operand is a status of another "
                  "type");
    if (__set_.__contains(__status))
    {
      return ::cuda::experimental::stf::sump::__offer_status<_Operand>(this->__p_, __status, __loc, __fn);
    }
    return {__status, true};
  }
};

template <class _Status, ::cuda::std::size_t _Count>
struct __if_equal_selector
{
  __status_set<_Status, _Count> __set_;

  template <class _P>
  _CCCL_HOST_API auto operator()(_P&& __p) const
  {
    auto __np = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_P>(__p));
    return __if_equal_t<decltype(__np), _Status, _Count>{{}, {::cuda::std::move(__np)}, __set_};
  }
};

// `thrown(p)`: `p` on the exception channel only; on the code channel a status passes through.
template <class _P>
struct __thrown_t
    : basic_sink<__thrown_t<_P>>
    , __forwards_success<_P>
{
  static constexpr unsigned __domain       = __on_thrown & _P::__domain;
  static constexpr bool __needs_future     = _P::__needs_future;
  static constexpr bool __produces_value   = _P::__produces_value;
  static constexpr bool __selects_thrown   = true;
  static constexpr bool __selects_returned = _P::__selects_returned;

  template <class _Fn, class _Self = _P, ::cuda::std::enable_if_t<__has_exception_hook<_Self>, int> = 0>
  _CCCL_HOST_API decltype(auto)
  on_thrown(const ::std::exception* __exception, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    return ::cuda::experimental::stf::sump::__call_hook(this->__p_, __exception, __loc, __fn);
  }

  template <class _Status, class _Fn>
  _CCCL_HOST_API fwd_t on_returned(const _Status, const ::cuda::std::source_location, _Fn&) const noexcept
  {
    return {};
  }
};

// `returned(p)`: `p` on the code channel only; on the exception channel the exception passes
// through by rethrowing.
template <class _P>
struct __returned_t
    : basic_sink<__returned_t<_P>>
    , __forwards_success<_P>
{
  static constexpr unsigned __domain       = __on_returned & _P::__domain;
  static constexpr bool __needs_future     = _P::__needs_future;
  static constexpr bool __produces_value   = _P::__produces_value;
  static constexpr bool __selects_thrown   = _P::__selects_thrown;
  static constexpr bool __selects_returned = true;

  template <class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn&) const
  {
    _CCCL_RETHROW;
  }

  template <class _Status, class _Fn>
  _CCCL_HOST_API __status_answer<_Status>
  on_returned(const _Status __status,
              const ::cuda::std::source_location __loc,
              _Fn& __fn) noexcept(__status_path_nothrow_v<_P, _Status, _Fn>)
  {
    return ::cuda::experimental::stf::sump::__offer_status<_Status>(this->__p_, __status, __loc, __fn);
  }
};

// `thrown<E>(f)`: for an exception matching `E` (catch-clause rules), the answer is `f(e)`;
// anything else passes through.
template <class _F, class _E>
struct __thrown_fn_t : basic_sink<__thrown_fn_t<_F, _E>>
{
  static constexpr unsigned __domain     = __on_thrown;
  static constexpr bool __produces_value = true;
  static constexpr bool __selects_thrown = true;

  _F __f_;

  template <class _Fn>
  _CCCL_HOST_API auto
  on_thrown([[maybe_unused]] const ::std::exception* __exception, const ::cuda::std::source_location, _Fn&)
    -> decltype(::cuda::std::declval<_F&>()(::cuda::std::declval<const _E&>()))
  {
    if constexpr (::cuda::std::is_base_of_v<::std::exception, _E>)
    {
      // The funnel pointer decides for std-derived types, no rethrow needed.
      if (__exception != nullptr)
      {
        if (const auto* __match = dynamic_cast<const _E*>(__exception))
        {
          return __f_(*__match);
        }
      }
      _CCCL_RETHROW; // pass through: not an _E
    }
    else
    {
      // A non-std type: re-observe at _E; anything else continues as it is.
      _CCCL_TRY
      {
        _CCCL_RETHROW;
      }
      _CCCL_CATCH (const _E& __match)
      {
        return __f_(__match);
      }
      _CCCL_CATCH_FALLTHROUGH
    }
    _CCCL_UNREACHABLE();
  }

  template <class _Status, class _Fn>
  _CCCL_HOST_API fwd_t on_returned(const _Status, const ::cuda::std::source_location, _Fn&) const noexcept
  {
    return {};
  }
};

// `returned<S>(f)`: for a failing status of type `S`, the answer is `f(s)`; statuses of other
// types and exceptions pass through.
template <class _F, class _S>
struct __returned_fn_t : basic_sink<__returned_fn_t<_F, _S>>
{
  static constexpr unsigned __domain       = __on_returned;
  static constexpr bool __produces_value   = true;
  static constexpr bool __selects_returned = true;

  _F __f_;

  template <class _Fn>
  [[noreturn]] _CCCL_HOST_API nullval on_thrown(const ::std::exception*, const ::cuda::std::source_location, _Fn&) const
  {
    _CCCL_RETHROW;
  }

  template <class _Status, class _Fn>
  _CCCL_HOST_API __status_answer<_Status>
  on_returned(const _Status __status,
              const ::cuda::std::source_location,
              _Fn&) noexcept(!::cuda::std::is_same_v<_Status, _S> || ::cuda::std::is_nothrow_invocable_v<_F&, _S>)
  {
    if constexpr (::cuda::std::is_same_v<_Status, _S>)
    {
      return ::cuda::experimental::stf::sump::__interpret_status<true>(__status, [&]() -> decltype(auto) {
        return __f_(__status);
      });
    }
    else
    {
      return {__status, true};
    }
  }
};

// Whether `thrown`/`returned` were handed a policy (a channel selector) rather than a function
// (a converter).
template <class _X>
inline constexpr bool __is_policy_argument_v =
  __is_exception_sink_v<_X> || __has_any_capability<::cuda::std::remove_cvref_t<_X>>;
// The checks that `|`, `&`, and `*` perform statically cannot see through a type-erased
// operand. When an operand is a `dynamic`, the operators run the same checks against the
// metadata it carries, at the moment the composite is built, and throw `std::logic_error`
// on a dead arm. Declared here, defined after `dynamic`.
template <class _P>
inline constexpr bool __is_dynamic_v = ::cuda::std::is_same_v<::cuda::std::remove_cvref_t<_P>, dynamic>;
_CCCL_HOST_API inline void __check_dynamic_left_of_or(const dynamic& __p);
_CCCL_HOST_API inline void __check_dynamic_left_of_and(const dynamic& __p);
_CCCL_HOST_API inline void __check_dynamic_repeated(const dynamic& __p);
#endif // !_CCCL_DOXYGEN_INVOKED

/**
 * @brief Restricts a policy to exceptions matching any of `E1, E2, ...`: `if_isa<E...>(p)`
 * runs `p`'s exception path when the active exception matches any listed type by catch-clause
 * rules (same or publicly derived), and otherwise forwards: by a returned claim when it is an
 * arm of `|` or `*`, by rethrowing when invoked directly. The listed types may
 * be anything catchable -- std::exception derivatives, user structs, even `int`. Native C++
 * has no multi-type catch clause; this adds that expressivity. A matching exception that does
 * not derive from `std::exception` reaches `p`'s hook as a null pointer. A pack where one type
 * claims another (identical or base-of) is rejected -- the claimed entry would be dead.
 */
template <class... _Es, class _P>
_CCCL_HOST_API auto if_isa(_P&& __p)
{
  static_assert(sizeof...(_Es) > 0, "if_isa requires at least one exception type");
  static_assert(__if_isa_pack_ok<_Es...>,
                "if_isa<..., Base, ..., Derived, ...>: the Derived entry is dead "
                "(Base already claims it)");
  auto __np = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_P>(__p));
  return __if_isa_t<decltype(__np), _Es...>{{}, {::cuda::std::move(__np)}};
}

/**
 * @brief Restricts a policy to exceptions whose dynamic type is exactly one of `E1, E2, ...`:
 * monomorphic where @ref if_isa is polymorphic, so a handler accepts a type without
 * inheriting its cone. `if_monomorphic<std::bad_alloc>(p)` handles allocation pressure yet
 * lets `std::bad_array_new_length`, a size-computation bug, fly on; value operations that
 * would slice under a cone (copy, store) are safe behind an exact gate; and the guard's
 * contract cannot drift when someone derives a new type later. Matching reads the dynamic
 * type through the `std::exception` funnel, so every listed type must derive
 * `std::exception`, and a non-std active exception always forwards. Duplicates are rejected;
 * Base and Derived may both be listed, each matching only itself. In `|` chains,
 * `if_monomorphic<E>(recover) | if_isa<E>(fallback)` layers the exact type against the
 * rest of its cone; the reverse order starves the exact arm and is a compile error.
 */
template <class... _Es, class _P>
_CCCL_HOST_API auto if_monomorphic(_P&& __p)
{
  static_assert(sizeof...(_Es) > 0, "if_monomorphic requires at least one exception type");
  static_assert((::cuda::std::is_base_of_v<::std::exception, _Es> && ...),
                "if_monomorphic matches dynamic types through the std::exception funnel; every "
                "listed type must derive std::exception (if_isa takes anything catchable)");
  static_assert(__if_monomorphic_pack_ok<_Es...>, "if_monomorphic<..., E, ..., E, ...>: a repeated entry is dead");
  auto __np = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_P>(__p));
  return __if_monomorphic_t<decltype(__np), _Es...>{{}, {::cuda::std::move(__np)}};
}

/**
 * @brief Restricts a policy to failing statuses equal to any of the given values:
 * `if_equal(v1, v2, ...)(p)` offers a status to `p` when it equals one of the values, and otherwise
 * passes it through. The values share one status type, and the operand must be a status of that
 * same type. On the exception channel there is nothing to match and the exception passes
 * through, so the selector can head a `|`:
 * @code
 * (if_equal(cudaErrorNotReady)(noop) | unwind) << cudaStreamQuery(s); // not-ready is fine; anything else
 * unwinds
 * @endcode
 *
 * @param[in] __first The first status value to match.
 * @param[in] __more Further status values to match, of the same type as `__first`.
 * @return A selector; calling it with a policy `p` yields the restricted policy.
 */
template <class _Status, class... _More>
_CCCL_HOST_API auto if_equal(const _Status __first, const _More... __more)
{
  static_assert((::cuda::std::is_same_v<_Status, _More> && ...),
                "if_equal(values...) requires all values to be of one status type");
  return __if_equal_selector<_Status, 1 + sizeof...(_More)>{{{__first, __more...}}};
}

/**
 * @brief The exception channel, as a selector or as a conversion.
 *
 * Given a policy, `thrown(p)` applies `p` to exceptions only and forwards a failing status.
 * For a callable that can fail both ways, it pairs with @ref sump::returned "returned", as in
 * `returned(subst(cudaSuccess)) | thrown(notify & fwd)`. Such a policy is built for that
 * callable: on a bare status operand the `thrown` arm can never match, which is a compile error
 * (a type selector on a status), so the same policy variable cannot be reused there.
 *
 * Given a function, `thrown<E>(f)` converts: for an exception matching `E` by catch-clause
 * rules (same or publicly derived), the answer is `f(e)`, with `e` the caught `const E&`;
 * anything else forwards. A value substitutes, `void` is Nothing, `nullval` never
 * returns, and a throw from `f` replaces the exception. `E` defaults to `std::exception`:
 * @code
 * thrown<cuda_exception>([](const cuda_exception& e) { return e.status<cudaError_t>(); })
 *   | thrown([](const std::exception&) { return cudaErrorUnknown; })
 * @endcode
 *
 * @param[in] __x The policy, or the function taking `const E&`.
 * @return The selector or converter policy.
 */
template <class _E = ::std::exception, class _X>
_CCCL_HOST_API auto thrown(_X&& __x)
{
  if constexpr (__is_policy_argument_v<_X>)
  {
    static_assert(::cuda::std::is_same_v<_E, ::std::exception>,
                  "thrown(p) with a policy selects the exception channel; restrict the type with if_isa<E>(p)");
    auto __np = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_X>(__x));
    return __thrown_t<decltype(__np)>{{}, {::cuda::std::move(__np)}};
  }
  else
  {
    static_assert(::cuda::std::is_invocable_v<::cuda::std::decay_t<_X>&, const _E&>,
                  "thrown<E>(f) needs f invocable with the caught exception, a const E&");
    return __thrown_fn_t<::cuda::std::decay_t<_X>, _E>{{}, ::cuda::std::forward<_X>(__x)};
  }
}

/**
 * @brief The code channel, as a selector or as a conversion.
 *
 * Given a policy, `returned(p)` applies `p` to failing statuses only, and an exception passes
 * through it; see @ref thrown.
 *
 * Given a function, `returned<S>(f)` converts: for a failing status of type `S`, the answer is
 * `f(s)`; statuses of other types and exceptions forward. The answer follows the same
 * protocol as everywhere: a value of type `S` substitutes, `void` is Nothing, `nullval`
 * never returns, and a throw from `f` turns the status into that exception:
 * @code
 * returned<cudaError_t>([](cudaError_t s) -> cudaError_t { throw std::runtime_error(cudaGetErrorName(s)); })
 * @endcode
 *
 * @param[in] __x The policy, or the function taking an `S`.
 * @return The selector or converter policy.
 */
template <class _S = void, class _X>
_CCCL_HOST_API auto returned(_X&& __x)
{
  if constexpr (::cuda::std::is_void_v<_S>)
  {
    static_assert(__is_policy_argument_v<_X>,
                  "returned(f) needs the status type: write returned<S>(f); returned(p) takes a policy");
    auto __np = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_X>(__x));
    return __returned_t<decltype(__np)>{{}, {::cuda::std::move(__np)}};
  }
  else
  {
    static_assert(!__is_policy_argument_v<_X>,
                  "returned<S>(f) takes a function of the status; returned(p) selects the code channel for a policy");
    static_assert(::cuda::std::is_invocable_v<::cuda::std::decay_t<_X>&, _S>,
                  "returned<S>(f) needs f invocable with the failing status, an S");
    return __returned_fn_t<::cuda::std::decay_t<_X>, _S>{{}, ::cuda::std::forward<_X>(__x)};
  }
}

/**
 * @brief Sequences two policies: on the exception path `_L` runs then `_R`, and `_R`'s answer
 * decides. `noop` is the two-sided identity. Constrained so at least one operand is a policy
 * this header defines, so it never hijacks unrelated `&` expressions; a chain of plain lambdas
 * is therefore not composable, but heading it with `noop` makes it so.
 */
template <class _L, class _R, ::cuda::std::enable_if_t<__is_exception_sink_v<_L> || __is_exception_sink_v<_R>, int> = 0>
[[nodiscard]] _CCCL_HOST_API auto operator&(_L&& __l, _R&& __r)
{
  if constexpr (__is_dynamic_v<_L>)
  {
    ::cuda::experimental::stf::sump::__check_dynamic_left_of_and(__l);
  }
  auto __nl = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_L>(__l));
  auto __nr = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_R>(__r));
  return __policy_and<decltype(__nl), decltype(__nr)>{{}, {::cuda::std::move(__nl), ::cuda::std::move(__nr)}};
}

//! @brief Left identity of `&`: `noop & p` is `__normalize(p)` when that result is sink-tagged.
template <class _R, ::cuda::std::enable_if_t<__normalizes_to_exception_sink_v<_R>, int> = 0>
[[nodiscard]] _CCCL_HOST_API auto operator&(noop_t, _R&& __r)
{
  return ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_R>(__r));
}

//! @brief Right identity of `&`. `noop` itself is excluded so `noop & noop` is not ambiguous.
template <class _L,
          ::cuda::std::enable_if_t<
            !::cuda::std::is_same_v<::cuda::std::remove_cvref_t<_L>, noop_t> && __normalizes_to_exception_sink_v<_L>,
            int> = 0>
[[nodiscard]] _CCCL_HOST_API auto operator&(_L&& __l, noop_t)
{
  using _NL = __normalized_t<_L>;
  static_assert(!_NL::__produces_value,
                "the left side of & chooses a value (subst, as_expected, defer, retry, a converter) that & would "
                "discard or override; put the value-producing policy on the right, or use | for a fallback");
  static_assert(!__answers_nothing<_NL> || _NL::__selects_returned,
                "policies after a never-returning policy are unreachable");
  if constexpr (__is_dynamic_v<_L>)
  {
    ::cuda::experimental::stf::sump::__check_dynamic_left_of_and(__l);
  }
  return ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_L>(__l));
}

/**
 * @brief Alternation: `_L` gets first claim; if it forwards by throwing, `_R` handles the
 * original exception; on the code channel a status `_L` forwards goes to `_R`. `fwd`
 * is the two-sided identity. Same operand constraint as `&`.
 */
template <class _L, class _R, ::cuda::std::enable_if_t<__is_exception_sink_v<_L> || __is_exception_sink_v<_R>, int> = 0>
[[nodiscard]] _CCCL_HOST_API auto operator|(_L&& __l, _R&& __r)
{
  if constexpr (__is_dynamic_v<_L>)
  {
    ::cuda::experimental::stf::sump::__check_dynamic_left_of_or(__l);
  }
  auto __nl = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_L>(__l));
  auto __nr = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_R>(__r));
  return __policy_or<decltype(__nl), decltype(__nr)>{{}, {::cuda::std::move(__nl), ::cuda::std::move(__nr)}};
}

//! @brief Left identity of `|`: `fwd | p` is `__normalize(p)` when that result is sink-tagged.
template <class _R, ::cuda::std::enable_if_t<__normalizes_to_exception_sink_v<_R>, int> = 0>
[[nodiscard]] _CCCL_HOST_API auto operator|(fwd_t, _R&& __r)
{
  return ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_R>(__r));
}

//! @brief Right identity of `|`. `fwd` itself is excluded so `fwd | fwd` is not ambiguous.
template <class _L,
          ::cuda::std::enable_if_t<
            !::cuda::std::is_same_v<::cuda::std::remove_cvref_t<_L>, fwd_t> && __normalizes_to_exception_sink_v<_L>,
            int> = 0>
[[nodiscard]] _CCCL_HOST_API auto operator|(_L&& __l, fwd_t)
{
  using _NL = __normalized_t<_L>;
  static_assert(!__never_passes_through_v<_NL>,
                "the left policy never passes through; alternatives after it are unreachable");
  static_assert(!_NL::__diverges,
                "the left policy always diverges (unwind, abort, terminate); alternatives after it are unreachable");
  if constexpr (__is_dynamic_v<_L>)
  {
    ::cuda::experimental::stf::sump::__check_dynamic_left_of_or(__l);
  }
  return ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_L>(__l));
}

/**
 * @brief Repetition: `p * n` is the n-fold `|` of `p` with itself -- behaviorally
 * `p | p | ... | p` (n copies). Laws: `p * 0` ≡ `fwd` (empty fold); `p * 1` ≡ `p`
 * (behaviorally); `p * (m + n)` ≡ `p * m | p * n`. `*` binds tighter than `&` and `|`, so
 * `(notify & retry) * 3` notifies before each re-attempt, while `notify & retry * 3`
 * notifies once then re-attempts three times.
 */
template <class _P,
          ::cuda::std::enable_if_t<__is_exception_sink_v<::cuda::std::remove_cvref_t<_P>>
                                     || __has_any_capability<::cuda::std::remove_cvref_t<_P>>,
                                   int> = 0>
[[nodiscard]] _CCCL_HOST_API auto operator*(_P&& __p, int __n)
{
  _CCCL_ASSERT(__n >= 0, "repetition requires a non-negative count");
  using _Np = __normalized_t<_P>;
  if constexpr (__is_dynamic_v<_P>)
  {
    ::cuda::experimental::stf::sump::__check_dynamic_repeated(__p);
  }
  return __policy_pow<_Np>{{}, {::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_P>(__p))}, __n};
}

//! @brief Commuted form of `operator*`: `n * p` is `p * n`.
template <class _P,
          ::cuda::std::enable_if_t<__is_exception_sink_v<::cuda::std::remove_cvref_t<_P>>
                                     || __has_any_capability<::cuda::std::remove_cvref_t<_P>>,
                                   int> = 0>
[[nodiscard]] _CCCL_HOST_API auto operator*(int __n, _P&& __p)
{
  return ::cuda::std::forward<_P>(__p) * __n;
}

/**
 * @brief Runs the head, then every finalizer, on the exception path -- the finalizers run
 * whether the head accepts or forwards. The composite's answer is the HEAD's; finalizers'
 * answers are discarded. If the head forwards, the finalizers observe the in-flight
 * exception and the head's exception then continues onward (a finalizer's own throw
 * replaces it, as anywhere in C++). Later arguments are increasingly unconditional.
 * A named function, not an operator: it has no left identity.
 */
template <class _A, class _B>
struct always_t : basic_sink<always_t<_A, _B>>
{
  // Finalizers never handle: the head alone decides what is treated.
  static constexpr unsigned __domain       = _A::__domain;
  static constexpr bool __needs_future     = _A::__needs_future || _B::__needs_future;
  static constexpr bool __produces_value   = _A::__produces_value;
  static constexpr bool __selects_thrown   = _A::__selects_thrown || _B::__selects_thrown;
  static constexpr bool __selects_returned = _A::__selects_returned || _B::__selects_returned;

  _A __head_;
  _B __fin_;

  template <class _Fn>
  _CCCL_HOST_API decltype(auto)
  on_thrown(const ::std::exception* __e, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    _CCCL_TRY
    {
      using _Ans = __hook_answer_t<_A, _Fn>;
      if constexpr (::cuda::std::is_void_v<_Ans>)
      {
        ::cuda::experimental::stf::sump::__call_hook(__head_, __e, __loc, __fn);
        ::cuda::experimental::stf::sump::__call_hook(__fin_, __e, __loc, __fn);
        return;
      }
      else if constexpr (__answers_nothing<_A, _Fn>)
      {
        // Never actually returns (the decline path below runs the finalizer); returning the
        // call keeps the composite's answer type `nullval` via guaranteed elision.
        return ::cuda::experimental::stf::sump::__call_hook(__head_, __e, __loc, __fn);
      }
      else
      {
        decltype(auto) __r = ::cuda::experimental::stf::sump::__call_hook(__head_, __e, __loc, __fn);
        static_cast<void>(::cuda::experimental::stf::sump::__call_hook(__fin_, __e, __loc, __fn)); // a finalizer's
                                                                                                   // answer is
                                                                                                   // discarded
        return static_cast<_Ans>(__r);
      }
    }
    _CCCL_CATCH_ALL
    {
      // The head declined (or a finalizer threw after an accept): run the finalizer with the
      // CURRENT exception, then let that exception continue onward.
      _CCCL_TRY
      {
        _CCCL_RETHROW;
      }
      _CCCL_CATCH (const ::std::exception& __cur)
      {
        static_cast<void>(::cuda::experimental::stf::sump::__call_hook(__fin_, &__cur, __loc, __fn));
      }
      _CCCL_CATCH_ALL
      {
        static_cast<void>(::cuda::experimental::stf::sump::__call_hook(__fin_, nullptr, __loc, __fn));
      }
      _CCCL_RETHROW;
    }
  }

  //! @brief The code-channel hook: offers the status to the head, then to every finalizer, and
  //! answers the head's answer. If the head throws, the finalizers still run and the head's
  //! exception continues onward.
  template <class _Status, class _Fn>
  _CCCL_HOST_API __status_answer<_Status> on_returned(
    const _Status __status,
    const ::cuda::std::source_location __loc,
    _Fn& __fn) noexcept(__status_path_nothrow_v<_A, _Status, _Fn> && __status_path_nothrow_v<_B, _Status, _Fn>)
  {
    __status_answer<_Status> __answer{__status, true};
    _CCCL_TRY
    {
      __answer = ::cuda::experimental::stf::sump::__offer_status<_Status>(__head_, __status, __loc, __fn);
    }
    _CCCL_CATCH_ALL
    {
      static_cast<void>(::cuda::experimental::stf::sump::__offer_status<_Status, false>(__fin_, __status, __loc, __fn));
      _CCCL_RETHROW;
    }
    static_cast<void>(::cuda::experimental::stf::sump::__offer_status<_Status, false>(__fin_, __status, __loc, __fn));
    return __answer;
  }

  // The head's success hook is a type-preserving side-effect; forward it.
  template <class _R, ::cuda::std::enable_if_t<__has_on_success_with<_A, _R>, int> = 0>
  _CCCL_HOST_API decltype(auto) on_success(_R&& __r)
  {
    return __head_.on_success(::cuda::std::forward<_R>(__r));
  }

  template <class _Self = _A, ::cuda::std::enable_if_t<__has_on_success_void<_Self>, int> = 0>
  _CCCL_HOST_API decltype(auto) on_success()
  {
    return __head_.on_success();
  }

  // Entry gates forward to head and finalizer alike: each may refuse the attempt.
  template <class _AA = _A, class _BB = _B, ::cuda::std::enable_if_t<__has_on_enter<_AA> || __has_on_enter<_BB>, int> = 0>
  _CCCL_HOST_API void on_enter() noexcept(__on_enter_nothrow_v<_A> && __on_enter_nothrow_v<_B>)
  {
    if constexpr (__has_on_enter<_A>)
    {
      __head_.on_enter();
    }
    if constexpr (__has_on_enter<_B>)
    {
      __fin_.on_enter();
    }
  }
};

//! @brief See @ref always_t. Variadic: `always(a, b, c)` folds left, so both `b` and `c` run
//! regardless of `a`, and `c` runs regardless of `b`.
template <class _A, class _B, class... _Cs>
_CCCL_HOST_API auto always(_A&& __a, _B&& __b, _Cs&&... __cs)
{
  if constexpr (sizeof...(_Cs) == 0)
  {
    auto __ha = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_A>(__a));
    auto __hb = ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_B>(__b));
    return always_t<decltype(__ha), decltype(__hb)>{{}, ::cuda::std::move(__ha), ::cuda::std::move(__hb)};
  }
  else
  {
    return ::cuda::experimental::stf::sump::always(
      ::cuda::experimental::stf::sump::always(::cuda::std::forward<_A>(__a), ::cuda::std::forward<_B>(__b)),
      ::cuda::std::forward<_Cs>(__cs)...);
  }
}
/**
 * @brief A type-erased exception policy: any policy behind one concrete type.
 *
 * The shell interprets at `decltype(fn())`. Erasure boxes answers as `std::any`
 * internally; that box reaches the user only when the callable itself returns
 * `std::any`. Retrying policies keep their internal loops, state, and
 * rethrow-on-exhaustion; composites erase whole; a sink composes with `&`, `|`,
 * `*`, `when`, `always` and re-erases. The checks that `|`, `&`, and `*` perform
 * statically run against the erased policy's metadata when the composite is built,
 * and throw `std::logic_error` on a dead arm: a `dynamic` that never passes through
 * or always diverges to the left of `|` or under `*`, and one that chooses a value
 * or never returns to the left of `&`.
 *
 * Custom runtime policies derive from the public @ref sink_base and implement
 * `hook`; `on_success` defaults to identity. Erasure records the static
 * properties the checks use (`produces_value`, `diverges`, `may_passthrough`, the selector
 * flags), so an erased policy is checked exactly as its static form. Hand-written models
 * default to `own_result` with permissive flags, which pass every check. Erased |-composites are
 * `own_result` (a loud, value-checked unbox on first throw is their
 * backstop); a pure-& composite keeps its final policy's precise kind and
 * is checked at first use. A wrapped
 * success channel that cannot accept `std::any` (for example `remember`) does
 * not survive erasure.
 *
 * LIMIT: `std::any` cannot carry references. A reference-returning callable is
 * rejected at the composition site; use a concrete policy, or return a pointer.
 */
class dynamic : public basic_sink<dynamic>
{
public:
  //! @brief What the wrapped policy's answer was, statically, at erasure time.
  enum class answer_kind
  {
    dies, //!< the hook never returns (answered `nullval`)
    effects, //!< side effect only (answered `void`)
    integral, //!< a stored integral or enumeration, with a value range
    floating, //!< a stored floating value (precision loss under a floating body is tolerated)
    udt, //!< a stored class, pointer, or other exact-match type
    own_result, //!< the boxed value is the callable's own result (`std::any`)
  };

  //! @brief The erasure surface. Public: custom runtime policies derive from
  //! it and implement `hook` (forward by throwing; hand back `std::any`,
  //! empty meaning "no value"); `on_success` defaults to identity.
  struct sink_base
  {
    const answer_kind kind;
    //! Whether the policy may pass an error through (`false`: alternatives
    //! after this sink are unreachable). Conservative for hand-written models.
    const bool may_passthrough;
    //! Whether the policy may throw. Equal to `may_passthrough` for now: on the
    //! exception channel the only way out of a hook is a throw.
    const bool may_throw;
    //! Whether the policy always diverges (unwind, abort, terminate): alternatives and
    //! repetitions after it are unreachable even though it passes an exception through.
    const bool diverges;
    //! Whether the policy's answer is a value standing in for the expression's (subst, as_expected,
    //! defer, retry, a converter): a sequence after it would discard or override that value.
    const bool produces_value;
    //! Whether the policy re-runs the action, which a status operand does not have.
    const bool needs_future;
    //! Whether the policy contains a selector that matches exceptions by type (if_isa, thrown).
    const bool selects_thrown;
    //! Whether the policy contains a selector that matches failing statuses (if_equal, returned).
    const bool selects_returned;
    //! Inclusive range of a stored integral answer; unused for other kinds.
    const long long min_value;
    const unsigned long long max_value;
    //! Exact stored type for `udt` checks; `nullptr` encodes `own_result`.
    const ::std::type_info* answer_type;
    const ::std::string_view answer_name;
    //! Whether the wrapped policy has a success hook at all. When it has none, the shell
    //! returns the callable's value unboxed: the success path of an erased sink then costs
    //! the virtual-free fast path rather than a `std::any` round trip. Conservative (`true`)
    //! for hand-written models.
    const bool has_success_hook;

    _CCCL_HOST_API sink_base(
      answer_kind __kind                    = answer_kind::own_result,
      bool __may_passthrough                = true,
      long long __min_value                 = 0,
      unsigned long long __max_value        = 0,
      const ::std::type_info* __answer_type = nullptr,
      ::std::string_view __answer_name      = {},
      bool __diverges                       = false,
      bool __produces_value                 = false,
      bool __needs_future                   = false,
      bool __selects_thrown                 = false,
      bool __selects_returned               = false,
      bool __has_success_hook               = true)
        : kind(__kind)
        , may_passthrough(__may_passthrough)
        , may_throw(__may_passthrough)
        , diverges(__diverges)
        , produces_value(__produces_value)
        , needs_future(__needs_future)
        , selects_thrown(__selects_thrown)
        , selects_returned(__selects_returned)
        , min_value(__min_value)
        , max_value(__max_value)
        , answer_type(__answer_type)
        , answer_name(__answer_name)
        , has_success_hook(__has_success_hook)
    {}
    _CCCL_HIDE_FROM_ABI virtual ~sink_base() = default;
    virtual ::std::any hook(const ::std::exception*, ::cuda::std::source_location, ::std::function<::std::any()>&) = 0;
    _CCCL_HOST_API virtual ::std::any on_success(::std::any __boxed)
    {
      return __boxed;
    }
    _CCCL_HOST_API virtual ::std::any on_success()
    {
      return {};
    }

    //! @brief Entry gate, run before each attempt. Default: admit.
    _CCCL_HOST_API virtual void on_enter() {}
  };

private:
  template <class _Ans>
  _CCCL_HOST_API static constexpr answer_kind __kind_of()
  {
    using _T = ::cuda::std::remove_cvref_t<_Ans>;
    if constexpr (::cuda::std::is_void_v<_T>)
    {
      return answer_kind::effects;
    }
    else if constexpr (::cuda::std::is_same_v<_T, nullval>)
    {
      return answer_kind::dies;
    }
    else if constexpr (::cuda::std::is_same_v<_T, ::std::any>)
    {
      return answer_kind::own_result;
    }
    else if constexpr (::cuda::std::is_enum_v<_T> || ::cuda::std::is_integral_v<_T>)
    {
      return answer_kind::integral;
    }
    else if constexpr (::cuda::std::is_floating_point_v<_T>)
    {
      return answer_kind::floating;
    }
    else
    {
      return answer_kind::udt;
    }
  }

  template <class _Int>
  _CCCL_HOST_API static constexpr long long __limits_min()
  {
    if constexpr (::cuda::std::is_unsigned_v<_Int>)
    {
      return 0;
    }
    else
    {
      return static_cast<long long>((::std::numeric_limits<_Int>::min)());
    }
  }

  template <class _Int>
  _CCCL_HOST_API static constexpr unsigned long long __limits_max()
  {
    return static_cast<unsigned long long>((::std::numeric_limits<_Int>::max)());
  }

  template <class _Ans>
  _CCCL_HOST_API static constexpr long long __stored_min()
  {
    using _T = ::cuda::std::remove_cvref_t<_Ans>;
    if constexpr (__kind_of<_T>() == answer_kind::integral)
    {
      if constexpr (::cuda::std::is_enum_v<_T>)
      {
        return __limits_min<::cuda::std::underlying_type_t<_T>>();
      }
      else
      {
        return __limits_min<_T>();
      }
    }
    else
    {
      return 0;
    }
  }

  template <class _Ans>
  _CCCL_HOST_API static constexpr unsigned long long __stored_max()
  {
    using _T = ::cuda::std::remove_cvref_t<_Ans>;
    if constexpr (__kind_of<_T>() == answer_kind::integral)
    {
      if constexpr (::cuda::std::is_enum_v<_T>)
      {
        return __limits_max<::cuda::std::underlying_type_t<_T>>();
      }
      else
      {
        return __limits_max<_T>();
      }
    }
    else
    {
      return 0;
    }
  }

  //! The one universal erasure path: instantiate the wrapped policy's
  //! templated hook at the boxing proxy; derive all metadata statically.
  template <class _P>
  struct __model final : sink_base
  {
    _P __p_;

    using __ans_t _CCCL_NODEBUG          = __hook_answer_t<_P, ::std::function<::std::any()>>;
    static constexpr answer_kind __skind = __kind_of<__ans_t>();

    _CCCL_HOST_API explicit __model(_P __p)
        : sink_base(
            __skind,
            !__never_passes_through_v<_P, ::std::function<::std::any()>>,
            __stored_min<__ans_t>(),
            __stored_max<__ans_t>(),
            (__skind == answer_kind::own_result || __skind == answer_kind::dies || __skind == answer_kind::effects)
              ? nullptr
              : &typeid(::cuda::std::remove_cvref_t<__ans_t>),
            type_name<::cuda::std::remove_cvref_t<__ans_t>>,
            _P::__diverges,
            _P::__produces_value,
            _P::__needs_future,
            _P::__selects_thrown,
            _P::__selects_returned,
            __has_on_success_with<_P, ::std::any> || __has_on_success_void<_P>)
        , __p_(::cuda::std::move(__p))
    {}

    _CCCL_HOST_API ::std::any
    hook(const ::std::exception* __e, ::cuda::std::source_location __loc, ::std::function<::std::any()>& __fn) override
    {
      if constexpr (__skind == answer_kind::effects)
      {
        static_cast<void>(::cuda::experimental::stf::sump::__call_hook(__p_, __e, __loc, __fn));
        return {};
      }
      else if constexpr (__skind == answer_kind::dies)
      {
        static_cast<void>(::cuda::experimental::stf::sump::__call_hook(__p_, __e, __loc, __fn));
        _CCCL_UNREACHABLE();
      }
      else if constexpr (::cuda::std::is_same_v<::cuda::std::remove_cvref_t<__ans_t>, ::std::any>)
      {
        return ::cuda::experimental::stf::sump::__call_hook(__p_, __e, __loc, __fn); // the value flowed through the
                                                                                     // callable; no re-box
      }
      else
      {
        return ::std::any(::cuda::experimental::stf::sump::__call_hook(__p_, __e, __loc, __fn)); // a stored value,
                                                                                                 // boxed as its own
                                                                                                 // type
      }
    }

    _CCCL_HOST_API ::std::any on_success(::std::any __boxed) override
    {
      if constexpr (__has_on_success_with<_P, ::std::any>)
      {
        return ::std::any(__p_.on_success(::cuda::std::move(__boxed)));
      }
      else
      {
        // Identity. NOTE: a wrapped success channel that cannot accept
        // `std::any` (it needs the real type, like remember's store) lands
        // here too -- its success feature does not survive erasure.
        return __boxed;
      }
    }
    _CCCL_HOST_API ::std::any on_success() override
    {
      if constexpr (__has_on_success_void<_P>)
      {
        if constexpr (::cuda::std::is_void_v<decltype(__p_.on_success())>)
        {
          __p_.on_success();
          return {};
        }
        else
        {
          return ::std::any(__p_.on_success());
        }
      }
      else
      {
        return {};
      }
    }
    _CCCL_HOST_API void on_enter() override
    {
      if constexpr (__has_on_enter<_P>)
      {
        __p_.on_enter();
      }
    }
  };

  // Shared: copies of a `dynamic` are cheap and serve one model.
  ::std::shared_ptr<sink_base> __p_;

  [[noreturn]] _CCCL_HOST_API void __throw_mismatch(::std::string_view __stored, ::std::string_view __wanted) const
  {
    ::std::string __msg{"dynamic cannot convert "};
    __msg.append(__stored.data(), __stored.size());
    __msg.append(" answer to ");
    __msg.append(__wanted.data(), __wanted.size());
    _CCCL_THROW(::std::logic_error, __msg);
  }

  template <class _Int>
  [[nodiscard]] _CCCL_HOST_API bool __range_contains_int() const
  {
    const auto __raw_max = (::std::numeric_limits<_Int>::max)();
    if constexpr (::cuda::std::is_unsigned_v<_Int>)
    {
      if (__p_->min_value < 0)
      {
        return false;
      }
      return __p_->max_value <= static_cast<unsigned long long>(__raw_max);
    }
    else
    {
      const auto __raw_min = (::std::numeric_limits<_Int>::min)();
      if (__p_->min_value < static_cast<long long>(__raw_min))
      {
        return false;
      }
      return __p_->max_value <= static_cast<unsigned long long>(__raw_max);
    }
  }

  template <class _Raw>
  [[nodiscard]] _CCCL_HOST_API bool __range_contains() const
  {
    using _T = ::cuda::std::remove_cvref_t<_Raw>;
    if constexpr (::cuda::std::is_enum_v<_T>)
    {
      return __range_contains_int<::cuda::std::underlying_type_t<_T>>();
    }
    else
    {
      return __range_contains_int<_T>();
    }
  }

  template <class _Raw>
  _CCCL_HOST_API void __check_compatible() const
  {
    using _T                             = ::cuda::std::remove_cvref_t<_Raw>;
    const answer_kind __kind             = __p_->kind;
    [[maybe_unused]] const auto __wanted = type_name<_T>;
    [[maybe_unused]] const auto __stored =
      __p_->answer_name.empty() ? ::std::string_view{"<erased>"} : __p_->answer_name;
    if (__kind == answer_kind::dies || __kind == answer_kind::effects || __kind == answer_kind::own_result)
    {
      return;
    }
    if constexpr (::cuda::std::is_void_v<_Raw>)
    {
      __throw_mismatch(__stored, __wanted);
    }
    else if (__kind == answer_kind::integral)
    {
      if constexpr (::cuda::std::is_floating_point_v<_T>)
      {
        return;
      }
      else if constexpr (::cuda::std::is_integral_v<_T> || ::cuda::std::is_enum_v<_T>)
      {
        if (__range_contains<_Raw>())
        {
          return;
        }
      }
      __throw_mismatch(__stored, __wanted);
    }
    else if (__kind == answer_kind::floating)
    {
      if constexpr (::cuda::std::is_floating_point_v<_T>)
      {
        return;
      }
      __throw_mismatch(__stored, __wanted);
    }
    else if (__kind == answer_kind::udt)
    {
      if (__p_->answer_type && *__p_->answer_type == typeid(_T))
      {
        return;
      }
      __throw_mismatch(__stored, __wanted);
    }
  }

  template <class _Raw>
  [[nodiscard]] _CCCL_HOST_API _Raw __unbox(const ::std::any& __box) const
  {
    using _T = ::cuda::std::remove_cvref_t<_Raw>;
    if constexpr (::cuda::std::is_same_v<_T, ::std::any>)
    {
      return __box;
    }
    else if (!__box.has_value())
    {
      if constexpr (::cuda::std::is_default_constructible_v<_T>)
      {
        return _T{};
      }
      else
      {
        __throw_mismatch("<empty>", type_name<_T>);
      }
    }
    else if (const _T* __exact = ::std::any_cast<_T>(&__box))
    {
      return *__exact;
    }
    else if constexpr (::cuda::std::is_arithmetic_v<_T> || ::cuda::std::is_enum_v<_T>)
    {
      _T __out{};
      bool __hit         = false;
      bool __found_lossy = false;
      // The same conversion law, per VALUE: the box is opaque to the first-use type check
      // (fwd composites), so representability is decided on the number itself.
      const auto __fits = [](auto __v) -> bool {
        using _B = typename __integral_base<_T>::type;
        if constexpr (::cuda::std::is_signed_v<decltype(__v)>)
        {
          if (__v < 0)
          {
            if constexpr (::cuda::std::is_signed_v<_B>)
            {
              return static_cast<long long>(__v) >= static_cast<long long>((::std::numeric_limits<_B>::min)());
            }
            else
            {
              return false;
            }
          }
        }
        return static_cast<unsigned long long>(__v)
            <= static_cast<unsigned long long>((::std::numeric_limits<_B>::max)());
      };
      const auto __accept = [&](auto __tag) {
        using _Stored = typename decltype(__tag)::type;
        if (__hit || __found_lossy)
        {
          return;
        }
        if (const _Stored* __p = ::std::any_cast<_Stored>(&__box))
        {
          if constexpr (::cuda::std::is_floating_point_v<typename __integral_base<_T>::type>)
          { // NOLINT(bugprone-branch-clone) -- same body as the fits() arm, for a different reason
            __out = static_cast<_T>(*__p); // anything -> floating: by fiat
            __hit = true;
          }
          else if constexpr (::cuda::std::is_floating_point_v<_Stored>)
          { // NOLINT(bugprone-branch-clone) -- same outcome as the last arm for a different reason; one arm is
            // constexpr
            __found_lossy = true; // floating never converts to integral
          }
          else if (__fits(*__p))
          {
            __out = static_cast<_T>(*__p);
            __hit = true;
          }
          else
          { // NOLINT(bugprone-branch-clone)
            __found_lossy = true; // right category, unrepresentable value
          }
        }
      };
      __accept(::cuda::std::type_identity<bool>{});
      __accept(::cuda::std::type_identity<char>{});
      __accept(::cuda::std::type_identity<signed char>{});
      __accept(::cuda::std::type_identity<unsigned char>{});
      __accept(::cuda::std::type_identity<short>{});
      __accept(::cuda::std::type_identity<unsigned short>{});
      __accept(::cuda::std::type_identity<int>{});
      __accept(::cuda::std::type_identity<unsigned>{});
      __accept(::cuda::std::type_identity<long>{});
      __accept(::cuda::std::type_identity<unsigned long>{});
      __accept(::cuda::std::type_identity<long long>{});
      __accept(::cuda::std::type_identity<unsigned long long>{});
      __accept(::cuda::std::type_identity<float>{});
      __accept(::cuda::std::type_identity<double>{});
      __accept(::cuda::std::type_identity<long double>{});
      if (!__hit)
      {
        __throw_mismatch(__box.type().name(), type_name<_T>);
      }
      return __out;
    }
    else
    {
      __throw_mismatch(__box.type().name(), type_name<_T>);
    }
  }

public:
  //! @brief Erase a policy. Implicit, so any sink converts where a `dynamic` is expected:
  //! `void release_all(pool&, dynamic sink); release_all(pl, notify & abort);`. A raw reaction
  //! is normalized first. The `dynamic` exclusion is a separate template parameter so that
  //! substitution stops there for `dynamic` itself ([temp.deduct]/7, lexical order): otherwise
  //! `__normalize(const dynamic&)`, whose copy considers this constructor, would ask for
  //! `__normalized_t<const dynamic&>`, i.e. its own return type while it is being deduced
  //! (EDG/nvcc: "cannot deduce the return type ... it has not been defined").
  template <class _P,
            ::cuda::std::enable_if_t<!::cuda::std::is_same_v<::cuda::std::remove_cvref_t<_P>, dynamic>, int> = 0,
            ::cuda::std::enable_if_t<__normalizes_to_exception_sink_v<_P>, int>                              = 0>
  // Constrained above; the check only recognizes std::enable_if, not cuda::std::enable_if_t.
  // NOLINTNEXTLINE(bugprone-forwarding-reference-overload)
  _CCCL_HOST_API dynamic(_P&& __p)
      : __p_(::std::make_shared<__model<__normalized_t<_P>>>(
          ::cuda::experimental::stf::sump::__normalize(::cuda::std::forward<_P>(__p))))
  {}

  //! @brief Adopt a custom model derived from @ref sink_base.
  _CCCL_HOST_API explicit dynamic(::std::unique_ptr<sink_base> __custom)
      : __p_(::std::move(__custom))
  {
    _CCCL_ASSERT(__p_, "dynamic requires a non-null model");
  }

  [[nodiscard]] _CCCL_HOST_API answer_kind kind() const noexcept
  {
    return __p_->kind;
  }
  //! @brief Whether the erased policy may pass an error through (`false`: alternatives after
  //! this sink are unreachable).
  [[nodiscard]] _CCCL_HOST_API bool may_passthrough() const noexcept
  {
    return __p_->may_passthrough;
  }
  //! @brief Whether the erased policy may throw.
  [[nodiscard]] _CCCL_HOST_API bool may_throw() const noexcept
  {
    return __p_->may_throw;
  }
  //! @brief Whether the erased policy always diverges (unwind, abort, terminate).
  [[nodiscard]] _CCCL_HOST_API bool diverges() const noexcept
  {
    return __p_->diverges;
  }
  //! @brief Whether the erased policy's answer is a value standing in for the expression's.
  [[nodiscard]] _CCCL_HOST_API bool produces_value() const noexcept
  {
    return __p_->produces_value;
  }
  //! @brief Whether the erased policy re-runs the action.
  [[nodiscard]] _CCCL_HOST_API bool needs_future() const noexcept
  {
    return __p_->needs_future;
  }
  //! @brief Whether the erased policy selects exceptions by type.
  [[nodiscard]] _CCCL_HOST_API bool selects_thrown() const noexcept
  {
    return __p_->selects_thrown;
  }
  //! @brief Whether the erased policy selects failing statuses.
  [[nodiscard]] _CCCL_HOST_API bool selects_returned() const noexcept
  {
    return __p_->selects_returned;
  }
  //! @brief Former name of @ref may_passthrough (deprecated).
  CCCL_DEPRECATED_BECAUSE("use may_passthrough()") _CCCL_HOST_API bool may_rethrow() const noexcept
  {
    return may_passthrough();
  }

  //! @brief The uniform hook: answers `decltype(fn())`.
  template <class _Fn, class _Raw = decltype(::cuda::std::declval<_Fn&>()())>
  _CCCL_HOST_API _Raw on_thrown(const ::std::exception* __e, const ::cuda::std::source_location __loc, _Fn& __fn)
  {
    static_assert(!::cuda::std::is_reference_v<_Raw>,
                  "dynamic cannot serve a reference-returning callable: std::any cannot "
                  "carry references; use a concrete policy, or return a pointer");
    if constexpr (::cuda::std::is_reference_v<_Raw>)
    {
      _CCCL_UNREACHABLE();
    }
    else
    {
      ::std::function<::std::any()> __proxy = [&__fn]() -> ::std::any {
        if constexpr (::cuda::std::is_void_v<_Raw>)
        {
          __fn();
          return {};
        }
        else
        {
          return ::std::any(__fn());
        }
      };

      if constexpr (::cuda::std::is_void_v<_Raw>)
      {
        __check_compatible<_Raw>();
        static_cast<void>(__p_->hook(__e, __loc, __proxy));
        return;
      }
      else if constexpr (::cuda::std::is_same_v<::cuda::std::remove_cvref_t<_Raw>, ::std::any>)
      {
        return __p_->hook(__e, __loc, __proxy);
      }
      else
      {
        __check_compatible<_Raw>();
        return __unbox<_Raw>(__p_->hook(__e, __loc, __proxy));
      }
    }
  }

  //! @brief Entry gate: forwards to the erased policy (no-op when it has none).
  _CCCL_HOST_API void on_enter()
  {
    __p_->on_enter();
  }

  //! @brief Type-preserving success pass-through: box, delegate, unbox to the same type.
  template <class _R>
  _CCCL_HOST_API _R on_success(_R&& __r)
  {
    static_assert(!::cuda::std::is_reference_v<_R>,
                  "dynamic cannot serve a reference-returning callable: std::any cannot "
                  "carry references; use a concrete policy, or return a pointer");
    if constexpr (::cuda::std::is_reference_v<_R>)
    {
      _CCCL_UNREACHABLE();
    }
    else
    {
      __check_compatible<_R>();
      if (!__p_->has_success_hook)
      {
        return ::cuda::std::forward<_R>(__r); // no hook to run: the value passes without a box
      }
      return __unbox<_R>(__p_->on_success(::std::any(::cuda::std::forward<_R>(__r))));
    }
  }
  _CCCL_HOST_API void on_success()
  {
    if (__p_->has_success_hook)
    {
      static_cast<void>(__p_->on_success());
    }
  }
};

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
_CCCL_HOST_API inline void __check_dynamic_left_of_or(const dynamic& __p)
{
  if (__p.diverges())
  {
    _CCCL_THROW(::std::logic_error,
                "the left policy always diverges (unwind, abort, terminate); alternatives after it are unreachable");
  }
  if (!__p.may_passthrough())
  {
    _CCCL_THROW(::std::logic_error, "the left policy never passes through; alternatives after it are unreachable");
  }
}

_CCCL_HOST_API inline void __check_dynamic_left_of_and(const dynamic& __p)
{
  // The static checks of `&`, against the metadata recorded from the same traits at erasure.
  if (__p.kind() == dynamic::answer_kind::dies && !__p.selects_returned())
  {
    _CCCL_THROW(::std::logic_error, "policies after a never-returning policy are unreachable");
  }
  if (__p.produces_value())
  {
    _CCCL_THROW(::std::logic_error,
                "the left side of & chooses a value (subst, as_expected, defer, retry, a converter) that & would "
                "discard or override; put the value-producing policy on the right, or use | for a fallback");
  }
}

_CCCL_HOST_API inline void __check_dynamic_repeated(const dynamic& __p)
{
  if (__p.diverges())
  {
    _CCCL_THROW(::std::logic_error,
                "the repeated policy always diverges (unwind, abort, terminate); repetitions after the first are "
                "unreachable");
  }
  if (!__p.may_passthrough())
  {
    _CCCL_THROW(::std::logic_error,
                "the repeated policy never passes through; repetitions after the first are unreachable");
  }
}
#endif // _CCCL_DOXYGEN_INVOKED
} // namespace sump

// The abort tripwire that once lived at this spot is retired. It caught bare abort() calls
// during the migration of the policy vocabulary into eh, when such calls
// could silently rebind; with the policies in a non-inline namespace, a bare abort() in
// this scope can only mean ::abort, which is what callers expect. Policy uses spell
// sump::abort.

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
namespace sump
{
// The bodies of the operators every sink inherits from `basic_sink`: build the carrier
// from the sink and the call site, then apply the carrier's operator. Found by ADL through
// `__sink_at`.
template <class _Sink, class _X>
_CCCL_HOST_API auto __sink_shift(__sink_at<_Sink>&& __s, _X&& __x) noexcept(
  ::cuda::std::is_nothrow_move_constructible_v<_Sink>
  && noexcept(::cuda::std::declval<__on_throw_policy<_Sink>>() << ::cuda::std::declval<_X>()))
{
  return __on_throw_policy<_Sink>{::cuda::std::move(__s.__sink_), __s.__loc_} << ::cuda::std::forward<_X>(__x);
}

template <class _Sink, class _X>
_CCCL_HOST_API decltype(auto) __sink_yield(__sink_at<_Sink>&& __s, _X&& __x) noexcept(
  ::cuda::std::is_nothrow_move_constructible_v<_Sink>
  && noexcept(::cuda::std::declval<__on_throw_policy<_Sink>>()->*::cuda::std::declval<_X>()))
{
  return __on_throw_policy<_Sink>{::cuda::std::move(__s.__sink_), __s.__loc_}->*::cuda::std::forward<_X>(__x);
}
} // namespace sump
#endif // _CCCL_DOXYGEN_INVOKED

/**
 * @brief Runs `__step`; if it throws, the exception is kept in `__first` unless one is already
 * there, and control continues.
 *
 * This is the spelling for a function that *ends* something (a pop, a finalize, a release):
 * such a function must complete its state transition whatever its individual steps report,
 * and only then act on the failure. Write each step as `e |= [&] { ... };` on a
 * `std::exception_ptr e;`, and finish with the algebra deciding what the failure becomes:
 * `if (e) policy ->* [&] { std::rethrow_exception(e); };`. Later failures are dropped;
 * in practice they are echoes of the first (an asynchronous CUDA fault surfaces again at every
 * later synchronize). `|=` reads as the algebra's `|`: first claim, the left operand keeps its
 * failure if it has one. Implemented on @ref sump::defer_t "defer", so it
 * inherits the header's behaviour when exceptions are disabled. Nothing is allocated unless a
 * step fails.
 *
 * Lookup: the operator lives in this namespace and is found through the closure type's
 * associated namespace, so it works unqualified wherever the lambda is written inside
 * `cuda::experimental::stf`; user code elsewhere names it with
 * `using cuda::experimental::stf::operator|=;`.
 */
template <class _Fn, ::cuda::std::enable_if_t<::cuda::std::is_invocable_v<_Fn&>, int> = 0>
_CCCL_HOST_API ::std::exception_ptr& operator|=(::std::exception_ptr& __first, _Fn&& __step) noexcept
{
  ::std::exception_ptr __e = sump::defer->*[&]() -> ::std::exception_ptr {
    __step();
    return {};
  };
  if (!__first)
  {
    __first = ::cuda::std::move(__e);
  }
  return __first;
}

#ifdef UNITTESTED_FILE
UNITTEST("exception_ptr |= step")
{
  using namespace cuda::experimental::stf;
  ::std::exception_ptr e;
  e |= [] {}; // a step that succeeds leaves the slot empty
  EXPECT(!e);
  e |= [] {
    throw ::std::runtime_error("first");
  };
  e |= [] {
    throw ::std::runtime_error("second"); // dropped: the slot already has its failure
  };
  e |= [] {}; // success after a failure changes nothing
  EXPECT(static_cast<bool>(e));
  bool rethrown = false;
  try
  {
    ::std::rethrow_exception(e);
  }
  catch (const ::std::runtime_error& x)
  {
    rethrown = ::std::string(x.what()) == "first";
  }
  EXPECT(rethrown);
  // The policy algebra decides the terminal action: here, report and resume.
  ::std::ostringstream log;
  sump::notify(log)->*[&] {
    ::std::rethrow_exception(e);
  };
  EXPECT(log.str().find("first") != ::std::string::npos);
};

UNITTEST("nullval")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  // No values: not constructible in any way.
  static_assert(!::std::is_default_constructible_v<nullval>);
  static_assert(!::std::is_copy_constructible_v<nullval>);
  static_assert(!::std::is_move_constructible_v<nullval>);
  // One-way conversions: `nullval` converts to every type, no type converts to `nullval`.
  static_assert(::std::is_convertible_v<nullval, int>);
  static_assert(::std::is_convertible_v<nullval, int&>);
  static_assert(::std::is_convertible_v<nullval, void (*)()>);
  static_assert(!::std::is_convertible_v<int, nullval>);
  // A never-returning call may be returned from a function of any result type, references
  // included; the conversion typechecks and never runs.
  const auto never = []() -> nullval {
    ::std::abort();
  };
  [[maybe_unused]] const auto propagates = [&]() -> int& {
    return never();
  };
  // A `nullval` expression also supplies one arm of a ternary, the other arm setting the type.
  const auto pick = [&](bool ok) -> int {
    return ok ? 42 : never();
  };
  EXPECT(pick(true) == 42);
};

UNITTEST("circuit_breaker")
{
  using namespace cuda::experimental::stf;
  namespace pol = cuda::experimental::stf::sump;

  const auto budget = ::std::make_shared<int>(2);
  // A NAMED policy value: the entry gate still fires per attempt, not per construction.
  const auto guarded =
    ::cuda::experimental::stf::sump::circuit_breaker(budget) & ::cuda::experimental::stf::sump::subst(-1);

  int runs         = 0;
  const auto flaky = [&]() -> int {
    ++runs;
    throw ::std::runtime_error("down");
  };

  // Two failures spend the budget; each answers through subst.
  EXPECT((guarded->*flaky) == -1);
  EXPECT((guarded->*flaky) == -1);
  EXPECT(*budget == 0);

  // Third attempt: refused at the gate, the body never runs, circuit_open escapes.
  bool __gated = false;
  _CCCL_TRY
  {
    guarded->*flaky;
  }
  _CCCL_CATCH ([[maybe_unused]] const pol::circuit_open& __open)
  {
    __gated = true;
  }
  _CCCL_CATCH_ALL
  {
    EXPECT(false, "the gate must refuse with circuit_open, nothing else");
  }
  EXPECT(__gated);
  EXPECT(runs == 2);

  // External administration: refill through the shared int, then a success restores the
  // budget to its creation-time value.
  *budget = 1;
  EXPECT((guarded->*[]() -> int {
           return 7;
         })
         == 7);
  EXPECT(*budget == 2);

  // The erased form carries the gate through: sinks re-erase, gates survive.
  *budget = 0;
  const pol::dynamic __erased =
    pol::dynamic(::cuda::experimental::stf::sump::circuit_breaker(budget) & ::cuda::experimental::stf::sump::subst(-1));
  __gated = false;
  _CCCL_TRY
  {
    __erased->*flaky;
  }
  _CCCL_CATCH ([[maybe_unused]] const pol::circuit_open& __open)
  {
    __gated = true;
  }
  _CCCL_CATCH_ALL
  {
    EXPECT(false, "the erased gate must refuse with circuit_open, nothing else");
  }
  EXPECT(__gated);
  EXPECT(runs == 2);

  // A gate that can throw removes noexcept from the whole expression.
  static_assert(!noexcept(guarded->*flaky));
};

// Negative-compile expectations (do not compile; kept as comments near the code they guard):
//  - sump::abort();                  // the policy has no bare-call form; hooks only
//  - (abort & notify) ->* [] {};            // "policies after a never-returning policy are unreachable"
//  - notify ->* []() noexcept {};         // existing rule, unchanged message
//  - (notify & subst(42)) ->* []() -> int& {...}; // reference result vs owned substitution (existing rule)
//  - as_expected ->* []() -> int { return 1; };
//      // "as_expected requires the callable to return a cuda::std::expected instantiation"
//  - a policy whose on_success returns a different type than decltype(fn());
//      // "a policy's on_success must preserve the expression type; policies no longer own it (SPEC-ADDENDUM-7)"
//  - dynamic(subst(1)) ->* []() -> int& { static int x = 0; return x; };
//      // "dynamic cannot serve a reference-returning callable: std::any cannot carry references; use a concrete
//      policy, or return a pointer"
//  - (subst(8) | subst(9)) ->* ...;         // "the left policy never passes through; alternatives after it are
//  unreachable"

UNITTEST("defer across threads")
{
  using namespace cuda::experimental::stf;
  namespace pol = cuda::experimental::stf::sump;

  // One worker fails; the exception travels as a value. The worker is joined (and its
  // thread object gone) before handling: the exception_ptr alone keeps the exception
  // alive, so the handler may outlive the worker by any margin.
  ::std::exception_ptr __slot;
  ::std::thread __worker([&__slot] {
    __slot = pol::defer->*[]() -> ::std::exception_ptr {
      throw ::std::runtime_error("worker failed");
    };
  });
  __worker.join();
  EXPECT(__slot != nullptr);

  bool __handled = false;
  ::std::thread __handler([&__slot, &__handled] {
    _CCCL_TRY
    {
      ::std::rethrow_exception(__slot);
    }
    _CCCL_CATCH ([[maybe_unused]] const ::std::runtime_error& __e)
    {
      __handled = true;
    }
    _CCCL_CATCH_ALL {}
  });
  __handler.join();
  EXPECT(__handled);

  // N workers, one handler: even workers fail, odd workers answer "no exception".
  constexpr int __n = 4;
  ::std::exception_ptr __slots[__n];
  ::std::thread __workers[__n];
  for (int __i = 0; __i < __n; ++__i)
  {
    __workers[__i] = ::std::thread([&__slots, __i] {
      __slots[__i] = pol::defer->*[__i]() -> ::std::exception_ptr {
        if (__i % 2 == 0)
        {
          throw ::std::logic_error("even worker");
        }
        return ::std::exception_ptr{};
      };
    });
  }
  for (auto& __t : __workers)
  {
    __t.join();
  }
  int __failures = 0;
  for (auto& __s : __slots)
  {
    if (__s)
    {
      _CCCL_TRY
      {
        ::std::rethrow_exception(__s);
      }
      _CCCL_CATCH ([[maybe_unused]] const ::std::logic_error& __e)
      {
        ++__failures;
      }
      _CCCL_CATCH_ALL {}
    }
  }
  EXPECT(__failures == 2);
};

UNITTEST("error sinks")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  //! [error sinks]
  // The C library also declares ::abort, so under a using-directive the typed one is picked
  // by name; qualifying every use works as well.
  using cuda::experimental::stf::sump::abort;
  int value = 0;
  abort->*[&] {
    value = 42; // would report and abort the application if this code threw
  };
  terminate->*[] {};
  notify->*[] {}; // would report the exception on stderr and carry on
  const int answer = ::cuda::experimental::stf::sump::subst(-1)->*[] {
    return 42; // would yield -1 instead if this code threw
  };
  EXPECT(value == 42);
  EXPECT(answer == 42);
  //! [error sinks]

  // A terminating handler declares `nullval` and dies on its own terms; it stays out of the
  // way as long as nothing throws. A raw lambda of the right shape is a policy once it stands in a
  // composite; `noop &` is the identity that admits it.
  const auto die = [](const ::std::exception*, ::cuda::std::source_location, auto&) noexcept -> nullval {
    ::std::abort();
  };
  const int untouched = (noop & die)->*[] {
    return 7;
  };
  EXPECT(untouched == 7);

  // Any nullary callable whose declared result is `nullval` works as a terminating action.
  const auto bail = []() noexcept -> nullval {
    ::std::abort();
  };
  const int spared = (noop & bail)->*[] {
    return 9;
  };
  EXPECT(spared == 9);

  // A never-returning reaction goes with a reference result, since it never has to produce
  // one. The referent is static because nvcc reads a return of a by-reference capture as a
  // return of a local.
  static int target = 5;
  int& alias        = abort->*[]() -> int& {
    return target;
  };
  EXPECT(&alias == &target);

  // A replacement passed as an lvalue outlives the call, so it can stand in for a reference
  // result.
  int fallback = 42;
  int& picked  = ::cuda::experimental::stf::sump::subst(fallback)->*[]() -> int& {
    return target;
  };
  EXPECT(&picked == &target);

#  if _CCCL_HAS_EXCEPTIONS()
  int& supplanted = ::cuda::experimental::stf::sump::subst(fallback)->*[]() -> int& {
    throw ::std::runtime_error("no reference to give");
  };
  EXPECT(&supplanted == &fallback);

  const int ignored = noop->*[]() -> int {
    throw ::std::runtime_error("ignored");
  };
  EXPECT(ignored == 0);
  noop->*[] {
    throw 42;
  };

  // Effects can be plain lambdas: this one counts, and the chain, deciding nothing, takes the
  // default value.
  int hits        = 0;
  const auto tick = [&hits](const ::std::exception*, ::cuda::std::source_location, auto&) noexcept {
    ++hits;
  };
  const int ticked = (noop & tick)->*[]() -> int {
    throw ::std::runtime_error("counted");
  };
  EXPECT(ticked == 0);
  EXPECT(hits == 1);

  // Reporting somewhere other than stderr: notify(stream) is a configured copy of notify.
  ::FILE* const log = ::tmpfile();
  EXPECT(log);
  const auto site  = ::cuda::std::source_location::current();
  const int logged = notify(log).at(site)->*[]() -> int {
    throw ::std::runtime_error("boom");
  };
  EXPECT(logged == 0);
  // An exception that does not derive from std::exception reaches the handler as nullptr.
  notify(log).at(site)->*[] {
    throw 42;
  };
  EXPECT(::fseek(log, 0, SEEK_SET) == 0);
  char message[1024]{};
  char expected[1024]{};
  EXPECT(::fgets(message, sizeof(message), log));
  ::snprintf(
    expected, sizeof(expected), "errsink: %s(%u) in %s: boom\n", site.file_name(), site.line(), site.function_name());
  EXPECT(::std::string_view{message} == expected);
  EXPECT(::fgets(message, sizeof(message), log));
  ::snprintf(expected,
             sizeof(expected),
             "errsink: %s(%u) in %s: nonstandard exception\n",
             site.file_name(),
             site.line(),
             site.function_name());
  EXPECT(::std::string_view{message} == expected);
  ::fclose(log);

  // The ostream configuration produces the identical report.
  ::std::ostringstream stream_log;
  const int streamed = notify(stream_log).at(site)->*[]() -> int {
    throw ::std::runtime_error("streamed");
  };
  EXPECT(streamed == 0);
  {
    char streamed_expected[1024]{};
    ::snprintf(streamed_expected,
               sizeof(streamed_expected),
               "errsink: %s(%u) in %s: streamed\n",
               site.file_name(),
               site.line(),
               site.function_name());
    EXPECT(stream_log.str() == streamed_expected);
  }

  // Without an explicit location, a sink reports the line of the expression that applies it, for
  // `->*`, for `<<`, and for a composite alike.
  {
    ::std::ostringstream here_log;
    const unsigned yield_line = __LINE__ + 1;
    notify(here_log)->*[] {
      throw ::std::runtime_error("here");
    };
    const unsigned shift_line = __LINE__ + 1;
    notify(here_log) << [] {
      throw ::std::runtime_error("here");
    };
    const unsigned composite_line = __LINE__ + 1;
    (notify(here_log) & ::cuda::experimental::stf::sump::subst(1))->*[]() -> int {
      throw ::std::runtime_error("here");
    };
    // Compilers differ in which line of a multi-line expression they report, so any line of the
    // expression's span counts. On a miss the result is the whole report, for the failure message.
    const ::std::string text = here_log.str();
    const ::std::string file = ::cuda::std::source_location::current().file_name();
    const auto reported      = [&](unsigned first) -> ::std::string {
      for (unsigned line = first; line < first + 3; ++line)
      {
        if (text.find(file + "(" + ::std::to_string(line) + ")") != ::std::string::npos)
        {
          return "reported";
        }
      }
      return ::std::string{text}; // the whole report, for the failure message
    };
    EXPECT(reported(yield_line) == "reported");
    EXPECT(reported(shift_line) == "reported");
    EXPECT(reported(composite_line) == "reported");
  }

  // `defer` captures instead of reacting: the callable supplies an empty pointer on success;
  // a throw yields the active exception, ready for a later rethrow — non-std included.
  const ::std::exception_ptr clean = defer->*[] {
    return ::std::exception_ptr{};
  };
  EXPECT(!clean);
  const ::std::exception_ptr held = defer->*[]() -> ::std::exception_ptr {
    throw ::std::runtime_error("deferred");
  };
  EXPECT(!!held);
  bool rethrown = false;
  try
  {
    ::std::rethrow_exception(held);
  }
  catch (const ::std::runtime_error& e)
  {
    rethrown = ::std::string_view{e.what()} == "deferred";
  }
  EXPECT(rethrown);
  const ::std::exception_ptr odd = defer->*[]() -> ::std::exception_ptr {
    throw 42;
  };
  EXPECT(!!odd);

  // A replacement value stands in for the result, converted to the callable's result type;
  // a bare value is admitted by the algebra (`noop & 42`); subst is the documented spelling.
  const int replaced = (noop & 42)->*[]() -> int {
    throw ::std::runtime_error("replaced");
  };
  EXPECT(replaced == 42);
  const double widened = ::cuda::experimental::stf::sump::subst(42)->*[]() -> double {
    throw 42;
  };
  EXPECT(widened == 42.0);

  // The value is moved into the result, so a move-only replacement works.
  struct movable
  {
    int v;
    _CCCL_HOST explicit movable(int value_)
        : v(value_)
    {}
    movable(const movable&) = delete;
    movable(movable&&)      = default;
  };
  const movable moved = ::cuda::experimental::stf::sump::subst(movable{7})->*[]() -> movable {
    throw 42;
  };
  EXPECT(moved.v == 7);
#  endif // _CCCL_HAS_EXCEPTIONS()
};

UNITTEST("policy algebra")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
#  if _CCCL_HAS_EXCEPTIONS()
  // Vocabulary for observing effect order.
  ::std::string trace;
  const auto mark = [&trace](char c) {
    return [&trace, c](const ::std::exception*, ::cuda::std::source_location, auto&) noexcept {
      trace += c;
    };
  };

  // & sequences left to right; the last element answers.
  trace.clear();
  const int r1 = (noop & mark('a') & mark('b') & ::cuda::experimental::stf::sump::subst(3))->*[]() -> int {
    throw ::std::runtime_error("x");
  };
  EXPECT(r1 == 3);
  EXPECT(trace == "ab");

  // & is associative (behaviorally).
  trace.clear();
  const int r2 = ((noop & mark('a') & mark('b')) & ::cuda::experimental::stf::sump::subst(3))->*[]() -> int {
    throw ::std::runtime_error("x");
  };
  trace += '|';
  const int r3 = (noop & (mark('a') & (mark('b') & ::cuda::experimental::stf::sump::subst(3))))->*[]() -> int {
    throw ::std::runtime_error("x");
  };
  EXPECT(r2 == 3);
  EXPECT(r3 == 3);
  EXPECT(trace == "ab|ab");

  // noop is the identity of &.
  trace.clear();
  const int r4 = (noop & mark('a') & ::cuda::experimental::stf::sump::subst(1))->*[]() -> int {
    throw ::std::runtime_error("x");
  };
  const int r5 = (mark('a') & ::cuda::experimental::stf::sump::subst(1))->*[]() -> int {
    throw ::std::runtime_error("x");
  };
  EXPECT(r4 == 1);
  EXPECT(r5 == 1);
  EXPECT(trace == "aa");

  // | alternation: the left side gets first claim; declining (throwing) passes to the right.
  // fwd is |'s identity.
  const int r6 = (fwd | ::cuda::experimental::stf::sump::subst(7))->*[]() -> int {
    throw ::std::runtime_error("x");
  };
  EXPECT(r6 == 7);
  const int r7 =
    (::cuda::experimental::stf::sump::if_isa<::std::runtime_error>(::cuda::experimental::stf::sump::subst(8)) | fwd)
      ->*[]() -> int {
    throw ::std::runtime_error("x");
  };
  EXPECT(r7 == 8);

  // if_isa reconstructs the catch ladder: matching type handles, mismatch falls through,
  // non-std exceptions always decline.
  const int r8 = (::cuda::experimental::stf::sump::if_isa<::std::logic_error>(::cuda::experimental::stf::sump::subst(1))
                  | ::cuda::experimental::stf::sump::subst(2))
                   ->*[]() -> int {
    throw ::std::logic_error("l");
  };
  EXPECT(r8 == 1);
  const int r9 = (::cuda::experimental::stf::sump::if_isa<::std::logic_error>(::cuda::experimental::stf::sump::subst(1))
                  | ::cuda::experimental::stf::sump::subst(2))
                   ->*[]() -> int {
    throw ::std::runtime_error("r");
  };
  EXPECT(r9 == 2);
  const int r10 = (::cuda::experimental::stf::sump::if_isa<::std::exception>(::cuda::experimental::stf::sump::subst(1))
                   | ::cuda::experimental::stf::sump::subst(2))
                    ->*[]() -> int {
    throw 42; // reaches the handler as nullptr: if_isa must decline
  };
  EXPECT(r10 == 2);

  // if_monomorphic is monomorphic: the exact dynamic type handles, everything else declines.
  const int rx1 =
    (::cuda::experimental::stf::sump::if_monomorphic<::std::logic_error>(::cuda::experimental::stf::sump::subst(1))
     | ::cuda::experimental::stf::sump::subst(2))
      ->*[]() -> int {
    throw ::std::logic_error{"exact"};
  };
  EXPECT(rx1 == 1);
  const int rx2 =
    (::cuda::experimental::stf::sump::if_monomorphic<::std::logic_error>(::cuda::experimental::stf::sump::subst(1))
     | ::cuda::experimental::stf::sump::subst(2))
      ->*[]() -> int {
    throw ::std::domain_error{"derived, so no exact match"};
  };
  EXPECT(rx2 == 2);
  const int rx3 =
    (::cuda::experimental::stf::sump::if_monomorphic<::std::logic_error>(::cuda::experimental::stf::sump::subst(1))
     | ::cuda::experimental::stf::sump::subst(2))
      ->*[]() -> int {
    throw 42; // non-std: the funnel is null, if_monomorphic must decline
  };
  EXPECT(rx3 == 2);
  // Layered severity: the exact type recovers, the rest of its cone takes the next arm.
  const int rx4 =
    (::cuda::experimental::stf::sump::if_monomorphic<::std::logic_error>(::cuda::experimental::stf::sump::subst(1))
     | ::cuda::experimental::stf::sump::if_isa<::std::logic_error>(::cuda::experimental::stf::sump::subst(2)))
      ->*[]() -> int {
    throw ::std::domain_error{"cone remainder"};
  };
  EXPECT(rx4 == 2);

  // Derived-to-base matching, like a real catch clause.
  const int r11 = (::cuda::experimental::stf::sump::if_isa<::std::exception>(::cuda::experimental::stf::sump::subst(1))
                   | ::cuda::experimental::stf::sump::subst(2))
                    ->*[]() -> int {
    throw ::std::runtime_error("derived");
  };
  EXPECT(r11 == 1);

  // Multi-type: either listed exception is claimed; others decline.
  {
    const int a =
      (::cuda::experimental::stf::sump::if_isa<::std::logic_error, ::std::overflow_error>(
         ::cuda::experimental::stf::sump::subst(1))
       | ::cuda::experimental::stf::sump::subst(2))
        ->*[]() -> int {
      throw ::std::overflow_error("o");
    };
    EXPECT(a == 1);
    const int b =
      (::cuda::experimental::stf::sump::if_isa<::std::logic_error, ::std::overflow_error>(
         ::cuda::experimental::stf::sump::subst(1))
       | ::cuda::experimental::stf::sump::subst(2))
        ->*[]() -> int {
      throw ::std::runtime_error("r");
    };
    EXPECT(b == 2);
  }

  // The correct cascade order -- derived before base -- is legal and behaves.
  {
    const int a =
      (::cuda::experimental::stf::sump::if_isa<::std::runtime_error>(::cuda::experimental::stf::sump::subst(1))
       | ::cuda::experimental::stf::sump::if_isa<::std::exception>(::cuda::experimental::stf::sump::subst(2)))
        ->*[]() -> int {
      throw ::std::runtime_error("r");
    };
    EXPECT(a == 1);
    const int b =
      (::cuda::experimental::stf::sump::if_isa<::std::runtime_error>(::cuda::experimental::stf::sump::subst(1))
       | ::cuda::experimental::stf::sump::if_isa<::std::exception>(::cuda::experimental::stf::sump::subst(2)))
        ->*[]() -> int {
      throw ::std::logic_error("l");
    };
    EXPECT(b == 2);
  }

  // A declining inner policy keeps the right arm live even under a broader left guard: the
  // starved-arm theorem requires a never-declining inner, and this inner declines non-matches.
  {
    const int v =
      (::cuda::experimental::stf::sump::if_isa<::std::exception>(
         ::cuda::experimental::stf::sump::if_isa<::std::runtime_error>(::cuda::experimental::stf::sump::subst(1)))
       | ::cuda::experimental::stf::sump::subst(2))
        ->*[]() -> int {
      throw ::std::logic_error("l");
    };
    EXPECT(v == 2);
  }

  // Nonstandard exception types work as guards: matching is by catch-clause rules.
  {
    const int a = (::cuda::experimental::stf::sump::if_isa<int>(::cuda::experimental::stf::sump::subst(-7))
                   | ::cuda::experimental::stf::sump::subst(0))
                    ->*[]() -> int {
      throw 42;
    };
    EXPECT(a == -7);
    const int b = (::cuda::experimental::stf::sump::if_isa<int>(::cuda::experimental::stf::sump::subst(-7))
                   | ::cuda::experimental::stf::sump::subst(0))
                    ->*[]() -> int {
      throw 3.14;
    };
    EXPECT(b == 0);
  }

  // Negative-compile expectations (do not compile; kept as comments near the code they guard):
  //  - if_isa<::std::exception, ::std::runtime_error>(subst(1));
  //      -> "... the Derived entry is dead (Base already claims it)"
  //  - if_isa<::std::runtime_error, ::std::runtime_error>(subst(1));
  //      -> same (a duplicate subsumes itself)

  // & binds tighter than |, so the ladder below parses as intended without parentheses.
  trace.clear();
  const int r12 =
    (::cuda::experimental::stf::sump::if_isa<::std::logic_error>(::cuda::experimental::stf::sump::subst(1))
     | mark('n') & ::cuda::experimental::stf::sump::subst(2))
      ->*[]() -> int {
    throw ::std::runtime_error("r");
  };
  EXPECT(r12 == 2);
  EXPECT(trace == "n");

  // An unanswered chain propagates: retry alone rethrows after exhaustion.
  int attempts = 0;
  bool escaped = false;
  try
  {
    (retry * 2)->*[&] {
      ++attempts;
      throw ::std::runtime_error("always");
    };
  }
  catch (const ::std::runtime_error&)
  {
    escaped = true;
  }
  EXPECT(escaped);
  EXPECT(attempts == 3); // 1 first try + 2 re-invocations

  // retry | terminal: the terminal handles the exhausted failure. Success stops the loop.
  attempts      = 0;
  const int r13 = (retry * 5 | ::cuda::experimental::stf::sump::subst(-1))->*[&]() -> int {
    if (++attempts < 3)
    {
      throw ::std::runtime_error("transient");
    }
    return 99;
  };
  EXPECT(r13 == 99);
  EXPECT(attempts == 3);

  attempts      = 0;
  const int r14 = (retry * 1 | ::cuda::experimental::stf::sump::subst(-1))->*[&]() -> int {
    ++attempts;
    throw ::std::runtime_error("always");
  };
  EXPECT(r14 == -1);
  EXPECT(attempts == 2);

  // noexcept surface: chains of nothrow hooks keep operator<< noexcept; fwd removes it.
  // The locations are explicit: under nvcc in C++17 mode with a gcc host, evaluating the
  // defaulted source_location::current() argument inside a noexcept operand reads as
  // potentially throwing (the __builtin_LINE machinery), which would taint the query with
  // something these assertions do not mean to test.
  static_assert(noexcept(notify.at(::cuda::std::source_location{})->*::cuda::std::declval<void (&)()>()),
                "nothrow policy chain must keep the expression noexcept");
  static_assert(!noexcept(fwd.at(::cuda::std::source_location{})->*::cuda::std::declval<void (&)()>()),
                "a throwing policy must surface in the expression's noexcept");
  static_assert(noexcept(notify.at(::cuda::std::source_location{}) << ::cuda::std::declval<void (&)()>()),
                "<< keeps a nothrow policy chain noexcept");
  static_assert(!noexcept(fwd.at(::cuda::std::source_location{}) << ::cuda::std::declval<void (&)()>()),
                "<< surfaces a throwing policy");

  // Identity elimination is type-level: composing with a neutral element adds no wrapper.
  static_assert(::cuda::std::is_same_v<decltype(noop & ::cuda::experimental::stf::sump::subst(1)),
                                       decltype(::cuda::experimental::stf::sump::subst(1))>,
                "noop is eliminated on the left");
  static_assert(::cuda::std::is_same_v<decltype(notify & noop), notify_t>, "noop is eliminated on the right");
  static_assert(::cuda::std::is_same_v<decltype(fwd | ::cuda::experimental::stf::sump::subst(1)),
                                       decltype(::cuda::experimental::stf::sump::subst(1))>,
                "fwd is eliminated on the left");
  static_assert(::cuda::std::is_same_v<decltype(retry | fwd), retry_t>,
                "fwd is eliminated on the right (the left must be able to forward)");

  // noop & abort eliminates to abort itself -- no adapter in the type.
  static_assert(::cuda::std::is_same_v<decltype(noop & sump::abort), abort_t>,
                "abort is a policy; elimination returns it bare");
  {
    using cuda::experimental::stf::sump::abort; // block-scope: hides ::abort
    const int kept = (noop & abort)->*[] {
      return 11;
    };
    EXPECT(kept == 11);
  }
  // (Death paths are untestable here; the report-then-die contract is by inspection.)

  // Behavior after elimination is unchanged (the r6/r7 identity tests above already
  // exercise the runtime side; keep them).

  // Uniform normal forms: identity elimination is idempotent for every operand,
  // including raw callables (which now normalize to a tagged adapter).
  {
    auto raw = [](const ::std::exception*, const ::cuda::std::source_location, auto&) {
      return 5;
    };
    static_assert(::cuda::std::is_same_v<decltype(noop & raw), decltype(noop & (noop & raw))>,
                  "normalization is idempotent: eliminating noop twice adds nothing");
    static_assert(::cuda::std::is_same_v<decltype(noop & raw), decltype((noop & raw) & noop)>,
                  "left and right elimination agree on the normal form");
    const int v = (noop & raw)->*[]() -> int {
      throw ::std::runtime_error("x");
    };
    EXPECT(v == 5);
  }

  // Raw-lambda chains headed by noop keep working across the new adapter.
  // (The existing r1..r4 heading-noop tests already cover this; they must
  //  still pass unmodified.)

  // Negative-compile expectations (do not compile; kept as comments near the code they guard):
  //  - (if_isa<::std::exception>(subst(1)) | if_isa<::std::runtime_error>(subst(2))) ->* ...;
  //      -> "the left type guard already claims every exception type the right arm lists; ..."
  //  5b. (if_isa<std::logic_error>(subst(1)) | if_monomorphic<std::logic_error>(subst(2))) ->* ...
  //      -> same message: the cone on the left starves the exact entry inside it
  //  - (subst(8) | subst(9)) ->* []() -> int { throw 1; };
  //      -> "the left policy never passes through; alternatives after it are unreachable"
#  endif // _CCCL_HAS_EXCEPTIONS()
};

UNITTEST("alternation and repetition nested under & and |")
{
  // Regression: a value-answering `|` (or `*`) as a non-outermost operand. The capability probes
  // call composite hooks with a `void (&)()` archetype; with a deduced return type that
  // instantiated the body, whose `__interpret_answer<void>` of a `subst` arm hard-failed. The
  // same expressions written with the alternation outermost always compiled, which is why the
  // documented forms (`notify & retry * 3 | subst(-1)`) never exposed it.
  using namespace ::cuda::experimental::stf;
  using namespace ::cuda::experimental::stf::sump;
#  if _CCCL_HAS_EXCEPTIONS()
  struct key : ::std::logic_error
  {
    _CCCL_HOST key()
        : logic_error("key")
    {}
  };
  struct boom : ::std::runtime_error
  {
    _CCCL_HOST boom()
        : runtime_error("boom")
    {}
  };
  const auto throw_boom = []() -> int {
    throw boom();
  };
  const auto throw_key = []() -> int {
    throw key();
  };
  const auto throw_other = []() -> int {
    throw ::std::overflow_error("other");
  };
  ::std::ostringstream quiet;

  // `|` with a value answer as the right operand of `&` (the paper's figure shape).
  EXPECT(((notify(quiet)
           & (::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1))
              | ::cuda::experimental::stf::sump::subst(2)))
            ->*throw_boom)
         == 2);
  EXPECT(((notify(quiet)
           & (::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1))
              | ::cuda::experimental::stf::sump::subst(2)))
            ->*throw_key)
         == 1);

  // Three arms, both associations.
  EXPECT(((::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(2))
           | ::cuda::experimental::stf::sump::subst(3))
            ->*throw_boom)
         == 2);
  EXPECT(((::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(2))
           | ::cuda::experimental::stf::sump::subst(3))
            ->*throw_other)
         == 3);
  EXPECT(((::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1))
           | (::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(2))
              | ::cuda::experimental::stf::sump::subst(3)))
            ->*throw_key)
         == 1);
  EXPECT(((::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1))
           | (::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(2))
              | ::cuda::experimental::stf::sump::subst(3)))
            ->*throw_other)
         == 3);

  // `*` with a value-answering fallback, nested under `&`.
  int n                = 0;
  const auto third_try = [&]() -> int {
    ++n;
    if (n < 3)
    {
      throw boom();
    }
    return n;
  };
  EXPECT(((notify(quiet) & (retry * 2 | ::cuda::experimental::stf::sump::subst(-1)))->*third_try) == 3);
  n = 0;
  EXPECT(((notify(quiet) & (retry * 1 | ::cuda::experimental::stf::sump::subst(-1)))->*[&]() -> int {
           ++n;
           throw boom();
         })
         == -1);

  // An alternation of two sequences, each ending in a value answer.
  int effects     = 0;
  const auto tick = when([&](const ::std::exception*) {
    ++effects;
    return true;
  })(noop);
  EXPECT((((tick & ::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1)))
           | (tick & ::cuda::experimental::stf::sump::subst(2)))
            ->*throw_boom)
         == 2);
  EXPECT(effects == 2);

  // A named selector applies to several sinks; each application copies the predicate.
  int asked        = 0;
  const auto gated = when([&](const ::std::exception*) {
    return ++asked > 1;
  });
  EXPECT(((gated(::cuda::experimental::stf::sump::subst(1)) | gated(::cuda::experimental::stf::sump::subst(2))
           | ::cuda::experimental::stf::sump::subst(3))
            ->*throw_boom)
         == 2);
  EXPECT(asked == 2);

  // The outermost forms that always worked still do.
  EXPECT(((notify(quiet) & ::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::subst(2))
            ->*throw_boom)
         == 2);
  EXPECT(((retry * 2 | ::cuda::experimental::stf::sump::subst(-1))->*throw_boom) == -1);

  // Reference results keep their reference answer through a nested alternation.
  static int cell = 7;
  int& r          = (notify(quiet) & (::cuda::experimental::stf::sump::if_isa<key>(cell) | cell))->*[]() -> int& {
    throw boom();
  };
  EXPECT(&r == &cell);
#  endif // _CCCL_HAS_EXCEPTIONS()
};

// A test exception that forwards its message, at namespace scope on purpose: nvcc <= 12.9 in
// C++20 mode infers __host__ __device__ for a local class's special members inside an extended
// lambda, and the inherited std::runtime_error constructor is host-only (error #20011).
struct __ut_tagged_error : ::std::runtime_error
{
  using ::std::runtime_error::runtime_error;
};

UNITTEST("selecting arms decline by return")
{
  // A type guard, an exact guard, a translator or a predicate on the left of `|` (or under `*`)
  // is asked for its claim before it is invoked, so its decline is a returned no rather than a
  // `throw;`. The observable behaviour is unchanged on every path; what the test pins down is
  // the claim itself, the fallbacks to re-observation, and that predicates run exactly once.
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  using sump::__has_claim;
  using sump::__has_pure_claim;
  struct key : ::std::logic_error
  {
    _CCCL_HOST key()
        : logic_error("key")
    {}
  };
  struct boom : ::std::runtime_error
  {
    _CCCL_HOST boom()
        : runtime_error("boom")
    {}
  };
  const auto throw_boom = []() -> int {
    throw boom();
  };
  const auto throw_key = []() -> int {
    throw key();
  };
  const auto throw_other = []() -> int {
    throw ::std::overflow_error("other");
  };
  const auto throw_int = []() -> int {
    throw 42;
  };
  const key k;
  const boom b;

  // The claims of the selecting policies.
  const auto only = ::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1));
  EXPECT(only.__claims(&k) == __claim::__yes);
  EXPECT(only.__claims(&b) == __claim::__no);
  EXPECT(only.__claims(nullptr) == __claim::__unknown); // a non-std exception: re-observe
  const auto only_int = ::cuda::experimental::stf::sump::if_isa<int>(::cuda::experimental::stf::sump::subst(1));
  EXPECT(only_int.__claims(&k) == __claim::__unknown); // a non-class listed type: re-observe
  const auto exact = ::cuda::experimental::stf::sump::if_monomorphic<key>(::cuda::experimental::stf::sump::subst(1));
  EXPECT(exact.__claims(&k) == __claim::__yes);
  EXPECT(exact.__claims(&b) == __claim::__no);
  EXPECT(exact.__claims(nullptr) == __claim::__no); // exact matching declines what it cannot name
  const auto conv = translate<key, boom>;
  EXPECT(conv.__claims(&k) == __claim::__yes);
  EXPECT(conv.__claims(&b) == __claim::__no);
  EXPECT(conv.__claims(nullptr) == __claim::__unknown);

  // Composites: an alternation of pure claims has one; a sequence has its head's; a predicate's
  // is not pure, so a composite does not ask it ahead of its position.
  auto two = ::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(2));
  static_assert(__has_pure_claim<decltype(two)>);
  EXPECT(two.__claims(&k) == __claim::__yes);
  EXPECT(two.__claims(&b) == __claim::__yes);
  const ::std::overflow_error other("other");
  EXPECT(two.__claims(&other) == __claim::__no);
  // NOLINTNEXTLINE(misc-const-correctness)
  auto guarded = when([](const ::std::exception*) {
    return true;
  })(::cuda::experimental::stf::sump::subst(1));
  static_assert(__has_claim<decltype(guarded)>);
  static_assert(!__has_pure_claim<decltype(guarded)>);
  static_assert(!__has_claim<decltype(notify & ::cuda::experimental::stf::sump::subst(1))>);
  static_assert(!__has_claim<decltype(::cuda::experimental::stf::sump::subst(1))>);
  static_assert(__has_pure_claim<
                decltype(::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1)) * 2)>);
  // A guard claims only when its policy has an exception hook. Here noop has one (it answers
  // Nothing), so the guard claims as any other and a decline reaches the next arm.
  static_assert(__has_claim<decltype(::cuda::experimental::stf::sump::if_isa<key>(noop))>);
  static_assert(__has_claim<decltype(::cuda::experimental::stf::sump::if_monomorphic<key>(noop))>);
  EXPECT(((::cuda::experimental::stf::sump::if_isa<key>(noop) & ::cuda::experimental::stf::sump::subst(1)
           | ::cuda::experimental::stf::sump::subst(2))
            ->*throw_key)
         == 1);
  EXPECT(((::cuda::experimental::stf::sump::if_monomorphic<key>(noop) & ::cuda::experimental::stf::sump::subst(1)
           | ::cuda::experimental::stf::sump::subst(2))
            ->*throw_boom)
         == 2);

  // Behaviour on every path of a ladder, the non-std exception included.
  const auto ladder =
    ::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1))
    | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(2))
    | ::cuda::experimental::stf::sump::if_monomorphic<::std::overflow_error>(::cuda::experimental::stf::sump::subst(3))
    | ::cuda::experimental::stf::sump::subst(0);
  EXPECT(((ladder)->*throw_key) == 1);
  EXPECT(((ladder)->*throw_boom) == 2);
  EXPECT(((ladder)->*throw_other) == 3);
  EXPECT(((ladder)->*throw_int) == 0);
  EXPECT(((::cuda::experimental::stf::sump::if_isa<int>(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(2))
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_int)
         == 1);
  EXPECT(((::cuda::experimental::stf::sump::if_isa<int>(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(2))
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_key)
         == 2);
  EXPECT(((::cuda::experimental::stf::sump::if_isa<int>(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(2))
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_boom)
         == 0);

  // A translator on the left: a claimed exception is translated and the next arm sees the
  // translation; anything else passes untouched.
  EXPECT(
    ((translate<key, boom> | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(5))
      | ::cuda::experimental::stf::sump::subst(0))
       ->*throw_key)
    == 5);
  EXPECT(
    ((translate<key, boom> | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(5))
      | ::cuda::experimental::stf::sump::subst(0))
       ->*throw_boom)
    == 5);
  EXPECT(
    ((translate<key, boom> | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(5))
      | ::cuda::experimental::stf::sump::subst(0))
       ->*throw_other)
    == 0);

  // The one-type form replaces every exception, a non-standard one included; a selector
  // restricts the source.
  static_assert(::cuda::std::is_same_v<decltype(translate<boom>), const translate_t<boom>>);
  static_assert(__has_pure_claim<decltype(translate<boom>)>);
  EXPECT(((translate<boom> | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(5))
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_key)
         == 5);
  EXPECT(((translate<boom> | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(5))
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_other)
         == 5);
  EXPECT(((translate<boom> | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(5))
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_int)
         == 5);
  EXPECT(((::cuda::experimental::stf::sump::if_isa<key>(translate<boom>)
           | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(5))
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_key)
         == 5);
  EXPECT(((::cuda::experimental::stf::sump::if_isa<key>(translate<boom>)
           | ::cuda::experimental::stf::sump::if_isa<boom>(::cuda::experimental::stf::sump::subst(5))
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_other)
         == 0);
  // The message crosses the translation when To takes a const char*; boom above does not, so
  // it is default-constructed.
  const auto first_char = ::cuda::experimental::stf::sump::thrown([](const ::std::exception& e) {
    return int(e.what()[0]);
  });
  EXPECT(((translate<__ut_tagged_error> | first_char)->*throw_key) == int('k'));
  EXPECT(((translate<boom> | first_char)->*throw_key) == int('b'));
  // A non-standard exception has no message; a To that takes one gets a fixed text.
  EXPECT(((translate<__ut_tagged_error> | first_char)->*throw_int) == int('n'));
  EXPECT(((translate<boom> | first_char)->*throw_int) == int('b'));

  // A predicate is evaluated exactly once, whether it claims or declines.
  int evals = 0;
  EXPECT(((when([&](const ::std::exception*) {
             ++evals;
             return false;
           })(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::subst(2))
            ->*throw_boom)
         == 2);
  EXPECT(evals == 1);
  evals = 0;
  EXPECT(((when([&](const ::std::exception*) {
             ++evals;
             return true;
           })(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::subst(2))
            ->*throw_boom)
         == 1);
  EXPECT(evals == 1);

  // A predicate that throws forwards its own exception, as any hook that throws does: the next
  // arm of `|` sees it, and under `*` it declines that repetition.
  int thrown          = 0;
  const auto bad_pred = [&](const ::std::exception*) -> bool {
    ++thrown;
    throw ::std::invalid_argument("predicate");
  };
  static_assert(!__nothrow_claim<decltype(when(bad_pred)(::cuda::experimental::stf::sump::subst(1)))>);
  static_assert(__nothrow_claim<decltype(two)>);
  EXPECT(((when(bad_pred)(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::if_isa<::std::invalid_argument>(::cuda::experimental::stf::sump::subst(3))
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_boom)
         == 3);
  EXPECT(thrown == 1);
  thrown = 0;
  EXPECT(((when(bad_pred)(::cuda::experimental::stf::sump::subst(1)) * 2
           | ::cuda::experimental::stf::sump::if_isa<::std::invalid_argument>(::cuda::experimental::stf::sump::subst(4))
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_boom)
         == 4);
  EXPECT(thrown == 2);

  // An effect ahead of a selecting arm still runs when that arm declines: the sequence's claim
  // is its head's, and `notify` has none.
  ::std::ostringstream out;
  EXPECT(((notify(out) & ::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1))
           | ::cuda::experimental::stf::sump::subst(2))
            ->*throw_boom)
         == 2);
  EXPECT(!out.str().empty());

  // Repetition: a type claim declines every repetition at once; a predicate is asked per
  // repetition and may claim on a later one.
  EXPECT(((::cuda::experimental::stf::sump::if_isa<key>(::cuda::experimental::stf::sump::subst(1)) * 3
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_boom)
         == 0);
  int asked = 0;
  EXPECT(((when([&](const ::std::exception*) {
             return ++asked >= 3;
           })(::cuda::experimental::stf::sump::subst(7))
             * 5
           | ::cuda::experimental::stf::sump::subst(0))
            ->*throw_boom)
         == 7);
  EXPECT(asked == 3);

  // The inner policy of a claimed guard may still decline, by throwing, and the next arm sees it.
  EXPECT(
    ((::cuda::experimental::stf::sump::if_isa<boom>(retry * 1) | ::cuda::experimental::stf::sump::subst(9))->*throw_boom)
    == 9);

  // Void callables through the same paths.
  ::std::ostringstream quiet;
  int ran = 0;
  (::cuda::experimental::stf::sump::if_isa<key>(notify(quiet))
   | ::cuda::experimental::stf::sump::if_isa<boom>(when([&](const ::std::exception*) {
       ++ran;
       return true;
     })(notify(quiet))))
      ->*[] {
            throw boom();
          };
  EXPECT(ran == 1);
  EXPECT(!quiet.str().empty());
};

UNITTEST("policy inventory")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
#  if _CCCL_HAS_EXCEPTIONS()
  // subst: eager value and lazy callable; a raw hook reacts to the exception.
  int lazy_calls = 0;
  const int s1   = ::cuda::experimental::stf::sump::subst([&lazy_calls] {
                   ++lazy_calls;
                   return 5;
                   })
                     ->*[]() -> int {
    return 1; // success: the lazy fallback must NOT run
  };
  EXPECT(s1 == 1);
  EXPECT(lazy_calls == 0);
  const int s2 = ::cuda::experimental::stf::sump::subst([&lazy_calls] {
                   ++lazy_calls;
                   return 5;
                 })
                   ->*[]() -> int {
    throw ::std::runtime_error("x");
  };
  EXPECT(s2 == 5);
  EXPECT(lazy_calls == 1);

  const int s3 =
    (noop &
     [](const ::std::exception* e, ::cuda::std::source_location, auto&) noexcept {
       return e ? 1 : 2;
     })
      ->*[]() -> int {
    throw 42;
  };
  EXPECT(s3 == 2); // non-std exception: the hook sees nullptr

  // A throwing lazy callable forwards its exception, as from any hook.
  const int s4 =
    (::cuda::experimental::stf::sump::subst([]() -> int {
       throw ::std::logic_error("lazy");
     })
     | ::cuda::experimental::stf::sump::if_isa<::std::logic_error>(::cuda::experimental::stf::sump::subst(6)))
      ->*[]() -> int {
    throw ::std::runtime_error("x");
  };
  EXPECT(s4 == 6);

  // defer composes now: report, then capture.
  ::std::ostringstream noted;
  const ::std::exception_ptr np = (notify(noted) & defer)->*[]() -> ::std::exception_ptr {
    throw ::std::runtime_error("noted+deferred");
  };
  EXPECT(!!np);
  EXPECT(noted.str().find("noted+deferred") != ::std::string::npos);

  // as_expected adapts to the callable's declared expected type on both paths.
  using _Result _CCCL_NODEBUG = ::cuda::std::expected<int, ::std::exception_ptr>;
  const auto good             = as_expected->*[]() -> _Result {
    return 5; // expected's converting constructor keeps the happy path natural
  };
  static_assert(::cuda::std::is_same_v<decltype(good), const _Result>,
                "the callable owns the as_expected expression type");
  EXPECT(good.has_value());
  // Dereference rather than .value(): value() would instantiate bad_expected_access, whose
  // inlined exception_ptr destructor trips a spurious gcc 14/15 -O3 maybe-uninitialized in
  // every TU that compiles these tests.
  EXPECT(*good == 5);

  const auto bad = as_expected->*[]() -> _Result {
    throw ::std::runtime_error("wrapped");
  };
  EXPECT(!bad.has_value());
  bool wrapped = false;
  try
  {
    ::std::rethrow_exception(bad.error());
  }
  catch (const ::std::runtime_error& e)
  {
    wrapped = ::std::string_view{e.what()} == "wrapped";
  }
  EXPECT(wrapped);
#  endif // _CCCL_HAS_EXCEPTIONS()
};

UNITTEST("re-running policies")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;

#  if _CCCL_HAS_EXCEPTIONS()
  // retry | retry: attempts add up (1 initial + 1 + 1).
  {
    int calls    = 0;
    bool escaped = false;
    try
    {
      // NOLINTNEXTLINE(misc-redundant-expression) -- p | p is what this test exercises
      (retry | retry)->*[&]() -> int {
        ++calls;
        throw ::std::runtime_error("always");
      };
    }
    catch (const ::std::runtime_error&)
    {
      escaped = true;
    }
    EXPECT(escaped);
    EXPECT(calls == 3);
  }

  // Success on a re-attempt returns the callable's result.
  {
    int calls   = 0;
    const int v = (retry * 3)->*[&] {
      if (++calls < 3)
      {
        throw ::std::runtime_error("transient");
      }
      return 42;
    };
    EXPECT(v == 42);
    EXPECT(calls == 3);
  }

  // Void callable: re-attempt success completes the void expression.
  {
    int calls = 0;
    retry->*[&] {
      if (++calls < 2)
      {
        throw ::std::runtime_error("once");
      }
    };
    EXPECT(calls == 2);
  }

  // Effect between attempt groups: the right |-arm's effect fires before its retry.
  {
    int calls = 0;
    int notes = 0;
    auto note = [&](const ::std::exception*, const ::cuda::std::source_location, auto&) {
      ++notes;
    };
    bool escaped = false;
    try
    {
      (retry | (note & retry))->*[&]() -> int {
        ++calls;
        throw ::std::runtime_error("always");
      };
    }
    catch (...)
    {
      escaped = true;
    }
    EXPECT(escaped);
    EXPECT(calls == 3); // 1 initial + 1 (left) + 1 (right, after the note)
    EXPECT(notes == 1);
  }

  // Exhausted retry answered by a | fallback.
  {
    int calls   = 0;
    const int v = (retry * 2 | ::cuda::experimental::stf::sump::subst(-1))->*[&]() -> int {
      ++calls;
      throw ::std::runtime_error("always");
    };
    EXPECT(v == -1);
    EXPECT(calls == 3);
  }

  // A plain noop arm after retry: Nothing, so the expression takes its default value.
  {
    int calls   = 0;
    const int v = (retry | noop)->*[&]() -> int {
      ++calls;
      throw ::std::runtime_error("always");
    };
    EXPECT(v == 0);
    EXPECT(calls == 2);
  }

  // if_isa restricts what gets re-run: wrong type declines without re-running.
  {
    int calls   = 0;
    const int v = (::cuda::experimental::stf::sump::if_isa<::std::logic_error>(retry * 5)
                   | ::cuda::experimental::stf::sump::subst(-1))
                    ->*[&]() -> int {
      ++calls;
      throw ::std::runtime_error("not a logic_error");
    };
    EXPECT(v == -1);
    EXPECT(calls == 1); // no re-runs: if_isa declined before retry saw it
  }
  {
    int calls   = 0;
    const int v = (::cuda::experimental::stf::sump::if_isa<::std::logic_error>(retry * 2)
                   | ::cuda::experimental::stf::sump::subst(-1))
                    ->*[&]() -> int {
      ++calls;
      throw ::std::logic_error("is one");
    };
    EXPECT(v == -1);
    EXPECT(calls == 3); // re-run twice, exhausted, then the fallback
  }

  // Re-attempt success preserves the callable's declared boundary type.
  {
    using _Result _CCCL_NODEBUG = ::cuda::std::expected<int, ::std::exception_ptr>;
    int calls                   = 0;
    const auto r                = (retry | as_expected)->*[&]() -> _Result {
      if (++calls < 2)
      {
        throw ::std::runtime_error("once");
      }
      return 7;
    };
    EXPECT(r.has_value());
    EXPECT(*r == 7);
    EXPECT(calls == 2);
  }
  {
    int calls     = 0;
    const auto ep = (retry | defer)->*[&]() -> ::std::exception_ptr {
      if (++calls < 2)
      {
        throw ::std::runtime_error("once");
      }
      return {};
    };
    EXPECT(!ep); // empty: the re-attempt succeeded and the callable supplied the value
    EXPECT(calls == 2);
  }

  // A raw 3-arg lambda is a policy and may re-run.
  {
    int calls = 0;
    const int v =
      (noop &
       [](const ::std::exception*, auto, auto& __fn) {
         return __fn();
       })
        ->*[&]() -> int {
      if (++calls < 2)
      {
        throw ::std::runtime_error("once");
      }
      return 5;
    };
    EXPECT(v == 5);
    EXPECT(calls == 2);
  }

  // References survive re-running: the re-run hands back the same object, not a copy
  // (this is why the hooks are decltype(auto), not auto).
  {
    static int obj = 5;
    int calls      = 0;
    int& r         = retry->*[&]() -> int& {
      if (++calls < 2)
      {
        throw ::std::runtime_error("once");
      }
      return obj;
    };
    EXPECT(&r == &obj);
    EXPECT(calls == 2);
  }

  // noexcept surface: a re-running chain is never noexcept (explicit location; see
  // the existing comment about nvcc + gcc host and defaulted current()).
  static_assert(!noexcept(retry.at(::cuda::std::source_location{})->*::cuda::std::declval<int (&)()>()),
                "a re-running reaction can always decline");

  // Negative-compile expectations (do not compile; kept as comments near the code they guard):
  //  - (subst(1) | retry) ->* ...;
  //      -> "the left policy never passes through; ..." (existing theorem, unchanged)
  //  - as_expected ->* []() -> int { ... };
  //      -> "as_expected requires the callable to return a cuda::std::expected instantiation"
#  endif // _CCCL_HAS_EXCEPTIONS()
};

// Helper exception types for the tests below, at namespace scope on purpose: nvcc <= 12.9 in
// C++20 mode infers __host__ __device__ for a local class's special members inside an extended
// lambda, and the inherited std::runtime_error constructor is host-only (error #20011).
struct __ut_error_from_exception
{
  int marker;

  _CCCL_HOST_API explicit __ut_error_from_exception(const ::std::exception& __exception)
      : marker(__exception.what()[0])
  {}
};
struct __ut_low_error : ::std::runtime_error
{
  using ::std::runtime_error::runtime_error;
};
struct __ut_high_error : ::std::runtime_error
{
  using ::std::runtime_error::runtime_error;
};

#  if _CCCL_HAS_EXCEPTIONS()
// A target that cannot be copied.
struct __ut_move_only_error : ::std::runtime_error
{
  _CCCL_HOST_API __ut_move_only_error()
      : ::std::runtime_error("move-only")
  {}
  _CCCL_HIDE_FROM_ABI __ut_move_only_error(__ut_move_only_error&&) = default;
};

// Runs `__body` under `__sink`; reports the what() of the `_Caught` thrown, then "+nested" when
// the thrown object carries std::nested_exception at all, and "+cause" when a low error or an int
// was nested. A function template rather than a generic lambda inside the test body, for the
// reason given at __erasure_rejects.
template <class _Caught = __ut_high_error, class _Sink, class _Body>
_CCCL_HOST_API ::std::string __ut_nest_probe(const _Sink& __sink, _Body __body)
{
  ::std::string __seen;
  try
  {
    __sink->*__body;
  }
  catch (const _Caught& __exception)
  {
    __seen = __exception.what();
    if (dynamic_cast<const ::std::nested_exception*>(&__exception))
    {
      __seen += "+nested";
    }
    try
    {
      ::std::rethrow_if_nested(__exception);
    }
    catch (const __ut_low_error&)
    {
      __seen += "+cause";
    }
    catch (int)
    {
      __seen += "+cause"; // a non-standard cause
    }
  }
  return __seen;
}
#  endif // _CCCL_HAS_EXCEPTIONS()

UNITTEST("as_expected and defer")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;

#  if _CCCL_HAS_EXCEPTIONS()
  using _PtrResult _CCCL_NODEBUG = ::cuda::std::expected<int, ::std::exception_ptr>;
  using _RefResult _CCCL_NODEBUG = ::cuda::std::expected<int, __ut_error_from_exception>;
  static_assert(::cuda::__is_specialization_of_v<_PtrResult, ::cuda::std::expected>);
  static_assert(::cuda::__is_specialization_of_v<_RefResult, ::cuda::std::expected>);
  static_assert(!::cuda::__is_specialization_of_v<int, ::cuda::std::expected>);

  // The callable declares the boundary type; expected's converting constructor keeps a bare
  // success return natural.
  {
    const auto r = as_expected->*[]() -> _PtrResult {
      return 42;
    };
    static_assert(::cuda::std::is_same_v<decltype(r), const _PtrResult>);
    EXPECT(r.has_value());
    EXPECT(*r == 42);
  }

  // First ladder rung: the error type accepts the active exception_ptr.
  {
    const auto r = as_expected->*[]() -> _PtrResult {
      throw ::std::runtime_error("captured");
    };
    EXPECT(!r.has_value());
    bool rethrown = false;
    try
    {
      ::std::rethrow_exception(r.error());
    }
    catch (const ::std::runtime_error& __exception)
    {
      rethrown = ::std::string_view{__exception.what()} == "captured";
    }
    EXPECT(rethrown);
  }

  // Second ladder rung: construct the error from the funneled std::exception.
  {
    const auto r = as_expected->*[]() -> _RefResult {
      throw ::std::runtime_error("reference");
    };
    EXPECT(!r.has_value());
    EXPECT(r.error().marker == 'r');
  }

  // A nonstandard exception cannot use the std::exception rung, so it declines unchanged.
  {
    bool escaped = false;
    try
    {
      static_cast<void>(as_expected->*[]() -> _RefResult {
        throw 42;
      });
    }
    catch (int)
    {
      escaped = true;
    }
    EXPECT(escaped);
  }

  // defer uses the same callable-owned type: empty on success, active pointer on failure.
  {
    const ::std::exception_ptr clean = defer->*[] {
      return ::std::exception_ptr{};
    };
    EXPECT(!clean);
    const ::std::exception_ptr held = defer->*[]() -> ::std::exception_ptr {
      throw ::std::logic_error("deferred");
    };
    EXPECT(!!held);
    bool rethrown = false;
    try
    {
      ::std::rethrow_exception(held);
    }
    catch (const ::std::logic_error& __exception)
    {
      rethrown = ::std::string_view{__exception.what()} == "deferred";
    }
    EXPECT(rethrown);
  }

  // Negative-compile expectations (do not compile; kept as comments near the code they guard):
  //  - as_expected ->* []() -> int { return 1; };
  //      -> "as_expected requires the callable to return a cuda::std::expected instantiation"
#  endif // _CCCL_HAS_EXCEPTIONS()
};

UNITTEST("guard translate delay backoff remember")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;

#  if _CCCL_HAS_EXCEPTIONS()
  // A true guard contributes an effect-only answer; a false guard declines its whole sequence.
  {
    const auto is_low = [](const ::std::exception* __exception) {
      return __exception && dynamic_cast<const __ut_low_error*>(__exception);
    };
    const int claimed =
      (when(is_low)(::cuda::experimental::stf::sump::subst(1)) | ::cuda::experimental::stf::sump::subst(2))->*[]()
      -> int {
      throw __ut_low_error("low");
    };
    const int declined =
      (when(is_low)(::cuda::experimental::stf::sump::subst(1)) | ::cuda::experimental::stf::sump::subst(2))->*[]()
      -> int {
      throw __ut_high_error("high");
    };
    EXPECT(claimed == 1);
    EXPECT(declined == 2);
  }
  {
    const int claimed =
      (when([](const ::std::exception* __exception) {
         return !__exception;
       })(::cuda::experimental::stf::sump::subst(5))
       | ::cuda::experimental::stf::sump::subst(6))
        ->*[]() -> int {
      throw 42;
    };
    EXPECT(claimed == 5);
  }
  {
    const int accepted =
      when([] {
        return true;
      })(::cuda::experimental::stf::sump::subst(3))
        ->*[]() -> int {
      throw __ut_low_error("low");
    };
    const int declined =
      (when([] {
         return false;
       })(::cuda::experimental::stf::sump::subst(3))
       | ::cuda::experimental::stf::sump::subst(4))
        ->*[]() -> int {
      throw __ut_low_error("low");
    };
    EXPECT(accepted == 3);
    EXPECT(declined == 4);
  }

  // translate<From, To>: a From becomes a To for the next typed arm; non-From declines.
  {
    const int v =
      (translate<__ut_low_error, __ut_high_error>
       | ::cuda::experimental::stf::sump::if_isa<__ut_high_error>(::cuda::experimental::stf::sump::subst(1)))
        ->*[]() -> int {
      throw __ut_low_error("cause");
    };
    EXPECT(v == 1);
    const int passed =
      (translate<__ut_low_error, __ut_high_error> | ::cuda::experimental::stf::sump::subst(2))->*[]() -> int {
      throw ::std::runtime_error("neither");
    };
    EXPECT(passed == 2);
  }

  // Nest keeps the original exception as the translated exception's cause. The cause is read
  // back through std::rethrow_if_nested; a translation has no cause to read.
  {
    static_assert(::cuda::std::is_same_v<decltype(nest<__ut_high_error>), const translate_t<__ut_high_error>>);
    static_assert(__has_pure_claim<decltype(nest<__ut_high_error>)>);
    static_assert(__has_pure_claim<decltype(nest<__ut_high_error>("context"))>);
    static_assert(__has_pure_claim<decltype(translate<__ut_high_error>("context"))>);

    const auto throw_low = [] {
      throw __ut_low_error("cause");
    };
    // The bare form builds the high error from the cause's message.
    EXPECT(::cuda::experimental::stf::__ut_nest_probe(nest<__ut_high_error>, throw_low) == "cause+nested+cause");
    // The argument form builds it up front, from arguments or from a ready-made object.
    EXPECT(::cuda::experimental::stf::__ut_nest_probe(nest<__ut_high_error>("context"), throw_low)
           == "context+nested+cause");
    EXPECT(::cuda::experimental::stf::__ut_nest_probe(nest<__ut_high_error>(__ut_high_error{"ready"}), throw_low)
           == "ready+nested+cause");
    // translate has the same two forms and drops the cause.
    EXPECT(::cuda::experimental::stf::__ut_nest_probe(translate<__ut_high_error>, throw_low) == "cause");
    EXPECT(::cuda::experimental::stf::__ut_nest_probe(translate<__ut_high_error>("context"), throw_low) == "context");
    // A non-standard cause is nested too, under the fixed message.
    EXPECT(::cuda::experimental::stf::__ut_nest_probe(
             nest<__ut_high_error>,
             [] {
               throw 42;
             })
           == "non-standard exception+nested+cause");
    // The two-type forms nest and take arguments as well.
    EXPECT(::cuda::experimental::stf::__ut_nest_probe(nest<__ut_low_error, __ut_high_error>, throw_low)
           == "cause+nested+cause");
    EXPECT(::cuda::experimental::stf::__ut_nest_probe(nest<__ut_low_error, __ut_high_error>("context"), throw_low)
           == "context+nested+cause");
    EXPECT(::cuda::experimental::stf::__ut_nest_probe(translate<__ut_low_error, __ut_high_error>("context"), throw_low)
           == "context");
    // A non-class From is matched by the typed catch alone; a std exception is never one.
    EXPECT(::cuda::experimental::stf::__ut_nest_probe(
             nest<int, __ut_high_error>("context"),
             [] {
               throw 42;
             })
           == "context+nested+cause");
    EXPECT(((translate<int, __ut_high_error>("context") | ::cuda::experimental::stf::sump::subst(2))->*[]() -> int {
             throw ::std::runtime_error("neither");
           })
           == 2);

    // A To that cannot be copied translates, and nests without its cause.
    EXPECT(::cuda::experimental::stf::__ut_nest_probe<__ut_move_only_error>(translate<__ut_move_only_error>, throw_low)
           == "move-only");
    EXPECT(::cuda::experimental::stf::__ut_nest_probe<__ut_move_only_error>(nest<__ut_move_only_error>, throw_low)
           == "move-only");
    // The stored To is copied into the thrown object, never moved.
    static_assert(
      ::cuda::std::is_same_v<decltype(nest<__ut_high_error>("context"))::__thrown_t, const __ut_high_error&>);

    // The nested object's dynamic type derives from the target: if_isa sees it, if_monomorphic does not.
    EXPECT(((nest<__ut_high_error>
             | ::cuda::experimental::stf::sump::if_isa<__ut_high_error>(::cuda::experimental::stf::sump::subst(1))
             | ::cuda::experimental::stf::sump::subst(2))
                ->*[]() -> int {
             throw __ut_low_error("cause");
           })
           == 1);
    EXPECT(
      ((nest<__ut_high_error>
        | ::cuda::experimental::stf::sump::if_monomorphic<__ut_high_error>(::cuda::experimental::stf::sump::subst(1))
        | ::cuda::experimental::stf::sump::subst(2))
           ->*[]() -> int {
        throw __ut_low_error("cause");
      })
      == 2);
    EXPECT(
      ((translate<__ut_high_error>
        | ::cuda::experimental::stf::sump::if_monomorphic<__ut_high_error>(::cuda::experimental::stf::sump::subst(1))
        | ::cuda::experimental::stf::sump::subst(2))
           ->*[]() -> int {
        throw __ut_low_error("cause");
      })
      == 1);
  }

  // Delay composes before each retry; test attempts rather than elapsed wall time.
  {
    int calls   = 0;
    const int v = ((::cuda::experimental::stf::sump::delay(::std::chrono::milliseconds{1}) & retry) * 2
                   | ::cuda::experimental::stf::sump::subst(-1))
                    ->*[&]() -> int {
      ++calls;
      throw __ut_low_error("always");
    };
    EXPECT(v == -1);
    EXPECT(calls == 3);
  }

  // Backoff owns its retry loop: exhaustion declines, while an early success answers.
  {
    int calls   = 0;
    const int v = (::cuda::experimental::stf::sump::backoff(2, ::std::chrono::milliseconds{1})
                   | ::cuda::experimental::stf::sump::subst(-1))
                    ->*[&]() -> int {
      ++calls;
      throw __ut_low_error("always");
    };
    EXPECT(v == -1);
    EXPECT(calls == 3);
  }
  {
    int calls   = 0;
    const int v = ::cuda::experimental::stf::sump::backoff(2, ::std::chrono::milliseconds{1})->*[&]() -> int {
      if (++calls == 1)
      {
        throw __ut_low_error("once");
      }
      return 8;
    };
    EXPECT(v == 8);
    EXPECT(calls == 2);
  }
  {
    int calls = 0;
    ::cuda::experimental::stf::sump::backoff(2, ::std::chrono::milliseconds{1})->*[&] {
      if (++calls == 1)
      {
        throw __ut_low_error("once");
      }
    };
    EXPECT(calls == 2);
  }

  // Remember observes successes and substitutes the latest one after a failure.
  {
    int last      = 1;
    const int got = ::cuda::experimental::stf::sump::remember(&last)->*[] {
      return 7;
    };
    EXPECT(got == 7);
    EXPECT(last == 7);

    const int stale = ::cuda::experimental::stf::sump::remember(&last)->*[]() -> int {
      throw __ut_low_error("offline");
    };
    EXPECT(stale == 7);

    const int fresh = ::cuda::experimental::stf::sump::remember(&last)->*[&] {
      return 9;
    };
    const int served = ::cuda::experimental::stf::sump::remember(&last)->*[&]() -> int {
      throw __ut_low_error("offline");
    };
    EXPECT(fresh == 9);
    EXPECT(last == 9);
    EXPECT(served == 9);
  }
  {
    int last = 0;
    // static: nvcc 12.0's cudafe flags returning a by-ref-captured local as
    // "returning reference to local variable" (#836, promoted); the capture
    // is valid, the old analysis just cannot see through it.
    static int source = 11;
    int& fresh        = ::cuda::experimental::stf::sump::remember(&last)->*[&]() -> int& {
      return source;
    };
    int& stale = ::cuda::experimental::stf::sump::remember(&last)->*[]() -> int& {
      throw __ut_low_error("offline");
    };
    EXPECT(&fresh == &source);
    EXPECT(last == 11);
    EXPECT(&stale == &last);
  }

  // remember over a shared cell: the policy co-owns it.
  {
    const auto cell = ::std::make_shared<int>(0);
    const int got   = ::cuda::experimental::stf::sump::remember(cell)->*[] {
      return 21;
    };
    EXPECT(got == 21);
    EXPECT(*cell == 21);
    const int stale = ::cuda::experimental::stf::sump::remember(cell)->*[]() -> int {
      throw ::std::runtime_error("offline");
    };
    EXPECT(stale == 21);
  }

  // always: every element runs on both paths; the original exception survives.
  {
    int notes = 0;
    auto note = [&](const ::std::exception*, const ::cuda::std::source_location, auto&) {
      ++notes;
    };
    const int ok = (::cuda::experimental::stf::sump::always(::cuda::experimental::stf::sump::subst(1), note)
                    | ::cuda::experimental::stf::sump::subst(2))
                     ->*[]() -> int {
      throw ::std::runtime_error("x");
    };
    EXPECT(ok == 1); // subst accepted; note also ran
    EXPECT(notes == 1);
  }
  {
    int notes = 0;
    auto note = [&](const ::std::exception*, const ::cuda::std::source_location, auto&) {
      ++notes;
    };
    bool escaped = false;
    try
    {
      ::cuda::experimental::stf::sump::always(fwd, note)->*[]() -> int {
        throw ::std::runtime_error("orig");
      };
    }
    catch (const ::std::runtime_error& e)
    {
      escaped = ::std::string_view{e.what()} == "orig";
    }
    EXPECT(escaped); // the head declined; note still ran; the ORIGINAL propagated
    EXPECT(notes == 1);
  }
  {
    int first  = 0;
    int second = 0;
    auto f     = [&](const ::std::exception*, const ::cuda::std::source_location, auto&) {
      ++first;
    };
    auto g = [&](const ::std::exception*, const ::cuda::std::source_location, auto&) {
      ++second;
    };
    bool escaped = false;
    try
    {
      ::cuda::experimental::stf::sump::always(fwd, f, g)->*[]() -> int {
        throw ::std::runtime_error("x");
      };
    }
    catch (...)
    {
      escaped = true;
    }
    EXPECT(escaped); // variadic: both finalizers ran despite the head declining
    EXPECT(first == 1);
    EXPECT(second == 1);
  }

  // Negative-compile expectations (do not compile; kept as comments near the code they guard):
  //  - (remember(value) | subst(0)) ->* ...;
  //      -> "the left policy never passes through; alternatives after it are unreachable"
  //  - (translate(fn) & subst(0)) ->* ...;
  //      -> "policies after a never-returning policy are unreachable"
  //  - remember(42);
  //      -> remember requires an lvalue to hold by reference
#  endif // _CCCL_HAS_EXCEPTIONS()
};

UNITTEST("repetition")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  static_assert(::cuda::std::is_empty_v<retry_t>, "retry is the stateless unit re-attempt");

#  if _CCCL_HAS_EXCEPTIONS()
  // retry * n: 1 + n attempts, then the last failure propagates.
  {
    int calls    = 0;
    bool escaped = false;
    try
    {
      (retry * 3)->*[&]() -> int {
        ++calls;
        throw ::std::runtime_error("always");
      };
    }
    catch (const ::std::runtime_error&)
    {
      escaped = true;
    }
    EXPECT(escaped);
    EXPECT(calls == 4);
  }

  // retry * n repeats in a loop, so a large count costs no stack: fails 20000 times, then
  // succeeds on the last re-attempt.
  {
    static_assert(::cuda::std::is_same_v<decltype(retry * 2), __policy_pow<retry_t>>);
    int calls     = 0;
    const int got = (retry * 20000)->*[&]() -> int {
      if (++calls <= 20000)
      {
        throw ::std::runtime_error("again");
      }
      return calls;
    };
    EXPECT(got == 20001);
    EXPECT(calls == 20001);
  }

  // p * 0 is fwd: no re-attempts, immediate decline.
  {
    int calls    = 0;
    bool escaped = false;
    try
    {
      (retry * 0)->*[&]() -> int {
        ++calls;
        throw ::std::runtime_error("once");
      };
    }
    catch (...)
    {
      escaped = true;
    }
    EXPECT(escaped);
    EXPECT(calls == 1);
  }

  // The flagship: (effect & retry) * 3 fires the effect before EACH re-attempt.
  {
    int calls = 0;
    int notes = 0;
    auto note = [&](const ::std::exception*, const ::cuda::std::source_location, auto&) {
      ++notes;
    };
    const int v = ((note & retry) * 3 | ::cuda::experimental::stf::sump::subst(-1))->*[&]() -> int {
      ++calls;
      throw ::std::runtime_error("always");
    };
    EXPECT(v == -1);
    EXPECT(calls == 4);
    EXPECT(notes == 3);
  }

  // Precedence contrast: notify-effect once, then the re-attempts.
  {
    int calls = 0;
    int notes = 0;
    auto note = [&](const ::std::exception*, const ::cuda::std::source_location, auto&) {
      ++notes;
    };
    const int v = (note & retry * 3 | ::cuda::experimental::stf::sump::subst(-1))->*[&]() -> int {
      ++calls;
      throw ::std::runtime_error("always");
    };
    EXPECT(v == -1);
    EXPECT(calls == 4);
    EXPECT(notes == 1);
  }

  // Success mid-repetition returns the callable's declared boundary type.
  {
    using _Result _CCCL_NODEBUG = ::cuda::std::expected<int, ::std::exception_ptr>;
    int calls                   = 0;
    const auto r                = (retry * 3 | as_expected)->*[&]() -> _Result {
      if (++calls < 3)
      {
        throw ::std::runtime_error("transient");
      }
      return 7;
    };
    EXPECT(r.has_value());
    EXPECT(*r == 7);
    EXPECT(calls == 3);
  }

  // The law p*(m+n) == p*m | p*n, observed through attempt counts.
  {
    int calls    = 0;
    bool escaped = false;
    try
    {
      (retry * 1 | retry * 2)->*[&]() -> int {
        ++calls;
        throw ::std::runtime_error("always");
      };
    }
    catch (...)
    {
      escaped = true;
    }
    EXPECT(escaped);
    EXPECT(calls == 4); // same as retry * 3
  }

  // Commuted form.
  {
    int calls   = 0;
    const int v = (2 * retry | ::cuda::experimental::stf::sump::subst(-1))->*[&]() -> int {
      ++calls;
      throw ::std::runtime_error("always");
    };
    EXPECT(v == -1);
    EXPECT(calls == 3);
  }

  // A plain declining arm repeats too: if_isa guards every iteration.
  {
    int calls   = 0;
    const int v = (::cuda::experimental::stf::sump::if_isa<::std::logic_error>(retry) * 5
                   | ::cuda::experimental::stf::sump::subst(-1))
                    ->*[&]() -> int {
      ++calls;
      throw ::std::runtime_error("not a logic_error");
    };
    EXPECT(v == -1);
    EXPECT(calls == 1); // declined on type before any re-run, every iteration vacuous
  }

  // Repetition preserves reference results too (the | walk is decltype(auto) throughout).
  {
    static int obj = 9;
    int calls      = 0;
    int& r         = (retry * 2)->*[&]() -> int& {
      if (++calls < 3)
      {
        throw ::std::runtime_error("transient");
      }
      return obj;
    };
    EXPECT(&r == &obj);
    EXPECT(calls == 3);
  }

  // Negative-compile expectations (do not compile; kept as comments near the code they guard):
  //  - (subst(1) * 3) ->* ...;
  //      -> "the repeated policy never passes through; repetitions after the first are unreachable"
#  endif // _CCCL_HAS_EXCEPTIONS()
};

UNITTEST("effect")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
#  if _CCCL_HAS_EXCEPTIONS()
  // nullary: runs, decides nothing; alone the expression takes its default
  {
    int hits    = 0;
    const int v = ::cuda::experimental::stf::sump::effect([&] {
                    ++hits;
                  })
                    ->*[]() -> int {
      throw ::std::runtime_error("boom");
    };
    EXPECT(v == 0);
    EXPECT(hits == 1);
  }
  // sees the exception; the right of & decides
  {
    ::std::string what;
    const int v =
      (::cuda::experimental::stf::sump::effect([&](const ::std::exception* e) {
         what = e ? e->what() : "?";
       })
       & ::cuda::experimental::stf::sump::subst(7))
        ->*[]() -> int {
      throw ::std::runtime_error("seen");
    };
    EXPECT(v == 7);
    EXPECT(what == "seen");
  }
  // the exception hook is noexcept exactly when the code-channel hook it forwards to is
  {
    const auto quiet = []() noexcept {};
    const auto loud  = [] {};
    using quiet_t    = decltype(::cuda::experimental::stf::sump::effect(quiet));
    using loud_t     = decltype(::cuda::experimental::stf::sump::effect(loud));
    static_assert(noexcept(::cuda::std::declval<quiet_t&>().on_thrown(
      ::cuda::std::declval<const ::std::exception*>(),
      ::cuda::std::declval<::cuda::std::source_location>(),
      ::cuda::std::declval<void (&)()>())));
    static_assert(!noexcept(::cuda::std::declval<loud_t&>().on_thrown(
      ::cuda::std::declval<const ::std::exception*>(),
      ::cuda::std::declval<::cuda::std::source_location>(),
      ::cuda::std::declval<void (&)()>())));
  }
#    ifdef _CUDAX_STF_CUDA_STATUS_TRAITS_AVAILABLE
  // on a status: sees the code; the status is left unchanged
  {
    cudaError_t seen = cudaSuccess;
    effect([&](cudaError_t s) {
      seen = s;
    }) << cudaErrorInvalidValue;
    EXPECT(seen == cudaErrorInvalidValue);
  }
  // on a status, a nullary f runs
  {
    int hits = 0;
    effect([&] {
      ++hits;
    }) << cudaErrorInvalidValue;
    EXPECT(hits == 1);
  }
#    endif
  // an effect may not stand after a value-chooser: subst(1) & effect is rejected (static); the
  // legal order runs the effect first
  {
    int hits = 0;
    const int v =
      (::cuda::experimental::stf::sump::effect([&] {
         ++hits;
       })
       & ::cuda::experimental::stf::sump::subst(3))
        ->*[]() -> int {
      throw ::std::runtime_error("x");
    };
    EXPECT(v == 3);
    EXPECT(hits == 1);
  }
#  endif
};

UNITTEST("store")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
#  if _CCCL_HAS_EXCEPTIONS()
  // store alone: Nothing as the whole sink keeps the failure and the operation goes on (the
  // yielding form yields T{}).
  {
    ::std::exception_ptr kept;
    const int v = ::cuda::experimental::stf::sump::store(&kept)->*[]() -> int {
      throw ::std::runtime_error("kept");
    };
    EXPECT(v == 0);
    EXPECT(!!kept);
    kept = nullptr;
    ::cuda::experimental::stf::sump::store(&kept) << [] {
      throw ::std::runtime_error("kept again");
    };
    EXPECT(!!kept);
  }
  // exception_ptr target: the deferred-rethrow pattern, full fidelity.
  {
    ::std::exception_ptr last;
    const int v =
      (::cuda::experimental::stf::sump::store(&last) & ::cuda::experimental::stf::sump::subst(-1))->*[]() -> int {
      throw ::std::runtime_error("boom");
    };
    EXPECT(v == -1);
    EXPECT(!!last);
    bool round = false;
    _CCCL_TRY
    {
      ::std::rethrow_exception(last);
    }
    _CCCL_CATCH (const ::std::runtime_error& e)
    {
      round = ::std::string_view{e.what()} == "boom"; // dynamic type survived: no slicing
    }
    _CCCL_CATCH_ALL
    {
      throw;
    }
    EXPECT(round);
  }
  // span target: allocation-free message transport, the C-boundary shape.
  {
    char msg[64] = {};
    const int v =
      (::cuda::experimental::stf::sump::store(::cuda::std::span<char>{msg}) & ::cuda::experimental::stf::sump::subst(0))
        ->*[]() -> int {
      throw ::std::runtime_error("registered twice");
    };
    EXPECT(v == 0);
    EXPECT(::std::string_view{msg} == "registered twice");
  }
  // string target, allocating; and the always spelling from the callback pattern.
  {
    ::std::string text;
    const int v = ::cuda::experimental::stf::sump::always(
                    ::cuda::experimental::stf::sump::subst(7), ::cuda::experimental::stf::sump::store(&text))
                    ->*[]() -> int {
      throw ::std::logic_error("mapper failed");
    };
    EXPECT(v == 7);
    EXPECT(text == "mapper failed");
  }
  // Typed target: exact dynamic type stores and continues...
  {
    ::std::runtime_error err{"unset"};
    const int v =
      (::cuda::experimental::stf::sump::store(&err) & ::cuda::experimental::stf::sump::subst(-2))->*[]() -> int {
      throw ::std::runtime_error("typed");
    };
    EXPECT(v == -2);
    EXPECT(::std::string_view{err.what()} == "typed");
  }
  // ...a DERIVATIVE declines (no slicing), and the eptr fallback of the ladder takes it.
  {
    ::std::runtime_error err{"unset"};
    ::std::exception_ptr last;
    const int v = (::cuda::experimental::stf::sump::store(&err) & ::cuda::experimental::stf::sump::subst(-2)
                   | ::cuda::experimental::stf::sump::store(&last) & ::cuda::experimental::stf::sump::subst(-3))
                    ->*[]() -> int {
      throw ::std::range_error("derived");
    };
    EXPECT(v == -3);
    EXPECT(::std::string_view{err.what()} == "unset");
    EXPECT(!!last);
  }
  // ...and a type with std::exception as a VIRTUAL base stores too (static_cast could not
  // downcast across a virtual base; the typed path uses dynamic_cast).
  {
    struct virt_error : virtual ::std::exception
    {
      _CCCL_HOST explicit virt_error(int c)
          : code(c)
      {}
      int code;
    };
    virt_error err{0};
    const int v =
      (::cuda::experimental::stf::sump::store(&err) & ::cuda::experimental::stf::sump::subst(-4))->*[]() -> int {
      throw virt_error{42};
    };
    EXPECT(v == -4);
    EXPECT(err.code == 42);
  }
  // shared_ptr form shares one target across policy copies.
  {
    const auto text = ::std::make_shared<::std::string>();
    static_cast<void>(
      ((::cuda::experimental::stf::sump::store(text) & retry) * 2 | ::cuda::experimental::stf::sump::subst(0))->*[]()
        -> int {
        throw ::std::runtime_error("each attempt");
      });
    EXPECT(*text == "each attempt");
  }
  // noexcept bookkeeping: untyped stores never decline, typed ones may.
  static_assert(!__store_may_decline<::std::exception_ptr*>);
  static_assert(!__store_may_decline<::std::string*>);
  static_assert(__store_may_decline<::std::runtime_error*>);

  // Negative-compile expectations (do not compile; kept as comments near the code they guard):
  //  - (store(&eptr_target) | subst(0)) ->* ...;
  //      -> "the left policy never passes through; alternatives after it are unreachable"
#  endif // _CCCL_HAS_EXCEPTIONS()
};

// Whether building a composite throws std::logic_error. A function template rather than a generic
// lambda inside the test body: EDG (nvcc) rejects a generic lambda instantiated at a lambda argument
// within the UNITTEST initializer ("a variable declared with an auto type specifier cannot appear in
// its own initializer").
template <class _Build>
_CCCL_HOST_API bool __erasure_rejects(_Build&& __build)
{
  // Set only in the catch clause, which the device pass discards.
  bool __thrown = false; // NOLINT(misc-const-correctness)
  _CCCL_TRY
  {
    __build();
  }
  _CCCL_CATCH ([[maybe_unused]] const ::std::logic_error& __e)
  {
    __thrown = true;
  }
  _CCCL_CATCH_FALLTHROUGH
  return __thrown;
}

UNITTEST("type erasure")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
#  if _CCCL_HAS_EXCEPTIONS()
  const auto __names_both = [](const ::std::logic_error& __err, ::std::string_view __a, ::std::string_view __b) {
    const ::std::string __msg{__err.what()};
    return __msg.find(::std::string{__a}) != ::std::string::npos
        && __msg.find(::std::string{__b}) != ::std::string::npos;
  };

  // Universality: retry * 3 erased generically -- internal loop, state,
  // and rethrow-on-exhaustion preserved. Retry-through is fwd/unchecked.
  {
    int calls   = 0;
    const int x = dynamic(retry * 3)->*[&]() -> int {
      if (++calls < 3)
      {
        throw ::std::runtime_error("flaky");
      }
      return 42;
    };
    EXPECT(x == 42);
    EXPECT(calls == 3);
  }
  // Exhaustion rethrows into the next arm; the callable owns the result type.
  {
    int calls   = 0;
    const int x = (dynamic(retry * 3) | ::cuda::experimental::stf::sump::subst(-7))->*[&]() -> int {
      ++calls;
      throw ::std::runtime_error("always");
    };
    EXPECT(x == -7);
    EXPECT(calls == 4); // one initial attempt + three retries
  }
  // One sink object serves callables of different result types (fwd).
  {
    const dynamic r = dynamic(retry * 2);
    {
      int calls   = 0;
      const int x = r->*[&]() -> int {
        if (++calls < 2)
        {
          throw ::std::runtime_error("flaky");
        }
        return 5;
      };
      EXPECT(x == 5);
    }
    {
      int calls             = 0;
      const ::std::string x = r->*[&]() -> ::std::string {
        if (++calls < 2)
        {
          throw ::std::runtime_error("flaky");
        }
        return "ok";
      };
      EXPECT(x == "ok");
    }
  }
  // int stored under long body: the body's range contains the answer.
  {
    const long x = dynamic(::cuda::experimental::stf::sump::subst(9))->*[]() -> long {
      throw ::std::runtime_error("x");
    };
    EXPECT(x == 9L);
  }
  // long long stored under int body: fail eagerly (portable stand-in for a strictly wider integral).
  {
    bool failed = false;
    try
    {
      dynamic(::cuda::experimental::stf::sump::subst(9LL))->*[]() -> int {
        throw ::std::runtime_error("x");
      };
    }
    catch (const ::std::logic_error& __err)
    {
      failed = __names_both(__err, type_name<long long>, type_name<int>);
    }
    EXPECT(failed);
  }
  // int under double: integral answers pass under a floating body.
  {
    const double x = dynamic(::cuda::experimental::stf::sump::subst(9))->*[]() -> double {
      throw ::std::runtime_error("x");
    };
    EXPECT(x == 9.0);
  }
  // double under float: precision loss is tolerated.
  {
    const float x = dynamic(::cuda::experimental::stf::sump::subst(1.5))->*[]() -> float {
      throw ::std::runtime_error("x");
    };
    EXPECT(x == static_cast<float>(1.5));
  }
  // double under int: floating never converts to integral; fail eagerly.
  {
    bool failed = false;
    try
    {
      dynamic(::cuda::experimental::stf::sump::subst(1.5))->*[]() -> int {
        throw ::std::runtime_error("x");
      };
    }
    catch (const ::std::logic_error& __err)
    {
      failed = __names_both(__err, type_name<double>, type_name<int>);
    }
    EXPECT(failed);
  }
  // defer under int: fail on first use, naming both types.
  {
    bool failed = false;
    try
    {
      dynamic(defer)->*[]() -> int {
        return 1;
      };
    }
    catch (const ::std::logic_error& __err)
    {
      failed = __names_both(__err, type_name<::std::exception_ptr>, type_name<int>);
    }
    EXPECT(failed);
  }
  // Resume / effects: exempt from the type check. Resume over void is legal.
  {
    int hits = 0;
    dynamic(noop)->*[&]() -> void {
      ++hits;
      throw ::std::runtime_error("x");
    };
    EXPECT(hits == 1);
  }
  {
    const int x = dynamic(noop)->*[]() -> int {
      throw ::std::runtime_error("x");
    };
    EXPECT(x == 0);
  }
  // Metadata: const fields, derived at erasure time.
  EXPECT(dynamic(retry * 3).kind() == dynamic::answer_kind::own_result);
  EXPECT(dynamic(::cuda::experimental::stf::sump::subst(9)).kind() == dynamic::answer_kind::integral);
  EXPECT(dynamic(::cuda::experimental::stf::sump::subst(1.5)).kind() == dynamic::answer_kind::floating);
  EXPECT(dynamic(noop).kind() == dynamic::answer_kind::effects);
  EXPECT((dynamic(translate<::std::runtime_error, ::std::logic_error>).kind() == dynamic::answer_kind::dies));
  EXPECT(dynamic(retry * 3).may_passthrough());
  EXPECT(!dynamic(noop).may_passthrough());
  EXPECT(dynamic(unwind).diverges());
  EXPECT(!dynamic(retry * 3).diverges());
  EXPECT(dynamic(retry * 3).produces_value());
  EXPECT(dynamic(retry * 3).needs_future());
  EXPECT(dynamic(::cuda::experimental::stf::sump::if_isa<::std::logic_error>(notify) | notify).selects_thrown());
  EXPECT(!dynamic(::cuda::experimental::stf::sump::if_isa<::std::logic_error>(notify) | notify).selects_returned());
  EXPECT(dynamic(::cuda::experimental::stf::sump::returned(notify)).selects_returned());
  // The checks `|`, `&`, and `*` perform statically run against this metadata when an operand
  // is erased, and reject a dead arm with std::logic_error when the composite is built.
  {
    const bool __r1 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(
        dynamic(::cuda::experimental::stf::sump::subst(1)) | ::cuda::experimental::stf::sump::subst(2)); // never passes
                                                                                                         // through
    });
    EXPECT(__r1);
    const bool __r2 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(dynamic(::cuda::experimental::stf::sump::subst(1)) | fwd);
    });
    EXPECT(__r2);
    const bool __r3 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(dynamic(unwind) | ::cuda::experimental::stf::sump::subst(2)); // always diverges
    });
    EXPECT(__r3);
    const bool __r4 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(dynamic(::cuda::experimental::stf::sump::subst(1)) & noop); // chooses a value
    });
    EXPECT(__r4);
    const bool __r5 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(dynamic(retry) & ::cuda::experimental::stf::sump::subst(2));
    });
    EXPECT(__r5);
    const bool __r6 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(dynamic(unwind) & ::cuda::experimental::stf::sump::subst(2)); // never returns
    });
    EXPECT(__r6);
    const bool __r7 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(dynamic(::cuda::experimental::stf::sump::subst(1)) * 2);
    });
    EXPECT(__r7);
    const bool __r8 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(
        dynamic(::cuda::experimental::stf::sump::if_isa<::std::logic_error>(::cuda::experimental::stf::sump::subst(1)))
        | ::cuda::experimental::stf::sump::subst(2)); // may decline
    });
    EXPECT(!__r8);
    const bool __r9 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(dynamic(noop) & ::cuda::experimental::stf::sump::subst(2)); // effect only
    });
    EXPECT(!__r9);
    const bool __r10 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(dynamic(retry) * 2);
    });
    EXPECT(!__r10);
    // An erased `|` of effects answers `std::any` yet chooses no value, and a code-channel
    // selector reaches the right of `&` on the code channel: both pass, as statically.
    const bool __r11 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(dynamic(::cuda::experimental::stf::sump::if_isa<::std::logic_error>(notify) | notify)
                        & ::cuda::experimental::stf::sump::subst(2));
    });
    EXPECT(!__r11);
    const bool __r12 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(
        dynamic(::cuda::experimental::stf::sump::returned(notify)) & ::cuda::experimental::stf::sump::subst(2));
    });
    EXPECT(!__r12);
    const bool __r13 = ::cuda::experimental::stf::__erasure_rejects([] {
      static_cast<void>(dynamic(retry * 3 | ::cuda::experimental::stf::sump::subst(1)) & noop); // an erased | that
                                                                                                // chooses a value
    });
    EXPECT(__r13);
  }
  {
    ::std::ostringstream log;
    const int x = (dynamic(::cuda::experimental::stf::sump::if_isa<::std::logic_error>(notify(log)) | notify(log))
                   & ::cuda::experimental::stf::sump::subst(1))
                    ->*[]() -> int {
      throw ::std::logic_error("x");
    };
    EXPECT(x == 1);
  }
  {
    const int x = (dynamic(noop) & ::cuda::experimental::stf::sump::subst(2))->*[]() -> int {
      throw ::std::runtime_error("x");
    };
    EXPECT(x == 2);
  }
  // Re-erasure: fwd composite; first-throw unbox is the backstop.
  {
    const int x = dynamic(dynamic(::cuda::experimental::stf::sump::subst(5)))->*[]() -> int {
      throw ::std::runtime_error("x");
    };
    EXPECT(x == 5);
  }
  // Dynamic and static policies side by side in one expression.
  {
    const int x = when([] {
                    return true;
                  })(dynamic(::cuda::experimental::stf::sump::subst(11)))
                    ->*[]() -> int {
      throw ::std::runtime_error("x");
    };
    EXPECT(x == 11);
  }
  // The success path delivers the callable's result, unboxed to the same type.
  {
    const int x = dynamic(::cuda::experimental::stf::sump::subst(1))->*[]() -> int {
      return 30; // no throw
    };
    EXPECT(x == 30);
  }
  // A custom model derived from the public sink_base defaults to fwd/unchecked.
  {
    struct halving_sink final : dynamic::sink_base
    {
      _CCCL_HOST halving_sink()
          : sink_base(dynamic::answer_kind::own_result, false)
      {}
      _CCCL_HOST ::std::any
      hook(const ::std::exception*, ::cuda::std::source_location, ::std::function<::std::any()>&) override
      {
        return ::std::any(21);
      }
    };
    const dynamic custom{::std::unique_ptr<dynamic::sink_base>(new halving_sink())};
    const int x = custom->*[]() -> int {
      throw ::std::runtime_error("x");
    };
    EXPECT(x == 21);
    EXPECT(!custom.may_passthrough());
    EXPECT(custom.kind() == dynamic::answer_kind::own_result);
    EXPECT(!custom.produces_value()); // permissive: unchecked on the left of &
    const bool __custom_rejected = ::cuda::experimental::stf::__erasure_rejects([&] {
      static_cast<void>(custom & noop);
    });
    EXPECT(!__custom_rejected);
  }

  // The fwd backstop applies the conversion law per VALUE at first throw. Only
  // |-composites erase as fwd (they interpret internally at std::any); a pure-&
  // composite keeps its final policy's precise kind and is checked at first use instead.
  {
    // A stored int that FITS the unsigned body converts.
    const unsigned x =
      dynamic(when([] {
                return true;
              })(::cuda::experimental::stf::sump::subst(7))
              | ::cuda::experimental::stf::sump::subst(0u))
        ->*[]() -> unsigned {
      throw ::std::runtime_error("x");
    };
    EXPECT(x == 7u);
  }
  {
    // A stored -1 under an unsigned body is rejected loudly, not wrapped.
    bool failed = false;
    try
    {
      dynamic(when([] {
                return true;
              })(::cuda::experimental::stf::sump::subst(-1))
              | ::cuda::experimental::stf::sump::subst(0))
          ->*[]() -> unsigned {
        throw ::std::runtime_error("x");
      };
    }
    catch (const ::std::logic_error& __err)
    {
      failed = ::std::string_view{__err.what()}.find(type_name<unsigned>) != ::std::string_view::npos;
    }
    EXPECT(failed);
  }
  {
    // A stored floating value never lands in an integral body, even through the backstop.
    bool failed = false;
    try
    {
      dynamic(when([] {
                return true;
              })(::cuda::experimental::stf::sump::subst(1.5))
              | ::cuda::experimental::stf::sump::subst(0))
          ->*[]() -> int {
        throw ::std::runtime_error("x");
      };
    }
    catch (const ::std::logic_error& __err)
    {
      failed = ::std::string_view{__err.what()}.find(type_name<int>) != ::std::string_view::npos;
    }
    EXPECT(failed);
  }

  // Negative-compile expectations (do not compile; kept as comments near the code they guard):
  //  1. as_expected ->* []() -> int { return 1; };
  //       -> "as_expected requires the callable to return a cuda::std::expected instantiation"
  //  2. a policy whose on_success returns a different type than decltype(fn());
  //       -> "a policy's on_success must preserve the expression type; policies no longer own it (SPEC-ADDENDUM-7)"
  //  3. dynamic(subst(1)) ->* []() -> int& { static int x = 0; return x; };
  //       -> "dynamic cannot serve a reference-returning callable: std::any cannot carry references; use a
  //       concrete policy, or return a pointer"
  //  4. subst(-1) ->* []() -> unsigned { throw 0; };
  //       -> "the policy's answer does not preserve the callable's value range ...; write the conversion in the
  //       policy -- subst(0xffffffffu), not subst(-1) -- if the narrowing is intended"
#  endif // _CCCL_HAS_EXCEPTIONS()
};

UNITTEST("copies of a dynamic share one model")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
#  if _CCCL_HAS_EXCEPTIONS()
  static int models = 0;
  struct counting_sink final : dynamic::sink_base
  {
    int calls = 0;
    _CCCL_HOST counting_sink()
        : sink_base(dynamic::answer_kind::own_result, false)
    {
      ++models;
    }
    _CCCL_HOST ::std::any
    hook(const ::std::exception*, ::cuda::std::source_location, ::std::function<::std::any()>&) override
    {
      return ::std::any(++calls);
    }
  };
  const auto boom = []() -> int {
    throw ::std::runtime_error("x");
  };

  // Every expression that names the sink reaches the same model, whose state carries over.
  models = 0;
  const dynamic d{::std::unique_ptr<dynamic::sink_base>(new counting_sink())};
  EXPECT((d->*boom) == 1);
  EXPECT((d->*boom) == 2);
  d << [] {};
  const dynamic& cd = d;
  EXPECT((cd->*boom) == 3);
  // A copy shares the model rather than building another.
  const dynamic copy = d; // NOLINT(performance-unnecessary-copy-initialization): the copy is under test
  EXPECT((copy->*boom) == 4);
  EXPECT((d->*boom) == 5);
  EXPECT(models == 1);
  // A temporary has its own model.
  EXPECT((dynamic{::std::unique_ptr<dynamic::sink_base>(new counting_sink())}->*boom) == 1);
  EXPECT(models == 2);
#  endif
};

// A policy with a boxed success hook for the test below; at namespace scope because a local
// class cannot declare the templated exception hook.
struct __ut_counting_success
{
  static inline int seen = 0;
  template <class _Fn>
  _CCCL_HOST_API ::std::any on_thrown(const ::std::exception*, ::cuda::std::source_location, _Fn&)
  {
    return {};
  }
  _CCCL_HOST_API ::std::any on_success(::std::any __r)
  {
    ++seen;
    return __r;
  }
};

UNITTEST("a dynamic over a policy without a success hook passes the value unboxed")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
#  if _CCCL_HAS_EXCEPTIONS()
  static int copies = 0;
  struct tracked
  {
    int v;
    _CCCL_HOST tracked(int __v) noexcept
        : v(__v)
    {}
    _CCCL_HOST tracked(const tracked& __o) noexcept
        : v(__o.v)
    {
      ++copies;
    }
    _CCCL_HOST tracked(tracked&& __o) noexcept
        : v(__o.v)
    {}
  };
  const auto make = [] {
    return tracked{3};
  };

  // No success hook (noop, notify, subst, ...): the value is not boxed, so it is not copied.
  const dynamic unhooked = noop;
  copies                 = 0;
  EXPECT((unhooked->*make).v == 3);
  EXPECT(copies == 0);

  // A policy with a success hook still sees the value, through the box.
  static_assert(__has_on_success_with<__ut_counting_success, ::std::any>);
  const dynamic hooked        = __ut_counting_success{};
  __ut_counting_success::seen = 0;
  EXPECT((hooked->*make).v == 3);
  EXPECT(__ut_counting_success::seen == 1);
#  endif
};
#endif // UNITTESTED_FILE

/**
 * @brief Automatically runs code when a scope is exited (`SCOPE(exit)`), exited by means of an exception
 * (`SCOPE(fail)`), or exited normally (`SCOPE(success)`).
 *
 * A guard body that throws is treated the way the language treats exceptions: one at a time is
 * an error to report, two at once is fatal. `SCOPE(exit)` propagates a failure raised while the
 * scope is being left NORMALLY, so a cleanup that fails on the happy path reaches the caller as
 * an ordinary exception; a failure raised while the scope is ALREADY unwinding is reported
 * (message and location) and aborts, since letting it escape would give `std::terminate` with no
 * diagnostic. `SCOPE(fail)` runs only while unwinding and therefore always reports and aborts;
 * `SCOPE(success)` runs only on the normal path and may throw. In all cases the controlled code
 * must return `void` (enforced at compile time).
 *
 * One consequence worth knowing: inside a `noexcept` function, a `SCOPE(exit)` body that throws
 * on the normal path ends the program through `std::terminate` without STF's report. Use
 * `SCOPE(fail)` plus `SCOPE(success)` there if the distinction matters.
 *
 * `SCOPE(exit)` runs its code at the natural termination of the current scope. Example: @snippet this SCOPE(exit)
 *
 * `SCOPE(exit, name)` additionally names a `bool` parameter that is `true` when the scope is
 * being left by an exception thrown within it, letting one guard serve both outcomes:
 * @code
 * SCOPE(exit, failing)
 * {
 *   failing ? discard(handle) : commit(handle);
 * };
 * @endcode
 * The flag compares `std::uncaught_exceptions()` against its value at construction, so a guard
 * declared inside somebody else's handler correctly reports `false`. `SCOPE(fail)` and
 * `SCOPE(success)` reject the parameter: their outcome is already known by construction. The
 * exception itself is not available to a guard (a destructor is not a handler, and
 * `std::current_exception()` is null during unwinding); to react to the exception, wrap the
 * region in a sink: `policy ->* [&] { ... };`.
 *
 * `SCOPE(fail)` runs its code if and only if the current scope is left by means of throwing an exception. Example:
 * @snippet this SCOPE(fail)
 *
 * Finally, `SCOPE(success)` runs its code if and only if the current scope is left by normal flow (as opposed to by an
 * exception). Example: @snippet this SCOPE(success)
 *
 * If two or more `SCOPE` declarations are present in the same scope, they will take effect in the reverse order of
 * their lexical order. Example: @snippet this SCOPE combinations
 *
 *  See Also: https://en.cppreference.com/w/cpp/experimental/scope_exit,
 * https://en.cppreference.com/w/cpp/experimental/scope_fail,
 * https://en.cppreference.com/w/cpp/experimental/scope_success
 */
///@{
// Emulates `__VA_OPT__(bool)`, which would otherwise confine the outcome form to C++20:
// __VA_OPT__ is rejected in C++17 under -pedantic-errors. `_CCCL_PP_THIRD` yields `bool` only
// when the caller supplied a name (pushing `bool` into the third slot) and nothing otherwise, so
// `SCOPE(exit)` gets a genuinely empty parameter list -- which is what lets `SCOPE(fail)` and
// `SCOPE(success)` keep rejecting a parameter. `_CCCL_PP_SECOND` then supplies the name itself,
// or nothing. The trailing `~` and the padding commas feed the ellipses, which may not go empty
// in C++17.
#define SCOPE(...)                                                                             \
  const auto CUDASTF_UNIQUE_NAME(scope_guard) =                                                \
    (::cuda::experimental::stf::detail::scope_guard_handler::_CCCL_PP_FIRST(__VA_ARGS__, )) {} \
      ->*[&](_CCCL_PP_THIRD(__VA_ARGS__, bool, , ~) _CCCL_PP_SECOND(__VA_ARGS__, , ))
///@}

#ifndef _CCCL_DOXYGEN_INVOKED // Do not document
namespace detail::scope_guard_handler
{
enum class exit
{
};
enum class fail
{
};
enum class success
{
};

// Calls the guard body, passing the outcome when `SCOPE(exit, name)` asked for it and nothing
// when it did not. Whether a throw from here escapes is the caller's decision, not this one's.
template <class F>
_CCCL_HOST_API void invoke_body(F& f, bool failing)
{
  if constexpr (::cuda::std::is_invocable_v<F&, bool>)
  {
    static_assert(::cuda::std::is_void_v<decltype(f(failing))>, "SCOPE requires a void-returning callable");
    f(failing);
  }
  else
  {
    (void) failing;
    static_assert(::cuda::std::is_void_v<decltype(f())>, "SCOPE requires a void-returning callable");
    f();
  }
}

// Runs the body under `abort`: a throw is reported (message and location) and the
// program aborts, rather than escaping a noexcept destructor as a bare std::terminate.
template <class F>
_CCCL_HOST_API void invoke_nothrow(F& f, ::cuda::std::source_location loc, bool failing = false) noexcept
{
  // The body may throw; that is what the abort policy is for. In clang-tidy's device pass the policy's
  // catch is erased, so the check sees the throw escape this noexcept function.
  // NOLINTNEXTLINE(bugprone-exception-escape)
  sump::abort.at(loc)->*[&] {
    ::cuda::experimental::stf::detail::scope_guard_handler::invoke_body(f, failing);
  };
}

template <typename F>
_CCCL_HOST_API auto operator->*(with_location<exit> where, F&& f)
{
  // Local class members have no linkage, so visibility attributes do not apply.
  struct result
  {
    F f;
    const ::cuda::std::source_location loc;
    // Uncaught-exception count at construction; move sets -1 to disarm. The count is what
    // lets `SCOPE(exit, name)` tell the body whether the scope is being left by an exception.
    int exceptions = ::std::uncaught_exceptions();

    // F can be a reference, so preserve its value category.
    _CCCL_HOST result(F&& f, // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
                      ::cuda::std::source_location loc)
        : f(::cuda::std::forward<F>(f))
        , loc(loc)
    {}
    result(result&) = delete;
    _CCCL_HOST result(result&& rhs) noexcept(::cuda::std::is_nothrow_move_constructible_v<F>)
        : f(::cuda::experimental::stf::mv(rhs.f))
        , loc(rhs.loc)
        , exceptions(::cuda::std::exchange(rhs.exceptions, -1))
    {}

    // May throw: see below. Not `noexcept`, so a body that fails on the normal path reports
    // the failure to the caller instead of ending the program.
    _CCCL_HOST ~result() noexcept(false)
    {
      if (exceptions == -1)
      {
        return;
      }
      // Relative comparison: an exception thrown BY THIS SCOPE, not one this scope was
      // merely created during (a guard declared inside someone else's catch block, say).
      if (::std::uncaught_exceptions() > exceptions)
      {
        // Already unwinding. A second exception here is the case the language itself gives
        // up on, so report and abort rather than let it escape.
        ::cuda::experimental::stf::detail::scope_guard_handler::invoke_nothrow(f, loc, true);
      }
      else
      {
        // Leaving normally: a failed cleanup is an ordinary error, and the caller is in a
        // position to handle it. Let it propagate.
        ::cuda::experimental::stf::detail::scope_guard_handler::invoke_body(f, false);
      }
    }
  };

  return result{::cuda::std::forward<F>(f), where.loc};
}

template <typename F>
_CCCL_HOST_API auto operator->*(with_location<fail> where, F&& f)
{
  static_assert(::cuda::std::is_invocable_v<F&>,
                "SCOPE(fail) runs only when the scope is left by an exception, so its outcome is "
                "already known and it takes no parameter. Write SCOPE(fail) { ... }, or use "
                "SCOPE(exit, name) to branch on the outcome.");
  // Local class members have no linkage, so visibility attributes do not apply.
  struct result
  {
    F f;
    const ::cuda::std::source_location loc;
    // Expected uncaught count, or -1 when disarmed by move.
    int exceptions;

    // F can be a reference, so preserve its value category.
    _CCCL_HOST result(F&& f, // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
                      ::cuda::std::source_location loc,
                      int exceptions)
        : f(::cuda::std::forward<F>(f))
        , loc(loc)
        , exceptions(exceptions)
    {}
    result(result&) = delete;
    _CCCL_HOST result(result&& rhs) noexcept(::cuda::std::is_nothrow_move_constructible_v<F>)
        : f(::cuda::experimental::stf::mv(rhs.f))
        , loc(rhs.loc)
        , exceptions(::cuda::std::exchange(rhs.exceptions, -1))
    {}

    _CCCL_HOST ~result() noexcept
    {
      if (::std::uncaught_exceptions() == exceptions)
      {
        ::cuda::experimental::stf::detail::scope_guard_handler::invoke_nothrow(f, loc);
      }
    }
  };

  // Run only if an exception is in flight: uncaught count is one above creation-time count.
  return result{::cuda::std::forward<F>(f), where.loc, ::std::uncaught_exceptions() + 1};
}

template <typename F>
_CCCL_HOST_API auto operator->*(success, F&& f)
{
  static_assert(::cuda::std::is_invocable_v<F&>,
                "SCOPE(success) runs only when the scope is left normally, so its outcome is "
                "already known and it takes no parameter. Write SCOPE(success) { ... }, or use "
                "SCOPE(exit, name) to branch on the outcome.");
  // success may throw, so it does not go through invoke_nothrow; keep the same void check.
  static_assert(::cuda::std::is_void_v<decltype(::cuda::std::forward<F>(f)())>,
                "SCOPE requires a void-returning callable");

  // Local class members have no linkage, so visibility attributes do not apply.
  struct result
  {
    F f;
    // Expected uncaught count, or -1 when disarmed by move.
    int exceptions;

    // F can be a reference, so preserve its value category.
    _CCCL_HOST result(F&& f, int exceptions) // NOLINT(cppcoreguidelines-rvalue-reference-param-not-moved)
        : f(::cuda::std::forward<F>(f))
        , exceptions(exceptions)
    {}
    result(result&) = delete;
    _CCCL_HOST result(result&& rhs) noexcept(::cuda::std::is_nothrow_move_constructible_v<F>)
        : f(::cuda::experimental::stf::mv(rhs.f))
        , exceptions(::cuda::std::exchange(rhs.exceptions, -1))
    {}

    // May throw — unlike exit/fail.
    _CCCL_HOST ~result() noexcept(false)
    {
      if (::std::uncaught_exceptions() == exceptions)
      {
        f();
      }
    }
  };

  return result{::cuda::std::forward<F>(f), ::std::uncaught_exceptions()};
}
} // namespace detail::scope_guard_handler
#endif // !_CCCL_DOXYGEN_INVOKED
} // namespace cuda::experimental::stf

#ifdef UNITTESTED_FILE
#  include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>

#  include <iostream>
#endif // UNITTESTED_FILE

// Skipped when this header is reached from cuda_safe_call.cuh, before its status traits exist.
#ifdef _CUDAX_STF_CUDA_STATUS_TRAITS_AVAILABLE
// Test leaves live at namespace scope: UNITTEST bodies are lambdas, and a local class may not have
// member templates ([temp.mem]/2).
namespace error_sinks_test
{
struct spy : ::cuda::experimental::stf::sump::basic_sink<spy>
{
  int& hits;
  template <class Fn>
  _CCCL_HOST_API void on_thrown(const ::std::exception*, ::cuda::std::source_location, Fn&) noexcept
  {
    ++hits;
  }
};
} // namespace error_sinks_test

UNITTEST("error sinks: success costs nothing")
{
  using namespace cuda::experimental::stf;
  using error_sinks_test::spy;
  int hits = 0;
  spy{{}, hits} << cudaSuccess;
  EXPECT(hits == 0);
  spy{{}, hits} << CUDA_SUCCESS;
  EXPECT(hits == 0);
};

UNITTEST("error sinks: notify on a code handles it without throwing")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  ::std::ostringstream log;
  notify(log) << cudaErrorInvalidValue;
  EXPECT(log.str().find("cudaErrorInvalidValue") != ::std::string::npos);
  notify(log) << CUDA_ERROR_INVALID_VALUE;
};

UNITTEST("error sinks: fwd yields the code")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  fwd << cudaErrorInvalidValue;
  fwd << cudaSuccess;
  fwd << CUDA_ERROR_NOT_READY;
};

UNITTEST("error sinks: unwind throws the trait's exception")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  bool caught = false;
  try
  {
    unwind << cudaErrorInvalidValue;
  }
  catch (const cuda_exception& e)
  {
    caught = ::std::string(e.what()).find("cudaErrorInvalidValue") != ::std::string::npos;
  }
  EXPECT(caught);
};

UNITTEST("error sinks: polling idiom")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  // A matched selector that passes through hands the status to the next arm (same as
  // if_isa<E>(fwd) | p on the exception channel), so "stop here and yield this code" is a
  // substitution of the code by itself.
  const auto pol = if_equal(cudaErrorNotReady)(noop) | unwind; // noop on a code: handled, status unchanged
  pol << cudaErrorNotReady;
  pol << cudaSuccess;
  (if_equal(cudaErrorNotReady)(noop) | unwind) << cudaErrorNotReady;
  bool threw = false;
  try
  {
    pol << cudaErrorInvalidValue;
  }
  catch (const cuda_exception&)
  {
    threw = true;
  }
  EXPECT(threw);
};

UNITTEST("error sinks: subst remaps a code")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  const auto pol = if_equal(cudaErrorCudartUnloading)(subst(cudaSuccess)) | fwd;
  pol << cudaErrorCudartUnloading;
  pol << cudaErrorInvalidValue;
};

UNITTEST("error sinks: notify & fwd logs and yields")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  ::std::ostringstream log;
  (notify(log) & fwd) << cudaErrorInvalidValue;
  EXPECT(log.str().find("cudaErrorInvalidValue") != ::std::string::npos);
};

UNITTEST("error sinks: store on a code stores the trait's exception")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  ::std::exception_ptr err;
  store(&err) << cudaErrorInvalidValue;
  EXPECT(static_cast<bool>(err));
  bool typed = false;
  try
  {
    ::std::rethrow_exception(err);
  }
  catch (const cuda_exception&)
  {
    typed = true;
  }
  EXPECT(typed);
};

namespace error_sinks_test
{
// Declines by rethrow: on the code channel this must become fwd, never std::terminate.
struct picky : ::cuda::experimental::stf::sump::basic_sink<picky>
{
  template <class Fn>
  [[noreturn]] _CCCL_HOST_API cuda::experimental::stf::nullval
  on_thrown(const ::std::exception*, ::cuda::std::source_location, Fn&) const
  {
    _CCCL_RETHROW;
  }
};
struct my_error : ::std::runtime_error
{
  using runtime_error::runtime_error;
};
// Answers success for an exception of dynamic type E or derived, and passes anything else
// through; on the code channel it is reached through the bridge.
template <class E>
struct succeed_on : ::cuda::experimental::stf::sump::basic_sink<succeed_on<E>>
{
  template <class Fn>
  _CCCL_HOST_API cudaError_t on_thrown(const ::std::exception* e, ::cuda::std::source_location, Fn&) const
  {
    if (dynamic_cast<const E*>(e) != nullptr)
    {
      return cudaSuccess;
    }
    _CCCL_RETHROW;
  }
};
// Throws a new exception: it must escape the runner as that type.
struct converter : ::cuda::experimental::stf::sump::basic_sink<converter>
{
  template <class Fn>
  [[noreturn]] _CCCL_HOST_API cuda::experimental::stf::nullval
  on_thrown(const ::std::exception* e, ::cuda::std::source_location, Fn&) const
  {
    throw my_error(e ? e->what() : "?");
  }
};
} // namespace error_sinks_test

UNITTEST("error sinks: a hook-only user leaf works on the code channel")
{
  using namespace cuda::experimental::stf;
  using namespace error_sinks_test;
  picky{} << cudaErrorInvalidValue;
  bool caught = false;
  try
  {
    converter{} << cudaErrorInvalidValue;
  }
  catch (const my_error& e)
  {
    caught = ::std::string(e.what()).find("cudaErrorInvalidValue") != ::std::string::npos;
  }
  EXPECT(caught);
};

UNITTEST("error sinks: & stops at the first fwd on both channels")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  ::std::ostringstream log;
  bool gate = false;
  EXPECT(((when([&] {
             return gate;
           })(notify(log))
           | fwd)
          << cudaErrorInvalidValue)
           .status<cudaError_t>()
         == cudaErrorInvalidValue);
  EXPECT(log.str().empty());
  // fwd & notify(log) does not compile: notify could run on neither channel
  // ("policies after a never-returning policy are unreachable").
  (notify(log) & fwd) << cudaErrorInvalidValue;
  EXPECT(log.str().find("cudaErrorInvalidValue") != ::std::string::npos);
};

UNITTEST("error sinks: status traits")
{
  using namespace cuda::experimental::stf;
  namespace pd = cuda::experimental::stf::sump;
  static_assert(pd::__is_status_v<cudaError_t>);
  static_assert(pd::__is_status_v<CUresult>);
  static_assert(!pd::__is_status_v<int>, "a raw integer is never a status");
  EXPECT(status_traits<cudaError_t>::name(cudaErrorInvalidValue).find("cudaErrorInvalidValue") != ::std::string::npos);
  EXPECT(status_traits<cudaError_t>::success() == cudaSuccess);
  EXPECT(status_traits<CUresult>::success() == CUDA_SUCCESS);
  static_assert(status_traits<cudaOccError>::success() == CUDA_OCC_SUCCESS, "success is constexpr");
  EXPECT(status_traits<cudaOccError>::name(CUDA_OCC_ERROR_INVALID_INPUT) == "CUDA_OCC_ERROR_INVALID_INPUT");
  EXPECT(::std::string(cuda_exception(cudaErrorInvalidValue).what()).find("cudaErrorInvalidValue: ")
         != ::std::string::npos);
  EXPECT(cuda_exception(cudaErrorInvalidValue).status<cudaError_t>() == cudaErrorInvalidValue);
  EXPECT(cuda_exception(CUDA_ERROR_NOT_READY).status<CUresult>() == CUDA_ERROR_NOT_READY);
};

UNITTEST("error sinks: << chains, each operand after the previous was handled")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  ::std::ostringstream log;
  ::std::string trace;
  const auto step = [&](const char* name, cudaError_t r) {
    trace += name;
    return r;
  };
  const auto chain = (notify(log) & fwd)
                  << step("a", cudaErrorInvalidValue) << step("b", cudaSuccess) << step("c", cudaErrorNotReady);
  EXPECT(trace == "abc");
  EXPECT(chain.status<cudaError_t>() == cudaErrorInvalidValue); // the first passed-through status
  // the first failure was logged before the second operand ran: the log has "InvalidValue" before "NotReady"
  const auto text = log.str();
  EXPECT(text.find("cudaErrorInvalidValue") < text.find("cudaErrorNotReady"));
  // an effect-only sink answers Nothing, so the chain yields the status it left unchanged
  EXPECT((notify(log) << cudaErrorInvalidValue << cudaErrorNotReady).status<cudaError_t>() == cudaErrorInvalidValue);
  // the paper's polling idiom: not-ready is the answer, and it can be read back
  EXPECT(((if_equal(cudaErrorNotReady)(noop) | unwind) << cudaErrorNotReady).status<cudaError_t>()
         == cudaErrorNotReady);
  EXPECT(!((if_equal(cudaErrorNotReady)(noop) | unwind) << cudaErrorNotReady).forwarded());
  // a named carrier works across statements
  auto cleanup = fwd << cudaSuccess;
  cleanup << cudaErrorNotReady;
  cleanup << cudaErrorInvalidValue;
  EXPECT(cleanup.status<cudaError_t>() == cudaErrorNotReady);
  EXPECT(cleanup.forwarded());
  // a temporary carrier comes back by value, so binding it does not dangle
  auto&& c = fwd << cudaErrorNotReady;
  EXPECT(c.status<cudaError_t>() == cudaErrorNotReady);
  // a status the policy handles is not recorded, even when its substitute is a failing code
  {
    const auto handled = (if_equal(cudaErrorNotReady)(subst(cudaErrorInvalidValue)) | fwd) << cudaErrorNotReady;
    EXPECT(!handled.forwarded());
  }
};

UNITTEST("error sinks: ->* yields, << does not convert")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  const auto c = fwd << cudaErrorNotReady;
  EXPECT(c.forwarded());
  EXPECT(c.status<cudaError_t>() == cudaErrorNotReady);
  int n       = 0;
  const int v = notify(::std::cerr)->*[&] {
    ++n;
    return 7;
  };
  EXPECT((v == 7 && n == 1));
  static_assert(!::cuda::std::is_convertible_v<decltype(fwd << cudaSuccess), cudaError_t>,
                "a chain carrier never converts implicitly; read .status()");
};

UNITTEST("error sinks: unwind inside a chain stops it")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  int a      = 0;
  int b      = 0;
  bool threw = false;
  try
  {
    unwind <<
      [&] {
        ++a;
        return cudaErrorInvalidValue;
      } <<
      [&] {
        ++b;
        return cudaSuccess;
      };
  }
  catch (const cuda_exception&)
  {
    threw = true;
  }
  EXPECT(threw);
  EXPECT((a == 1 && b == 0));
};

UNITTEST("error sinks: ->* yields an action's return verbatim")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  ::std::ostringstream log;
  // a status is returned as data: nothing is logged, the raw status comes back
  const auto st = notify(log)->*[&] {
    return cudaErrorNotReady;
  };
  EXPECT(st == cudaErrorNotReady);
  EXPECT(log.str().empty());
  // an arbitrary type comes back as is, trait or no trait
  struct payload
  {
    int v;
  };
  const auto p = notify(log)->*[&] {
    return payload{7};
  };
  EXPECT(p.v == 7);
  // a throw is still handled
  int n       = 0;
  const int r = subst(-1)->*[&]() -> int {
    if (++n)
    {
      throw ::std::runtime_error("x");
    }
    return 0;
  };
  EXPECT(r == -1);
};

UNITTEST("error sinks: << treats an action's return as an error code")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  ::std::ostringstream log;
  const auto chain = (notify(log) & fwd) << [&] {
    return cudaErrorNotReady;
  } << [&] {
    return cudaSuccess;
  };
  EXPECT(chain.forwarded());
  EXPECT(chain.status<cudaError_t>() == cudaErrorNotReady);
  EXPECT(log.str().find("cudaErrorNotReady") != ::std::string::npos);
  // a void action feeds nothing
  int ran          = 0;
  const auto quiet = notify(log) << [&] {
    ++ran;
  };
  EXPECT(ran == 1);
  EXPECT(!quiet.forwarded());
};

UNITTEST("error sinks: retry on a status-returning action")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  int n        = 0;
  const auto c = if_equal(cudaErrorNotReady)(retry * 3) << [&]() noexcept {
    return ++n < 3 ? cudaErrorNotReady : cudaSuccess;
  };
  EXPECT(!c.forwarded());
  EXPECT(n == 3);
  n             = 0;
  const auto c2 = if_equal(cudaErrorNotReady)(retry * 2) << [&]() noexcept {
    ++n;
    return cudaErrorNotReady;
  };
  EXPECT(c2.status<cudaError_t>() == cudaErrorNotReady); // exhausted: forwarded
  EXPECT(n == 3); // one attempt plus two retries

  // The code channel forwards by value, so a re-run of a nothrow action keeps `<<` noexcept.
  const auto thrice     = retry * 3;
  using nothrow_action  = cudaError_t (&)() noexcept;
  using throwing_action = cudaError_t (&)();
  static_assert(noexcept(retry.at(::cuda::std::source_location{}) << ::cuda::std::declval<nothrow_action>()));
  static_assert(noexcept(thrice.at(::cuda::std::source_location{}) << ::cuda::std::declval<nothrow_action>()));
  static_assert(!noexcept(retry.at(::cuda::std::source_location{}) << ::cuda::std::declval<throwing_action>()));
  static_assert(!noexcept(thrice.at(::cuda::std::source_location{}) << ::cuda::std::declval<throwing_action>()));
};

UNITTEST("error sinks: backoff on a status-returning action")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  int n        = 0;
  const auto c = backoff(3, ::std::chrono::milliseconds{1}) << [&]() noexcept {
    return ++n < 3 ? cudaErrorNotReady : cudaSuccess;
  };
  EXPECT(!c.forwarded());
  EXPECT(n == 3);
  n             = 0;
  const auto c2 = backoff(2, ::std::chrono::milliseconds{1}) << [&]() noexcept {
    ++n;
    return cudaErrorNotReady;
  };
  EXPECT(c2.status<cudaError_t>() == cudaErrorNotReady); // exhausted: forwarded
  EXPECT(n == 3); // one attempt plus two re-runs
};

UNITTEST("error sinks: (notify & retry) * 3")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  ::std::ostringstream log;
  int n        = 0;
  const auto c = ((notify(log) & retry) * 3) << [&]() noexcept {
    return ++n < 4 ? cudaErrorNotReady : cudaSuccess;
  };
  EXPECT(!c.forwarded());
  EXPECT(n == 4);
  size_t lines = 0;
  for (const char ch : log.str())
  {
    lines += ch == '\n';
  }
  EXPECT(lines == 3);
};

UNITTEST("error sinks: one action, two routes, two treatments")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  ::std::ostringstream log;
  const auto pol = returned(subst(cudaSuccess)) | thrown(notify(log) & fwd);
  bool c         = false;
  auto body      = [&]() -> cudaError_t {
    if (c)
    {
      throw ::std::runtime_error("abc");
    }
    return cudaErrorInvalidValue;
  };
  EXPECT(!(pol << body).forwarded());
  EXPECT(log.str().empty());
  c             = true;
  bool rethrown = false;
  try
  {
    pol << body;
  }
  catch (const ::std::runtime_error& e)
  {
    rethrown = ::std::string(e.what()) == "abc";
  }
  EXPECT(rethrown);
  EXPECT(log.str().find("abc") != ::std::string::npos);
};

UNITTEST("error sinks: exception to code with thrown<E>(f)")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  const auto pol =
    thrown<cuda_exception>([](const cuda_exception& e) {
      return e.status<cudaError_t>();
    })
    | thrown([](const ::std::exception&) {
        return cudaErrorUnknown;
      })
    | returned(fwd); // the callables return a status, so the code channel must be covered too (rule 5)
  // the converter answers a status; under << that answer is fed like a returned code, so it is forwarded
  const auto c = pol << [&]() -> cudaError_t {
    throw cuda_exception(cudaErrorInvalidValue);
  };
  EXPECT(c.forwarded());
  EXPECT(c.status<cudaError_t>() == cudaErrorInvalidValue);
  const auto c2 = pol << [&]() -> cudaError_t {
    throw ::std::runtime_error("x");
  };
  EXPECT(c2.status<cudaError_t>() == cudaErrorUnknown);
};

UNITTEST("error sinks: code to exception with returned<S>(f)")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  const auto pol = returned<cudaError_t>([](cudaError_t s) -> cudaError_t {
    throw ::std::runtime_error(cudaGetErrorName(s));
  });
  bool caught    = false;
  try
  {
    pol << cudaErrorInvalidValue;
  }
  catch (const ::std::runtime_error& e)
  {
    caught = ::std::string(e.what()) == "cudaErrorInvalidValue";
  }
  EXPECT(caught);
};

UNITTEST("error sinks: a noexcept status-returning action is legal")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  const auto c = fwd << []() noexcept {
    return cudaErrorInvalidValue;
  };
  EXPECT(c.status<cudaError_t>() == cudaErrorInvalidValue);
};

UNITTEST("error sinks: a re-run that throws is offered to the policy")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  int n        = 0;
  const auto c = (if_equal(cudaErrorNotReady)(retry * 3) | thrown(subst(cudaSuccess))) << [&]() -> cudaError_t {
    if (++n == 2)
    {
      throw ::std::runtime_error("second attempt");
    }
    return cudaErrorNotReady;
  };
  EXPECT(!c.forwarded()); // the throw on the second attempt was handled by the thrown(...) arm
  EXPECT(n == 2);
};

UNITTEST("error sinks: polling idiom under section 1's |")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  // A status that if_equal(...)(fwd) passes through goes on to the right arm of |; keeping the
  // not-ready code is a substitution that handles it.
  const auto pol = if_equal(cudaErrorNotReady)(subst(cudaErrorNotReady)) | unwind;
  pol << cudaErrorNotReady;
  pol << cudaSuccess;
  bool threw = false;
  try
  {
    pol << cudaErrorInvalidValue;
  }
  catch (const cuda_exception& e)
  {
    threw = e.status<cudaError_t>() == cudaErrorInvalidValue;
  }
  EXPECT(threw);
};

UNITTEST("error sinks: composites and the bridge on a code")
{
  using namespace cuda::experimental::stf;
  using namespace cuda::experimental::stf::sump;
  // A hook-only user policy sees the status's exception through the bridge; one that passes
  // through hands the status on unchanged.
  error_sinks_test::succeed_on<cuda_exception>{} << cudaErrorInvalidValue;
  EXPECT(((error_sinks_test::succeed_on<::std::bad_alloc>{} | fwd) << cudaErrorInvalidValue).status<cudaError_t>()
         == cudaErrorInvalidValue);
  // `*` offers the status again while it passes through, then the next arm answers.
  ::std::ostringstream log;
  ((notify(log) & fwd) * 3 | subst(cudaSuccess)) << cudaErrorNotReady;
  size_t lines = 0;
  for (const char c : log.str())
  {
    lines += c == '\n';
  }
  EXPECT(lines == 3);
  // always: the finalizer runs whether the head handles the status or passes it through.
  ::std::string note;
  always(fwd, store(&note)) << cudaErrorInvalidValue;
  EXPECT(note.find("cudaErrorInvalidValue") != ::std::string::npos);
  // Nothing leaves the status unchanged; a nullary guard gates the sequence, and whether the
  // status was handled or passed through shows in the chain.
  noop << CUDA_ERROR_NOT_READY;
  bool open       = false;
  const auto gate = [&] {
    return open;
  };
  EXPECT(((when(gate)(noop) | fwd) << cudaErrorInvalidValue).forwarded());
  open = true;
  EXPECT(!((when(gate)(noop) | fwd) << cudaErrorInvalidValue).forwarded());
  // The text targets of store take the trait's name, allocation-bounded for a span.
  char buffer[64]{};
  store(::cuda::std::span<char>(buffer)) << cudaErrorInvalidValue;
  EXPECT(::std::string_view{buffer}.find("cudaErrorInvalidValue") != ::std::string_view::npos);
  // A substitution of the status type keeps the code channel noexcept; the bridge does not, since
  // building the exception may throw. The queries name the carrier: applying a sink directly
  // converts it with a defaulted source_location, which nvcc reports as potentially throwing.
  using subst_carrier = sump::__on_throw_policy<decltype(subst(cudaSuccess))>;
  static_assert(noexcept(::cuda::std::declval<subst_carrier>() << ::cuda::std::declval<cudaError_t>()));
  using bridged_carrier = sump::__on_throw_policy<error_sinks_test::succeed_on<cuda_exception>>;
  static_assert(!noexcept(::cuda::std::declval<bridged_carrier>() << ::cuda::std::declval<cudaError_t>()));
};

UNITTEST("error sinks: the callable channel is unchanged")
{
  using namespace cuda::experimental::stf;
  int value = 0;
  sump::notify->*[&] {
    value = 1;
  };
  EXPECT(value == 1);
  const auto fail = [] {
    throw ::std::runtime_error("x");
  };
  const int answer = sump::subst(-1)->*[&]() -> int {
    fail();
    return 0;
  };
  EXPECT(answer == -1);
};

#endif // _CUDAX_STF_CUDA_STATUS_TRAITS_AVAILABLE

#ifdef UNITTESTED_FILE
UNITTEST("SCOPE(exit)")
{
  //! [SCOPE(exit)]
  // SCOPE(exit) runs the lambda upon the termination of the current scope.
  bool done = false;
  {
    SCOPE(exit)
    {
      done = true;
    };
    EXPECT(!done, "SCOPE_EXIT should not run early.");
  }
  EXPECT(done);
  //! [SCOPE(exit)]
};

UNITTEST("SCOPE(exit) throw policy")
{
  //! [SCOPE(exit) throw policy]
  // Leaving normally: a failed cleanup is an ordinary error and reaches the caller.
  bool propagated = false;
  _CCCL_TRY
  {
    SCOPE(exit)
    {
      throw ::std::runtime_error("cleanup failed");
    };
  }
  _CCCL_CATCH ([[maybe_unused]] const ::std::runtime_error& e)
  {
    propagated = true;
  }
  _CCCL_CATCH_ALL {}
  EXPECT(propagated, "a SCOPE(exit) body that throws on the normal path must propagate");

  // Leaving by exception: the guard runs, and the original exception is unaffected.
  bool original = false;
  int seen      = -1;
  _CCCL_TRY
  {
    SCOPE(exit, failing)
    {
      seen = failing ? 1 : 0;
    };
    throw ::std::logic_error("original");
  }
  _CCCL_CATCH ([[maybe_unused]] const ::std::logic_error& e)
  {
    original = true;
  }
  _CCCL_CATCH_ALL {}
  EXPECT(seen == 1, "the guard must see failing=true while unwinding");
  EXPECT(original, "the original exception must survive the guard");
  //! [SCOPE(exit) throw policy]

  // A body that throws WHILE unwinding is reported and aborts; not testable in-process.
};

UNITTEST("SCOPE(exit, outcome)")
{
  //! [SCOPE(exit, outcome)]
  // One guard, both outcomes: the parameter is true only when the scope is left by an
  // exception thrown inside it.
  int seen = -1;
  {
    SCOPE(exit, failing)
    {
      seen = failing ? 1 : 0;
    };
  }
  EXPECT(seen == 0, "normal exit must report not-failing");

  _CCCL_TRY
  {
    SCOPE(exit, failing)
    {
      seen = failing ? 1 : 0;
    };
    throw 42;
  }
  _CCCL_CATCH_ALL {}
  EXPECT(seen == 1, "exceptional exit must report failing");

  // A guard created while somebody else's exception is being handled is NOT failing: the
  // comparison is relative to the count at construction.
  _CCCL_TRY
  {
    throw 7;
  }
  _CCCL_CATCH_ALL
  {
    SCOPE(exit, failing)
    {
      seen = failing ? 1 : 0;
    };
  }
  EXPECT(seen == 0, "a guard inside a handler must not report failing");
  //! [SCOPE(exit, outcome)]

  // Negative-compile expectations (kept as comments next to the code they guard):
  //  - SCOPE(fail, x) { ... };     // "SCOPE(fail) ... takes no parameter"
  //  - SCOPE(success, x) { ... };  // "SCOPE(success) ... takes no parameter"
};

UNITTEST("SCOPE(fail)")
{
  //! [SCOPE(fail)]
  bool done = false;
  {
    SCOPE(fail)
    {
      done = true;
    };
    EXPECT(!done, "SCOPE_FAIL should not run early.");
  }
  EXPECT(!done);

  try
  {
    SCOPE(fail)
    {
      done = true;
    };
    EXPECT(!done);
    throw 42;
  }
  catch (...)
  {
    EXPECT(done);
  }
  //! [SCOPE(fail)]
};

UNITTEST("SCOPE(success)")
{
  //! [SCOPE(success)]
  bool done = false;
  {
    SCOPE(success)
    {
      done = true;
    };
    EXPECT(!done);
  }
  EXPECT(done);
  done = false;

  try
  {
    SCOPE(success)
    {
      done = true;
    };
    EXPECT(!done);
    throw 42;
  }
  catch (...)
  {
    EXPECT(!done);
  }
  //! [SCOPE(success)]
};

UNITTEST("SCOPE combinations")
{
  //! [SCOPE combinations]
  int counter = 0;
  {
    SCOPE(exit)
    {
      EXPECT(counter == 2);
      counter = 0;
    };
    SCOPE(success)
    {
      EXPECT(counter == 1);
      ++counter;
    };
    SCOPE(exit)
    {
      EXPECT(counter == 0);
      ++counter;
    };
    EXPECT(counter == 0);
  }
  EXPECT(counter == 0);
  //! [SCOPE combinations]
};

UNITTEST("policies inside handlers")
{
  using namespace cuda::experimental::stf;
  namespace pol = cuda::experimental::stf::sump;

  // SCOPE(fail) declared inside a catch block fires only when the HANDLER throws, never
  // for the exception being handled. The relative uncaught_exceptions() idiom guarantees
  // it; this is the classic case that broke bool uncaught_exception().
  bool __fail_fired = false;
  _CCCL_TRY
  {
    throw 1;
  }
  _CCCL_CATCH_ALL
  {
    SCOPE(fail)
    {
      __fail_fired = true;
    };
  }
  EXPECT(!__fail_fired);

  _CCCL_TRY
  {
    _CCCL_TRY
    {
      throw 1;
    }
    _CCCL_CATCH_ALL
    {
      SCOPE(fail)
      {
        __fail_fired = true;
      };
      throw 2;
    }
  }
  _CCCL_CATCH_ALL {}
  EXPECT(__fail_fired);

  // SCOPE(success) inside a handler: the dual, fires on the handler's normal exit.
  bool __success_fired = false;
  _CCCL_TRY
  {
    throw 1;
  }
  _CCCL_CATCH_ALL
  {
    SCOPE(success)
    {
      __success_fired = true;
    };
  }
  EXPECT(__success_fired);

  // a sink composes inside a handler; fwd's bare `throw;` inside the inner
  // expression's catch is legal while an outer exception is also being handled.
  int __v = 0;
  _CCCL_TRY
  {
    throw ::std::runtime_error("outer");
  }
  _CCCL_CATCH_ALL
  {
    __v = (pol::fwd | pol::subst(7))->*[]() -> int {
      throw ::std::logic_error("inner");
    };
  }
  EXPECT(__v == 7);

  // defer inside a handler captures the exception ITS BODY threw (current
  // inside its own catch), never the exception the surrounding handler is handling.
  _CCCL_TRY
  {
    throw ::std::runtime_error("outer");
  }
  _CCCL_CATCH_ALL
  {
    auto __ep = pol::defer->*[]() -> ::std::exception_ptr {
      throw ::std::logic_error("inner");
    };
    bool __got_inner = false;
    _CCCL_TRY
    {
      ::std::rethrow_exception(__ep);
    }
    _CCCL_CATCH ([[maybe_unused]] const ::std::logic_error& __e)
    {
      __got_inner = true;
    }
    _CCCL_CATCH_ALL {}
    EXPECT(__got_inner);
  }
};

#endif // UNITTESTED_FILE
