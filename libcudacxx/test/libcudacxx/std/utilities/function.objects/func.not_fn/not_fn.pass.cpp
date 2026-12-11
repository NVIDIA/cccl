//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// TODO: there's multiple failures that appear to be all about overload resolution and SFINAE,
// and they will require further debugging to pinpoint the root cause of (almost certainly a
// compiler bug)

// template <class F> unspecified not_fn(F&& f);

#include <cuda/std/functional>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <nv/target>
// #include <cuda/std/string>
#include <cuda/std/cassert>

#include "test_macros.h"
// #include "type_id.h"

TEST_NV_DIAG_SUPPRESS(set_but_not_used)

///////////////////////////////////////////////////////////////////////////////
//                       CALLABLE TEST TYPES
///////////////////////////////////////////////////////////////////////////////

TEST_FUNC bool returns_true()
{
  return true;
}

template <class Ret = bool>
struct MoveOnlyCallable
{
  MoveOnlyCallable(MoveOnlyCallable const&) = delete;
  TEST_FUNC MoveOnlyCallable(MoveOnlyCallable&& other)
      : value(other.value)
  {
    other.value = !other.value;
  }

  template <class... Args>
  TEST_FUNC Ret operator()(Args&&...)
  {
    return Ret{value};
  }

  TEST_FUNC explicit MoveOnlyCallable(bool x)
      : value(x)
  {}
  Ret value;
};

template <class Ret = bool>
struct CopyCallable
{
  TEST_FUNC CopyCallable(CopyCallable const& other)
      : value(other.value)
  {}

  TEST_FUNC CopyCallable(CopyCallable&& other)
      : value(other.value)
  {
    other.value = !other.value;
  }

  template <class... Args>
  TEST_FUNC Ret operator()(Args&&...)
  {
    return Ret{value};
  }

  TEST_FUNC explicit CopyCallable(bool x)
      : value(x)
  {}
  Ret value;
};

template <class Ret = bool>
struct ConstCallable
{
  TEST_FUNC ConstCallable(ConstCallable const& other)
      : value(other.value)
  {}

  TEST_FUNC ConstCallable(ConstCallable&& other)
      : value(other.value)
  {
    other.value = !other.value;
  }

  template <class... Args>
  TEST_FUNC Ret operator()(Args&&...) const
  {
    return Ret{value};
  }

  TEST_FUNC explicit ConstCallable(bool x)
      : value(x)
  {}
  Ret value;
};

template <class Ret = bool>
struct NoExceptCallable
{
  TEST_FUNC NoExceptCallable(NoExceptCallable const& other)
      : value(other.value)
  {}

  template <class... Args>
  TEST_FUNC Ret operator()(Args&&...) noexcept
  {
    return Ret{value};
  }

  template <class... Args>
  TEST_FUNC Ret operator()(Args&&...) const noexcept
  {
    return Ret{value};
  }

  TEST_FUNC explicit NoExceptCallable(bool x)
      : value(x)
  {}
  Ret value;
};

struct CopyAssignableWrapper
{
  CopyAssignableWrapper(CopyAssignableWrapper const&)            = default;
  CopyAssignableWrapper(CopyAssignableWrapper&&)                 = default;
  CopyAssignableWrapper& operator=(CopyAssignableWrapper const&) = default;
  CopyAssignableWrapper& operator=(CopyAssignableWrapper&&)      = default;

  template <class... Args>
  TEST_FUNC bool operator()(Args&&...)
  {
    return value;
  }

  TEST_FUNC explicit CopyAssignableWrapper(bool x)
      : value(x)
  {}
  bool value;
};

struct MoveAssignableWrapper
{
  MoveAssignableWrapper(MoveAssignableWrapper const&)            = delete;
  MoveAssignableWrapper(MoveAssignableWrapper&&)                 = default;
  MoveAssignableWrapper& operator=(MoveAssignableWrapper const&) = delete;
  MoveAssignableWrapper& operator=(MoveAssignableWrapper&&)      = default;

  template <class... Args>
  TEST_FUNC bool operator()(Args&&...)
  {
    return value;
  }

  TEST_FUNC explicit MoveAssignableWrapper(bool x)
      : value(x)
  {}
  bool value;
};

struct MemFunCallable
{
  TEST_FUNC explicit MemFunCallable(bool x)
      : value(x)
  {}

  TEST_FUNC bool return_value() const
  {
    return value;
  }
  TEST_FUNC bool return_value_nc()
  {
    return value;
  }
  bool value;
};

enum CallType : unsigned
{
  CT_None,
  CT_NonConst = 1,
  CT_Const    = 2,
  CT_LValue   = 4,
  CT_RValue   = 8
};

TEST_FUNC inline constexpr CallType operator|(CallType LHS, CallType RHS)
{
  return static_cast<CallType>(static_cast<unsigned>(LHS) | static_cast<unsigned>(RHS));
}

#if 0

TEST_GLOBAL_VARIABLE CallType      ForwardingCallObject_last_call_type = CT_None;
TEST_GLOBAL_VARIABLE TypeID const* ForwardingCallObject_last_call_args = nullptr;

struct ForwardingCallObject {

  template <class ...Args>
  TEST_FUNC
  bool operator()(Args&&...) & {
      set_call<Args&&...>(CT_NonConst | CT_LValue);
      return true;
  }

  template <class ...Args>
  TEST_FUNC
  bool operator()(Args&&...) const & {
      set_call<Args&&...>(CT_Const | CT_LValue);
      return true;
  }

  // Don't allow the call operator to be invoked as an rvalue.
  template <class ...Args>
  TEST_FUNC
  bool operator()(Args&&...) && {
      set_call<Args&&...>(CT_NonConst | CT_RValue);
      return true;
  }

  template <class ...Args>
  TEST_FUNC
  bool operator()(Args&&...) const && {
      set_call<Args&&...>(CT_Const | CT_RValue);
      return true;
  }

  template <class ...Args>
  TEST_FUNC
  static void set_call(CallType type) {
      assert(ForwardingCallObject_last_call_type == CT_None);
      assert(ForwardingCallObject_last_call_args == nullptr);
      ForwardingCallObject_last_call_type = type;
      ForwardingCallObject_last_call_args = &makeArgumentID<Args...>();
  }

  template <class ...Args>
  TEST_FUNC
  static bool check_call(CallType type) {
      bool result =
           ForwardingCallObject_last_call_type == type
        && ForwardingCallObject_last_call_args
        && *ForwardingCallObject_last_call_args == makeArgumentID<Args...>();
      ForwardingCallObject_last_call_type = CT_None;
      ForwardingCallObject_last_call_args = nullptr;
      return result;
  }
};

#endif

///////////////////////////////////////////////////////////////////////////////
//                        BOOL TEST TYPES
///////////////////////////////////////////////////////////////////////////////

#if !_CCCL_TILE_COMPILATION() // error: a non-__tile__ variable ("EvilBool_bang_called") cannot be used in tile code
TEST_GLOBAL_VARIABLE int EvilBool_bang_called = 0;
struct EvilBool
{
  EvilBool(EvilBool const&) = default;
  EvilBool(EvilBool&&)      = default;

  TEST_FUNC friend EvilBool operator!(EvilBool const& other)
  {
    ++EvilBool_bang_called;
    return EvilBool{!other.value};
  }

private:
  friend struct MoveOnlyCallable<EvilBool>;
  friend struct CopyCallable<EvilBool>;
  friend struct NoExceptCallable<EvilBool>;

  TEST_FUNC explicit EvilBool(bool x)
      : value(x)
  {}
  EvilBool& operator=(EvilBool const& other) = default;

public:
  bool value;
};
#endif // !_CCCL_TILE_COMPILATION()

struct ExplicitBool
{
  ExplicitBool(ExplicitBool const&) = default;
  ExplicitBool(ExplicitBool&&)      = default;

  TEST_FUNC explicit operator bool() const
  {
    return value;
  }

private:
  friend struct MoveOnlyCallable<ExplicitBool>;
  friend struct CopyCallable<ExplicitBool>;

  TEST_FUNC explicit ExplicitBool(bool x)
      : value(x)
  {}
  TEST_FUNC ExplicitBool& operator=(bool x)
  {
    value = x;
    return *this;
  }

  bool value;
};

struct NoExceptEvilBool
{
  NoExceptEvilBool(NoExceptEvilBool const&)                  = default;
  NoExceptEvilBool(NoExceptEvilBool&&)                       = default;
  NoExceptEvilBool& operator=(NoExceptEvilBool const& other) = default;

  TEST_FUNC explicit NoExceptEvilBool(bool x)
      : value(x)
  {}

  TEST_FUNC friend NoExceptEvilBool operator!(NoExceptEvilBool const& other) noexcept
  {
    return NoExceptEvilBool{!other.value};
  }

  bool value;
};

TEST_FUNC void constructor_tests()
{
  {
    using T = MoveOnlyCallable<bool>;
    T value(true);
    using RetT = decltype(cuda::std::not_fn(cuda::std::move(value)));
    static_assert(cuda::std::is_move_constructible<RetT>::value);
    static_assert(!cuda::std::is_copy_constructible<RetT>::value);
    static_assert(!cuda::std::is_move_assignable<RetT>::value);
    static_assert(!cuda::std::is_copy_assignable<RetT>::value);
    auto ret = cuda::std::not_fn(cuda::std::move(value));
    // test it was moved from
    assert(value.value == false);
    // test that ret() negates the original value 'true'
    assert(ret() == false);
    assert(ret(0, 0.0, "blah") == false);
    // Move ret and test that it was moved from and that ret2 got the
    // original value.
    auto ret2 = cuda::std::move(ret);
    assert(ret() == true);
    assert(ret2() == false);
    assert(ret2(42) == false);
  }
  {
    using T = CopyCallable<bool>;
    T value(false);
    using RetT = decltype(cuda::std::not_fn(value));
    static_assert(cuda::std::is_move_constructible<RetT>::value);
    static_assert(cuda::std::is_copy_constructible<RetT>::value);
    static_assert(!cuda::std::is_move_assignable<RetT>::value);
    static_assert(!cuda::std::is_copy_assignable<RetT>::value);
    auto ret = cuda::std::not_fn(value);
    // test that value is unchanged (copied not moved)
    assert(value.value == false);
    // test 'ret' has the original value
    assert(ret() == true);
    assert(ret(42, 100) == true);
    // move from 'ret' and check that 'ret2' has the original value.
    auto ret2 = cuda::std::move(ret);
    assert(ret() == false);
    assert(ret2() == true);
    assert(ret2("abc") == true);
  }
  {
    using T = CopyAssignableWrapper;
    T value(true);
    T value2(false);
    using RetT = decltype(cuda::std::not_fn(value));
    static_assert(cuda::std::is_move_constructible<RetT>::value);
    static_assert(cuda::std::is_copy_constructible<RetT>::value);
    static_assert(cuda::std::is_move_assignable<RetT>::value);
    static_assert(cuda::std::is_copy_assignable<RetT>::value);
    auto ret = cuda::std::not_fn(value);
    assert(ret() == false);
    auto ret2 = cuda::std::not_fn(value2);
    assert(ret2() == true);
#ifdef _CUDA_STD_VERSION
    ret = ret2;
    assert(ret() == true);
    assert(ret2() == true);
#endif // _CUDA_STD_VERSION
  }
  {
    using T = MoveAssignableWrapper;
    T value(true);
    T value2(false);
    using RetT = decltype(cuda::std::not_fn(cuda::std::move(value)));
    static_assert(cuda::std::is_move_constructible<RetT>::value);
    static_assert(!cuda::std::is_copy_constructible<RetT>::value);
    static_assert(cuda::std::is_move_assignable<RetT>::value);
    static_assert(!cuda::std::is_copy_assignable<RetT>::value);
    auto ret = cuda::std::not_fn(cuda::std::move(value));
    assert(ret() == false);
    auto ret2 = cuda::std::not_fn(cuda::std::move(value2));
    assert(ret2() == true);
#ifdef _CUDA_STD_VERSION
    ret = cuda::std::move(ret2);
    assert(ret() == true);
#endif // _CUDA_STD_VERSION
  }
}

TEST_FUNC void return_type_tests()
{
  using cuda::std::is_same;
  {
    using T  = CopyCallable<bool>;
    auto ret = cuda::std::not_fn(T{false});
    static_assert(is_same<decltype(ret()), bool>::value);
    static_assert(is_same<decltype(ret("abc")), bool>::value);
    assert(ret() == true);
  }
  {
    using T  = CopyCallable<ExplicitBool>;
    auto ret = cuda::std::not_fn(T{true});
    static_assert(is_same<decltype(ret()), bool>::value);
    // static_assert(is_same<decltype(ret(cuda::std::string("abc"))), bool>::value);
    assert(ret() == false);
  }
#if !_CCCL_TILE_COMPILATION() // error: a non-__tile__ variable ("EvilBool_bang_called") cannot be used in tile code
  {
    using T  = CopyCallable<EvilBool>;
    auto ret = cuda::std::not_fn(T{false});
    static_assert(is_same<decltype(ret()), EvilBool>::value);
    EvilBool_bang_called = 0;
    auto value_ret       = ret();
    assert(EvilBool_bang_called == 1);
    assert(value_ret.value == true);
    ret();
    assert(EvilBool_bang_called == 2);
  }
#endif // !_CCCL_TILE_COMPILATION()
}

// Other tests only test using objects with call operators. Test various
// other callable types here.
TEST_FUNC void other_callable_types_test()
{
#if !_CCCL_TILE_COMPILATION() // error: function-to-pointer decay is unsupported in tile code
  { // test with function pointer
    auto ret = cuda::std::not_fn(returns_true);
    assert(ret() == false);
  }
#endif // !_CCCL_TILE_COMPILATION()
  { // test with lambda
    auto returns_value = [](bool value) {
      return value;
    };
    auto ret = cuda::std::not_fn(returns_value);
    assert(ret(true) == false);
    assert(ret(false) == true);
  }
#if !_CCCL_TILE_COMPILATION() // error: taking address or reference of a function is unsupported in tile mode!"
  { // test with pointer to member function
    MemFunCallable mt(true);
    const MemFunCallable mf(false);
    auto ret = cuda::std::not_fn(&MemFunCallable::return_value);
    assert(ret(mt) == false);
    assert(ret(mf) == true);
    assert(ret(&mt) == false);
    assert(ret(&mf) == true);
  }
  { // test with pointer to member function
    MemFunCallable mt(true);
    MemFunCallable mf(false);
    auto ret = cuda::std::not_fn(&MemFunCallable::return_value_nc);
    assert(ret(mt) == false);
    assert(ret(mf) == true);
    assert(ret(&mt) == false);
    assert(ret(&mf) == true);
  }
#endif // !_CCCL_TILE_COMPILATION()
  { // test with pointer to member data
    MemFunCallable mt(true);
    const MemFunCallable mf(false);
    auto ret = cuda::std::not_fn(&MemFunCallable::value);
    assert(ret(mt) == false);
    assert(ret(mf) == true);
    assert(ret(&mt) == false);
    assert(ret(&mf) == true);
  }
}

#if TEST_HAS_EXCEPTIONS()
void throws_in_constructor_test()
{
  struct ThrowsOnCopy
  {
    ThrowsOnCopy() = default;
    // NVCC claims this is a host device function so we need to hack around it
    TEST_FUNC ThrowsOnCopy(ThrowsOnCopy const&)
    {
      NV_IF_TARGET(NV_IS_HOST, throw 42;)
    }
    [[noreturn]] bool operator()() const
    {
      assert(false);
      cuda::std::unreachable();
    }
  };
  try
  {
    ThrowsOnCopy cp{};
    (void) cuda::std::not_fn(cp);
    assert(false);
  }
  catch (int const& value)
  {
    assert(value == 42);
  }
}
#endif // TEST_HAS_EXCEPTIONS()

TEST_FUNC void call_operator_sfinae_test()
{
#if !_CCCL_TILE_COMPILATION() // error: function-to-pointer decay is unsupported in tile code
  { // wrong number of arguments
    using T = decltype(cuda::std::not_fn(returns_true));
    static_assert(cuda::std::is_invocable<T>::value); // callable only with no args
    static_assert(!cuda::std::is_invocable<T, bool>::value);
  }
  { // violates const correctness (member function pointer)
    using T = decltype(cuda::std::not_fn(&MemFunCallable::return_value_nc));
    static_assert(cuda::std::is_invocable<T, MemFunCallable&>::value);
    static_assert(!cuda::std::is_invocable<T, const MemFunCallable&>::value);
  }
#endif // !_CCCL_TILE_COMPILATION()
  { // violates const correctness (call object)
    using Obj = CopyCallable<bool>;
    using NCT = decltype(cuda::std::not_fn(Obj{true}));
    using CT  = const NCT;
    static_assert(cuda::std::is_invocable<NCT>::value);
    static_assert(!cuda::std::is_invocable<CT>::value);
  }
  // NVRTC appears to be unhappy about... the lambda?
  // but doesn't let me fix it with annotations
#if !TEST_CUDA_COMPILER(NVRTC)
  { // returns bad type with no operator!
    auto fn = [](auto x) {
      return x;
    };
    using T = decltype(cuda::std::not_fn(fn));
    static_assert(cuda::std::is_invocable<T, bool>::value);
    // static_assert(!cuda::std::is_invocable<T, cuda::std::string>::value);
    unused(fn);
  }
#endif // TEST_CUDA_COMPILER(NVRTC)
}

#if 0
TEST_FUNC
void call_operator_forwarding_test()
{
    using Fn = ForwardingCallObject;
    auto obj = cuda::std::not_fn(Fn{});
    const auto& c_obj = obj;
    { // test zero args
        obj();
        assert(Fn::check_call<>(CT_NonConst | CT_LValue));
        cuda::std::move(obj)();
        assert(Fn::check_call<>(CT_NonConst | CT_RValue));
        c_obj();
        assert(Fn::check_call<>(CT_Const | CT_LValue));
        cuda::std::move(c_obj)();
        assert(Fn::check_call<>(CT_Const | CT_RValue));
    }
    { // test value categories
        int x = 42;
        const int cx = 42;
        obj(x);
        assert(Fn::check_call<int&>(CT_NonConst | CT_LValue));
        obj(cx);
        assert(Fn::check_call<const int&>(CT_NonConst | CT_LValue));
        obj(cuda::std::move(x));
        assert(Fn::check_call<int&&>(CT_NonConst | CT_LValue));
        obj(cuda::std::move(cx));
        assert(Fn::check_call<const int&&>(CT_NonConst | CT_LValue));
        obj(42);
        assert(Fn::check_call<int&&>(CT_NonConst | CT_LValue));
    }
    { // test value categories - rvalue
        int x = 42;
        const int cx = 42;
        cuda::std::move(obj)(x);
        assert(Fn::check_call<int&>(CT_NonConst | CT_RValue));
        cuda::std::move(obj)(cx);
        assert(Fn::check_call<const int&>(CT_NonConst | CT_RValue));
        cuda::std::move(obj)(cuda::std::move(x));
        assert(Fn::check_call<int&&>(CT_NonConst | CT_RValue));
        cuda::std::move(obj)(cuda::std::move(cx));
        assert(Fn::check_call<const int&&>(CT_NonConst | CT_RValue));
        cuda::std::move(obj)(42);
        assert(Fn::check_call<int&&>(CT_NonConst | CT_RValue));
    }
    { // test value categories - const call
        int x = 42;
        const int cx = 42;
        c_obj(x);
        assert(Fn::check_call<int&>(CT_Const | CT_LValue));
        c_obj(cx);
        assert(Fn::check_call<const int&>(CT_Const | CT_LValue));
        c_obj(cuda::std::move(x));
        assert(Fn::check_call<int&&>(CT_Const | CT_LValue));
        c_obj(cuda::std::move(cx));
        assert(Fn::check_call<const int&&>(CT_Const | CT_LValue));
        c_obj(42);
        assert(Fn::check_call<int&&>(CT_Const | CT_LValue));
    }
    { // test value categories - const call rvalue
        int x = 42;
        const int cx = 42;
        cuda::std::move(c_obj)(x);
        assert(Fn::check_call<int&>(CT_Const | CT_RValue));
        cuda::std::move(c_obj)(cx);
        assert(Fn::check_call<const int&>(CT_Const | CT_RValue));
        cuda::std::move(c_obj)(cuda::std::move(x));
        assert(Fn::check_call<int&&>(CT_Const | CT_RValue));
        cuda::std::move(c_obj)(cuda::std::move(cx));
        assert(Fn::check_call<const int&&>(CT_Const | CT_RValue));
        cuda::std::move(c_obj)(42);
        assert(Fn::check_call<int&&>(CT_Const | CT_RValue));
    }
    { // test multi arg
        const double y = 3.14;
        // cuda::std::string s = "abc";
        // obj(42, cuda::std::move(y), s, cuda::std::string{"foo"});
        // Fn::check_call<int&&, const double&&, cuda::std::string&, cuda::std::string&&>(CT_NonConst | CT_LValue);
        // cuda::std::move(obj)(42, cuda::std::move(y), s, cuda::std::string{"foo"});
        // Fn::check_call<int&&, const double&&, cuda::std::string&, cuda::std::string&&>(CT_NonConst | CT_RValue);
        // c_obj(42, cuda::std::move(y), s, cuda::std::string{"foo"});
        // Fn::check_call<int&&, const double&&, cuda::std::string&, cuda::std::string&&>(CT_Const  | CT_LValue);
        // cuda::std::move(c_obj)(42, cuda::std::move(y), s, cuda::std::string{"foo"});
        // Fn::check_call<int&&, const double&&, cuda::std::string&, cuda::std::string&&>(CT_Const  | CT_RValue);
    }
}
#endif

TEST_FUNC void call_operator_noexcept_test()
{
  {
    using T = ConstCallable<bool>;
    T value(true);
    auto ret = cuda::std::not_fn(value);
#if !TEST_COMPILER(NVHPC)
    static_assert(!noexcept(ret()), "call should not be noexcept");
#endif // TEST_COMPILER(NVHPC)
    auto const& cret = ret;
#if !TEST_COMPILER(NVHPC)
    static_assert(!noexcept(cret()), "call should not be noexcept");
#endif // TEST_COMPILER(NVHPC)
    unused(cret);
  }
  {
    using T = NoExceptCallable<bool>;
    T value(true);
    [[maybe_unused]] auto ret = cuda::std::not_fn(value);
    static_assert(noexcept(!::cuda::std::__invoke(value)));
    static_assert(noexcept(!cuda::std::invoke(value)));
// TODO: nvcc gets this wrong, investigate
#if !_CCCL_CUDA_COMPILATION()
    static_assert(noexcept(ret()), "call should be noexcept");
#endif // !_CCCL_CUDA_COMPILATION()
    auto const& cret = ret;
#if !_CCCL_CUDA_COMPILATION()
    static_assert(noexcept(cret()), "call should be noexcept");
#endif // !_CCCL_CUDA_COMPILATION()
    unused(cret);
  }
  {
    using T = NoExceptCallable<NoExceptEvilBool>;
    T value(true);
    [[maybe_unused]] auto ret = cuda::std::not_fn(value);
// TODO: nvcc gets this wrong, investigate
#if !_CCCL_CUDA_COMPILATION()
    static_assert(noexcept(ret()), "call should not be noexcept");
#endif // !_CCCL_CUDA_COMPILATION()
    auto const& cret = ret;
#if !_CCCL_CUDA_COMPILATION()
    static_assert(noexcept(cret()), "call should not be noexcept");
#endif // !_CCCL_CUDA_COMPILATION()
    unused(cret);
  }
#if !_CCCL_TILE_COMPILATION() // error: a non-__tile__ variable ("EvilBool_bang_called") cannot be used in tile code
  {
    using T = NoExceptCallable<EvilBool>;
    T value(true);
    auto ret = cuda::std::not_fn(value);
#  if !TEST_COMPILER(NVHPC)
    static_assert(!noexcept(ret()), "call should not be noexcept");
#  endif // TEST_COMPILER(NVHPC)
    auto const& cret = ret;
#  if !TEST_COMPILER(NVHPC)
    static_assert(!noexcept(cret()), "call should not be noexcept");
#  endif // TEST_COMPILER(NVHPC)
    unused(cret);
  }
#endif // !_CCCL_TILE_COMPILATION()
}

#if !_CCCL_TILE_COMPILATION() // error: virtual function is unsupported in tile code
#  if !TEST_CUDA_COMPILER(CLANG) // https://github.com/llvm/llvm-project/issues/67533
TEST_FUNC void test_lwg2767()
{
  // See https://cplusplus.github.io/LWG/lwg-defects.html#2767
  struct Abstract
  {
    TEST_FUNC virtual void f() const = 0;
  };
  struct Derived : public Abstract
  {
    TEST_FUNC void f() const {}
  };
  struct F
  {
    TEST_FUNC bool operator()(Abstract&&)
    {
      return false;
    }
  };
  {
    Derived d;
    Abstract& a = d;
    bool b      = cuda::std::not_fn(F{})(cuda::std::move(a));
    assert(b);
  }
}
#  endif // TEST_CUDA_COMPILER(CLANG)
#endif // !_CCCL_TILE_COMPILATION

int main(int, char**)
{
  constructor_tests();
  return_type_tests();
  other_callable_types_test();
#if TEST_HAS_EXCEPTIONS()
  NV_IF_TARGET(NV_IS_HOST, (throws_in_constructor_test();))
#endif // TEST_HAS_EXCEPTIONS()
  call_operator_sfinae_test(); // somewhat of an extension
  // call_operator_forwarding_test();
  call_operator_noexcept_test();
#if !_CCCL_TILE_COMPILATION() // error: virtual function is unsupported in tile code
#  if !TEST_CUDA_COMPILER(CLANG)
  test_lwg2767();
#  endif // TEST_CUDA_COMPILER(CLANG)
#endif // !_CCCL_TILE_COMPILATION()

  return 0;
}
