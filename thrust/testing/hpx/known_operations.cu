// Checks that HPX recognizes the function objects of thrust and libcu++, also
// through the wrapper the HPX backend puts around them.

#include <thrust/functional.h>
#include <thrust/system/hpx/detail/function.h>

#include <cuda/functional>
#include <cuda/std/functional>

#include <functional>
#include <type_traits>

#include <unittest/unittest.h>

#if HPX_VERSION_FULL >= 0x020100

template <typename F>
using wrapped = thrust::system::hpx::detail::hpx_wrapped_function<F>;

namespace traits = hpx::traits;

// the wrapper
static_assert(traits::wrapping_function<wrapped<::cuda::std::less<int>>>);
static_assert(std::is_same_v<traits::wrapped_function_t<wrapped<::cuda::std::less<int>>>, ::cuda::std::less<int>>);

// ==, < and >, also wrapped
static_assert(traits::comparator_order_v<::cuda::std::less<int>, int> == traits::comparison_order::ascending);
static_assert(traits::comparator_order_v<::cuda::std::less<>, double> == traits::comparison_order::ascending);
static_assert(traits::comparator_order_v<::cuda::std::ranges::less, int> == traits::comparison_order::ascending);
static_assert(traits::comparator_order_v<::cuda::std::greater<>, int> == traits::comparison_order::descending);
static_assert(traits::comparator_order_v<wrapped<::cuda::std::greater<int>>, int>
              == traits::comparison_order::descending);
static_assert(traits::is_equality_predicate_v<::cuda::std::equal_to<int>, int>);
static_assert(traits::is_equality_predicate_v<wrapped<::cuda::std::equal_to<>>, float>);
static_assert(traits::is_equality_predicate_v<::cuda::std::ranges::equal_to, int>);

// a typed comparator counts only for its own type
static_assert(traits::comparator_order_v<::cuda::std::less<int>, double> == traits::comparison_order::none);
static_assert(!traits::is_equality_predicate_v<::cuda::std::equal_to<int>, double>);

// What HPX derives from the operation of F for values of type T, the same as for
// G
template <typename F, typename G, typename T>
constexpr bool same_operation()
{
  return traits::comparison_of_v<F, T> == traits::comparison_of_v<G, T>
      && traits::comparator_order_v<F, T> == traits::comparator_order_v<G, T>
      && traits::is_equality_predicate_v<F, T> == traits::is_equality_predicate_v<G, T>
      && traits::binary_operation_of_v<F, T> == traits::binary_operation_of_v<G, T>
      && traits::unary_operation_of_v<F, T> == traits::unary_operation_of_v<G, T>
      && traits::get_task_size_for<F, T>::value == traits::get_task_size_for<G, T>::value
      && traits::get_task_size_for<F, T, T>::value == traits::get_task_size_for<G, T, T>::value;
}

template <typename F, typename G>
constexpr bool same_function_object()
{
  return traits::is_transparent_builtin_operation<F>::value == traits::is_transparent_builtin_operation<G>::value
      && traits::is_memory_bound_builtin_operation<F>::value == traits::is_memory_bound_builtin_operation<G>::value
      && same_operation<F, G, int>() && same_operation<F, G, long>() && same_operation<F, G, double>();
}

// each function object of libcu++ has the operation of its counterpart in the
// standard library, bare and wrapped
#  define TEST_SAME(F, G)                                                        \
    static_assert(traits::known_operation<F>::value != traits::operation::none); \
    static_assert(same_function_object<F, G>());                                 \
    static_assert(same_function_object<wrapped<F>, G>())

#  define TEST_STD_OPERATION(op)                   \
    TEST_SAME(::cuda::std::op<>, std::op<>);       \
    TEST_SAME(::cuda::std::op<int>, std::op<int>); \
    TEST_SAME(::cuda::std::op<double>, std::op<double>)

TEST_STD_OPERATION(plus);
TEST_STD_OPERATION(minus);
TEST_STD_OPERATION(multiplies);
TEST_STD_OPERATION(divides);
TEST_STD_OPERATION(modulus);
TEST_STD_OPERATION(negate);
TEST_STD_OPERATION(equal_to);
TEST_STD_OPERATION(not_equal_to);
TEST_STD_OPERATION(less);
TEST_STD_OPERATION(greater);
TEST_STD_OPERATION(less_equal);
TEST_STD_OPERATION(greater_equal);
TEST_STD_OPERATION(logical_and);
TEST_STD_OPERATION(logical_or);
TEST_STD_OPERATION(logical_not);
TEST_STD_OPERATION(bit_and);
TEST_STD_OPERATION(bit_or);
TEST_STD_OPERATION(bit_xor);
TEST_STD_OPERATION(bit_not);

TEST_SAME(::cuda::std::ranges::equal_to, std::ranges::equal_to);
TEST_SAME(::cuda::std::ranges::not_equal_to, std::ranges::not_equal_to);
TEST_SAME(::cuda::std::ranges::less, std::ranges::less);
TEST_SAME(::cuda::std::ranges::greater, std::ranges::greater);
TEST_SAME(::cuda::std::ranges::less_equal, std::ranges::less_equal);
TEST_SAME(::cuda::std::ranges::greater_equal, std::ranges::greater_equal);

// those without a counterpart
static_assert(traits::is_transparent_builtin_operation<::cuda::maximum<>>::value);
static_assert(traits::is_memory_bound_builtin_operation<::cuda::minimum<int>>::value);
static_assert(traits::is_transparent_builtin_operation<thrust::square<>>::value);
static_assert(traits::is_memory_bound_builtin_operation<thrust::square<int>>::value);
static_assert(traits::unary_operation_of_v<wrapped<thrust::square<>>, float> == traits::unary_operation::square);

// a builtin operation called with builtin operands is a nano task, also wrapped
static_assert(traits::get_task_size_for<wrapped<thrust::square<>>, int>::value == hpx::threads::task_size::nano);
static_assert(traits::get_task_size_for<::cuda::std::plus<int>, int, int>::value == hpx::threads::task_size::nano);

// all comparisons, also wrapped
static_assert(traits::comparison_of_v<::cuda::std::less<int>, int> == traits::comparison_kind::less);
static_assert(traits::comparison_of_v<::cuda::std::equal_to<>, int> == traits::comparison_kind::equal_to);
static_assert(traits::comparison_of_v<::cuda::std::not_equal_to<int>, int> == traits::comparison_kind::not_equal_to);
static_assert(traits::comparison_of_v<wrapped<::cuda::std::less_equal<>>, double>
              == traits::comparison_kind::less_equal);
static_assert(traits::comparison_of_v<::cuda::std::greater_equal<int>, int> == traits::comparison_kind::greater_equal);
static_assert(traits::comparison_of_v<::cuda::std::ranges::not_equal_to, double>
              == traits::comparison_kind::not_equal_to);

// cuda::std::ranges::less_equal and greater_equal differ from <= and >= for NaN
static_assert(traits::comparison_of_v<::cuda::std::ranges::less_equal, int> == traits::comparison_kind::less_equal);
static_assert(traits::comparison_of_v<::cuda::std::ranges::less_equal, double> == traits::comparison_kind::none);
static_assert(traits::comparison_of_v<::cuda::std::ranges::greater_equal, float> == traits::comparison_kind::none);

// binary operations, also wrapped
static_assert(traits::binary_operation_of_v<::cuda::std::plus<int>, int> == traits::binary_operation::plus);
static_assert(traits::binary_operation_of_v<wrapped<::cuda::std::multiplies<>>, double>
              == traits::binary_operation::multiplies);
static_assert(traits::binary_operation_of_v<::cuda::std::bit_xor<unsigned>, unsigned>
              == traits::binary_operation::bit_xor);
static_assert(traits::binary_operation_of_v<::cuda::std::plus<int>, double> == traits::binary_operation::none);

// cuda::minimum and cuda::maximum, for types other than floating point
static_assert(traits::binary_operation_of_v<::cuda::minimum<int>, int> == traits::binary_operation::minimum);
static_assert(traits::binary_operation_of_v<wrapped<::cuda::maximum<>>, long> == traits::binary_operation::maximum);
static_assert(traits::binary_operation_of_v<::cuda::minimum<double>, double> == traits::binary_operation::none);
static_assert(traits::binary_operation_of_v<::cuda::maximum<>, float> == traits::binary_operation::none);

// identity projections
static_assert(traits::is_identity_projection_v<::cuda::std::identity>);

void TestKnownOperationsUnwrap()
{
  wrapped<::cuda::std::less<int>> const w{::cuda::std::less<int>{}};
  CHECK(&traits::unwrap_function(w) == &w.m_f);
}

#else

void TestKnownOperationsUnwrap() {}

#endif // HPX_VERSION_FULL >= 0x020100

TEST_CASE("TestKnownOperationsUnwrap", "[known_operations]")
{
  TestKnownOperationsUnwrap();
}
