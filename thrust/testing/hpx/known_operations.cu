// Checks that HPX recognizes the function objects of thrust and libcu++, also
// through the wrapper the HPX backend puts around them.

#include <thrust/functional.h>
#include <thrust/system/hpx/detail/function.h>

#include <cuda/functional>
#include <cuda/std/functional>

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

// builtin operations
static_assert(traits::is_transparent_builtin_operation<::cuda::std::plus<>>::value);
static_assert(traits::is_typed_builtin_operation<::cuda::std::plus<int>>::value);
static_assert(traits::is_memory_bound_builtin_operation<::cuda::std::less<int>>::value);
static_assert(!traits::is_memory_bound_builtin_operation<::cuda::std::divides<int>>::value);
static_assert(traits::is_transparent_builtin_operation<::cuda::std::ranges::less>::value);
static_assert(traits::is_typed_builtin_operation<::cuda::maximum<int>>::value);
static_assert(traits::is_transparent_builtin_operation<thrust::square<>>::value);
static_assert(traits::is_typed_builtin_operation<thrust::square<float>>::value);
static_assert(traits::is_memory_bound_builtin_operation<thrust::square<int>>::value);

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
