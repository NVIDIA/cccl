#include <thrust/detail/config.h>

#include <thrust/device_free.h>
#include <thrust/device_malloc.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/iterator_categories.h>
#include <thrust/iterator/retag.h>
#include <thrust/scan.h>
#include <thrust/tabulate.h>

#include <cuda/functional>
#include <cuda/iterator>
#include <cuda/std/array>
#include <cuda/std/complex>
#include <cuda/std/cstddef>
#include <cuda/std/type_traits>

#include <cstddef>
#include <functional>
#include <iterator>
#include <numeric>
#include <ostream>

#include <unittest/unittest.h>

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
#  include <cub/device/dispatch/tuning/tuning_scan.cuh>
#  include <cub/util_device.cuh>

#  include <cuda/devices>
#endif // THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA

template <class TestVector>
void test_scan_simple()
{
  // The CUDA scan shuffles the accumulator between lanes. custom_numeric has non-trivial copy operations.
#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
  using Vector = cuda::std::conditional_t<cuda::std::is_same_v<TestVector, thrust::device_vector<custom_numeric>>,
                                          thrust::device_vector<cuda::std::complex<float>>,
                                          TestVector>;
#else
  using Vector = TestVector;
#endif
  using T = typename Vector::value_type;
  typename Vector::iterator iter;

  Vector input(5);
  Vector result(5);
  Vector output(5);

  input = {1, 3, -2, 4, -5};
  Vector input_copy(input);

  // inclusive scan
  iter   = thrust::inclusive_scan(input.begin(), input.end(), output.begin());
  result = {1, 4, 2, 6, 1};
  REQUIRE(std::size_t(iter - output.begin()) == input.size());
  REQUIRE(input == input_copy);
  REQUIRE(output == result);

  // exclusive scan
  iter   = thrust::exclusive_scan(input.begin(), input.end(), output.begin(), T(0));
  result = {0, 1, 4, 2, 6};
  REQUIRE(std::size_t(iter - output.begin()) == input.size());
  REQUIRE(input == input_copy);
  REQUIRE(output == result);

  // exclusive scan with init
  iter   = thrust::exclusive_scan(input.begin(), input.end(), output.begin(), T(3));
  result = {3, 4, 7, 5, 9};
  REQUIRE(std::size_t(iter - output.begin()) == input.size());
  REQUIRE(input == input_copy);
  REQUIRE(output == result);

  // inclusive scan with op
  iter   = thrust::inclusive_scan(input.begin(), input.end(), output.begin(), ::cuda::std::plus<T>());
  result = {1, 4, 2, 6, 1};
  REQUIRE(std::size_t(iter - output.begin()) == input.size());
  REQUIRE(input == input_copy);
  REQUIRE(output == result);

  // inclusive scan with init and op
  iter   = thrust::inclusive_scan(input.begin(), input.end(), output.begin(), T(-1), ::cuda::std::multiplies<T>());
  result = {-1, -3, 6, 24, -120};
  REQUIRE(std::size_t(iter - output.begin()) == input.size());
  REQUIRE(input == input_copy);
  REQUIRE(output == result);

  // exclusive scan with init and op
  iter   = thrust::exclusive_scan(input.begin(), input.end(), output.begin(), T(3), ::cuda::std::plus<T>());
  result = {3, 4, 7, 5, 9};
  REQUIRE(std::size_t(iter - output.begin()) == input.size());
  REQUIRE(input == input_copy);
  REQUIRE(output == result);

  // inplace inclusive scan
  input  = input_copy;
  iter   = thrust::inclusive_scan(input.begin(), input.end(), input.begin());
  result = {1, 4, 2, 6, 1};
  REQUIRE(std::size_t(iter - input.begin()) == input.size());
  REQUIRE(input == result);

  // inplace inclusive scan with init and op
  input  = input_copy;
  iter   = thrust::inclusive_scan(input.begin(), input.end(), input.begin(), T(3), ::cuda::std::plus<T>());
  result = {4, 7, 5, 9, 4};
  REQUIRE(std::size_t(iter - input.begin()) == input.size());
  REQUIRE(input == result);

  // inplace exclusive scan with init
  input  = input_copy;
  iter   = thrust::exclusive_scan(input.begin(), input.end(), input.begin(), T(3));
  result = {3, 4, 7, 5, 9};
  REQUIRE(std::size_t(iter - input.begin()) == input.size());
  REQUIRE(input == result);

  // inplace exclusive scan with implicit init=0
  input  = input_copy;
  iter   = thrust::exclusive_scan(input.begin(), input.end(), input.begin());
  result = {0, 1, 4, 2, 6};
  REQUIRE(std::size_t(iter - input.begin()) == input.size());
  REQUIRE(input == result);
}
DECLARE_VECTOR_UNITTEST(test_scan_simple);

template <typename InputIterator, typename OutputIterator>
OutputIterator inclusive_scan(my_system& system, InputIterator, InputIterator, OutputIterator result)
{
  system.validate_dispatch();
  return result;
}

TEST_CASE("TestInclusiveScanDispatchExplicit", "[scan]")
{
  thrust::device_vector<int> vec(1);

  my_system sys(0); // NOLINT(misc-const-correctness)
  thrust::inclusive_scan(sys, vec.begin(), vec.begin(), vec.begin());

  REQUIRE(sys.is_valid());
}

template <typename InputIterator, typename OutputIterator>
OutputIterator inclusive_scan(my_tag, InputIterator, InputIterator, OutputIterator result)
{
  *result = 13;
  return result;
}

TEST_CASE("TestInclusiveScanDispatchImplicit", "[scan]")
{
  thrust::device_vector<int> vec(1);

  thrust::inclusive_scan(
    thrust::retag<my_tag>(vec.begin()), thrust::retag<my_tag>(vec.begin()), thrust::retag<my_tag>(vec.begin()));

  REQUIRE(13 == vec.front());
}

template <typename InputIterator, typename OutputIterator>
OutputIterator exclusive_scan(my_system& system, InputIterator, InputIterator, OutputIterator result)
{
  system.validate_dispatch();
  return result;
}

TEST_CASE("TestExclusiveScanDispatchExplicit", "[scan]")
{
  thrust::device_vector<int> vec(1);

  my_system sys(0); // NOLINT(misc-const-correctness)
  thrust::exclusive_scan(sys, vec.begin(), vec.begin(), vec.begin());

  REQUIRE(sys.is_valid());
}

template <typename InputIterator, typename OutputIterator>
OutputIterator exclusive_scan(my_tag, InputIterator, InputIterator, OutputIterator result)
{
  *result = 13;
  return result;
}

TEST_CASE("TestExclusiveScanDispatchImplicit", "[scan]")
{
  thrust::device_vector<int> vec(1);

  thrust::exclusive_scan(
    thrust::retag<my_tag>(vec.begin()), thrust::retag<my_tag>(vec.begin()), thrust::retag<my_tag>(vec.begin()));

  REQUIRE(13 == vec.front());
}

TEST_CASE("TestInclusiveScan32", "[scan]")
{
  using T        = int;
  const size_t n = 32;

  thrust::host_vector<T> h_input   = unittest::random_integers<T>(n);
  thrust::device_vector<T> d_input = h_input;

  thrust::host_vector<T> h_output(n);
  thrust::device_vector<T> d_output(n);

  thrust::inclusive_scan(h_input.begin(), h_input.end(), h_output.begin());
  thrust::inclusive_scan(d_input.begin(), d_input.end(), d_output.begin());

  REQUIRE(d_output == h_output);
}

TEST_CASE("TestExclusiveScan32", "[scan]")
{
  using T        = int;
  const size_t n = 32;
  const T init   = 13;

  thrust::host_vector<T> h_input   = unittest::random_integers<T>(n);
  thrust::device_vector<T> d_input = h_input;

  thrust::host_vector<T> h_output(n);
  thrust::device_vector<T> d_output(n);

  thrust::exclusive_scan(h_input.begin(), h_input.end(), h_output.begin(), init);
  thrust::exclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), init);

  REQUIRE(d_output == h_output);
}

template <class IntVector, class FloatVector>
void test_scan_mixed_types()
{
  // make sure we get types for default args and operators correct
  IntVector int_input{1, 2, 3, 4};
  FloatVector float_input{1.5, 2.5, 3.5, 4.5};
  IntVector int_output(4);
  FloatVector float_output(4);

  // float -> int should use plus<void> operator and float accumulator by default
  thrust::inclusive_scan(float_input.begin(), float_input.end(), int_output.begin());
  REQUIRE(int_output[0] == 1); // in: 1.5 accum: 1.5f out: 1
  REQUIRE(int_output[1] == 4); // in: 2.5 accum: 4.0f out: 4
  REQUIRE(int_output[2] == 7); // in: 3.5 accum: 7.5f out: 7
  REQUIRE(int_output[3] == 12); // in: 4.5 accum: 12.f out: 12

  // float -> float with plus<int> operator (float accumulator)
  thrust::inclusive_scan(float_input.begin(), float_input.end(), float_output.begin(), ::cuda::std::plus<int>());
  REQUIRE(float_output[0] == 1.5f); // in: 1.5 accum: 1.5f out: 1.5f
  REQUIRE(float_output[1] == 3.0f); // in: 2.5 accum: 3.0f out: 3.0f
  REQUIRE(float_output[2] == 6.0f); // in: 3.5 accum: 6.0f out: 6.0f
  REQUIRE(float_output[3] == 10.0f); // in: 4.5 accum: 10.f out: 10.f

  // float -> int should use plus<void> operator and float accumulator by default
  thrust::exclusive_scan(float_input.begin(), float_input.end(), int_output.begin());
  REQUIRE(int_output[0] == 0); // out: 0.0f  in: 1.5 accum: 1.5f
  REQUIRE(int_output[1] == 1); // out: 1.5f  in: 2.5 accum: 4.0f
  REQUIRE(int_output[2] == 4); // out: 4.0f  in: 3.5 accum: 7.5f
  REQUIRE(int_output[3] == 7); // out: 7.5f  in: 4.5 accum: 12.f

  // float -> int should use plus<> operator and float accumulator by default
  thrust::exclusive_scan(float_input.begin(), float_input.end(), int_output.begin(), (float) 5.5);
  REQUIRE(int_output[0] == 5); // out: 5.5f  in: 1.5 accum: 7.0f
  REQUIRE(int_output[1] == 7); // out: 7.0f  in: 2.5 accum: 9.5f
  REQUIRE(int_output[2] == 9); // out: 9.5f  in: 3.5 accum: 13.0f
  REQUIRE(int_output[3] == 13); // out: 13.f  in: 4.5 accum: 17.4f

  // int -> float should use using plus<> operator and int accumulator by default
  thrust::inclusive_scan(int_input.begin(), int_input.end(), float_output.begin());
  REQUIRE(float_output[0] == 1.f); // in: 1 accum: 1  out: 1
  REQUIRE(float_output[1] == 3.f); // in: 2 accum: 3  out: 3
  REQUIRE(float_output[2] == 6.f); // in: 3 accum: 6  out: 6
  REQUIRE(float_output[3] == 10.f); // in: 4 accum: 10 out: 10

  // int -> float + float init_value should use using plus<> operator and
  // float accumulator by default
  thrust::exclusive_scan(int_input.begin(), int_input.end(), float_output.begin(), (float) 5.5);
  REQUIRE(float_output[0] == 5.5f); // out: 5.5f  in: 1 accum: 6.5f
  REQUIRE(float_output[1] == 6.5f); // out: 6.0f  in: 2 accum: 8.5f
  REQUIRE(float_output[2] == 8.5f); // out: 8.0f  in: 3 accum: 11.5f
  REQUIRE(float_output[3] == 11.5f); // out: 11.f  in: 4 accum: 15.5f

  // float + int init_value should use float accumulator (https://wg21.link/P2322)
  thrust::inclusive_scan(float_input.begin(), float_input.end(), float_output.begin(), 0, ::cuda::std::plus<>{});
  REQUIRE(float_output[0] == 1.5f); // in: 1.5 accum: 1.5f out: 1.5f
  REQUIRE(float_output[1] == 4.0f); // in: 2.5 accum: 4.0f out: 4.0f
  REQUIRE(float_output[2] == 7.5f); // in: 3.5 accum: 7.5f out: 7.5f
  REQUIRE(float_output[3] == 12.0f); // in: 4.5 accum: 12.f out: 12.f
}
TEST_CASE("TestScanMixedTypesHost", "[scan]")
{
  test_scan_mixed_types<thrust::host_vector<int>, thrust::host_vector<float>>();
}
TEST_CASE("TestScanMixedTypesDevice", "[scan]")
{
  test_scan_mixed_types<thrust::device_vector<int>, thrust::device_vector<float>>();
}

template <typename T>
struct TestScanWithOperator
{
  void operator()(const size_t n)
  {
    thrust::host_vector<T> h_input   = unittest::random_integers<T>(n);
    thrust::device_vector<T> d_input = h_input;

    thrust::host_vector<T> h_output(n);
    thrust::device_vector<T> d_output(n);

    thrust::inclusive_scan(h_input.begin(), h_input.end(), h_output.begin(), cuda::maximum<T>{});
    thrust::inclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), cuda::maximum<T>{});
    REQUIRE(d_output == h_output);

    thrust::exclusive_scan(h_input.begin(), h_input.end(), h_output.begin(), T(13), cuda::maximum<T>{});
    thrust::exclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), T(13), cuda::maximum<T>{});
    REQUIRE(d_output == h_output);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestScanWithOperator, SignedIntegralTypes);

template <typename T>
struct TestScanWithOperatorToDiscardIterator
{
  void operator()(const size_t n)
  {
    thrust::host_vector<T> h_input   = unittest::random_integers<T>(n);
    thrust::device_vector<T> d_input = h_input;

    const thrust::discard_iterator<> reference(static_cast<std::ptrdiff_t>(n));

    thrust::discard_iterator<> h_result =
      thrust::inclusive_scan(h_input.begin(), h_input.end(), thrust::make_discard_iterator(), cuda::maximum<T>{});

    thrust::discard_iterator<> d_result =
      thrust::inclusive_scan(d_input.begin(), d_input.end(), thrust::make_discard_iterator(), cuda::maximum<T>{});

    REQUIRE((reference == h_result));
    REQUIRE((reference == d_result));

    h_result = thrust::exclusive_scan(
      h_input.begin(), h_input.end(), thrust::make_discard_iterator(), T(13), cuda::maximum<T>{});

    d_result = thrust::exclusive_scan(
      d_input.begin(), d_input.end(), thrust::make_discard_iterator(), T(13), cuda::maximum<T>{});

    REQUIRE((reference == h_result));
    REQUIRE((reference == d_result));
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestScanWithOperatorToDiscardIterator,
                                          unittest::type_list<unittest::int8_t, unittest::int16_t, unittest::int32_t>);

template <typename T>
struct TestScan
{
  void operator()(const size_t n)
  {
    thrust::host_vector<T> h_input   = unittest::random_integers<T>(n);
    thrust::device_vector<T> d_input = h_input;

    thrust::host_vector<T> h_output(n);
    thrust::device_vector<T> d_output(n);

    thrust::inclusive_scan(h_input.begin(), h_input.end(), h_output.begin());
    thrust::inclusive_scan(d_input.begin(), d_input.end(), d_output.begin());
    REQUIRE(d_output == h_output);

    thrust::exclusive_scan(h_input.begin(), h_input.end(), h_output.begin());
    thrust::exclusive_scan(d_input.begin(), d_input.end(), d_output.begin());
    REQUIRE(d_output == h_output);

    thrust::exclusive_scan(h_input.begin(), h_input.end(), h_output.begin(), (T) 11);
    thrust::exclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), (T) 11);
    REQUIRE(d_output == h_output);

    // in-place scans
    h_output = h_input;
    d_output = d_input;
    thrust::inclusive_scan(h_output.begin(), h_output.end(), h_output.begin());
    thrust::inclusive_scan(d_output.begin(), d_output.end(), d_output.begin());
    REQUIRE(d_output == h_output);

    h_output = h_input;
    d_output = d_input;
    thrust::exclusive_scan(h_output.begin(), h_output.end(), h_output.begin());
    thrust::exclusive_scan(d_output.begin(), d_output.end(), d_output.begin());
    REQUIRE(d_output == h_output);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestScan, IntegralTypes);

template <typename T>
struct TestScanToDiscardIterator
{
  void operator()(const size_t n)
  {
    thrust::host_vector<T> h_input   = unittest::random_integers<T>(n);
    thrust::device_vector<T> d_input = h_input;

    thrust::discard_iterator<> h_result =
      thrust::inclusive_scan(h_input.begin(), h_input.end(), thrust::make_discard_iterator());

    thrust::discard_iterator<> d_result =
      thrust::inclusive_scan(d_input.begin(), d_input.end(), thrust::make_discard_iterator());

    const thrust::discard_iterator<> reference(static_cast<std::ptrdiff_t>(n));

    REQUIRE((reference == h_result));
    REQUIRE((reference == d_result));

    h_result = thrust::exclusive_scan(h_input.begin(), h_input.end(), thrust::make_discard_iterator(), (T) 11);

    d_result = thrust::exclusive_scan(d_input.begin(), d_input.end(), thrust::make_discard_iterator(), (T) 11);

    REQUIRE((reference == h_result));
    REQUIRE((reference == d_result));
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestScanToDiscardIterator,
                                          unittest::type_list<unittest::int8_t, unittest::int16_t, unittest::int32_t>);

void test_scan_mixed_types()
{
  const unsigned int n = 113;

  thrust::host_vector<unsigned int> h_input = unittest::random_integers<unsigned int>(n);
  for (size_t i = 0; i < n; i++)
  {
    h_input[i] %= 10;
  }
  thrust::device_vector<unsigned int> d_input = h_input;

  thrust::host_vector<float> h_float_output(n);
  thrust::device_vector<float> d_float_output(n);
  thrust::host_vector<int> h_int_output(n);
  thrust::device_vector<int> d_int_output(n);

  // mixed input/output types
  thrust::inclusive_scan(h_input.begin(), h_input.end(), h_float_output.begin());
  thrust::inclusive_scan(d_input.begin(), d_input.end(), d_float_output.begin());
  REQUIRE(d_float_output == h_float_output);

  thrust::exclusive_scan(h_input.begin(), h_input.end(), h_float_output.begin(), (float) 3.5);
  thrust::exclusive_scan(d_input.begin(), d_input.end(), d_float_output.begin(), (float) 3.5);
  REQUIRE(d_float_output == h_float_output);

  thrust::exclusive_scan(h_input.begin(), h_input.end(), h_float_output.begin(), 3);
  thrust::exclusive_scan(d_input.begin(), d_input.end(), d_float_output.begin(), 3);
  REQUIRE(d_float_output == h_float_output);

  thrust::exclusive_scan(h_input.begin(), h_input.end(), h_int_output.begin(), 3);
  thrust::exclusive_scan(d_input.begin(), d_input.end(), d_int_output.begin(), 3);
  REQUIRE(d_int_output == h_int_output);

  thrust::exclusive_scan(h_input.begin(), h_input.end(), h_int_output.begin(), (float) 3.5);
  thrust::exclusive_scan(d_input.begin(), d_input.end(), d_int_output.begin(), (float) 3.5);
  REQUIRE(d_int_output == h_int_output);
}
TEST_CASE("test_scan_mixed_types", "[scan]")
{
  test_scan_mixed_types();
}

template <typename T, unsigned int N>
void test_scan_with_large_types()
{
  const size_t n = (1024 * 1024) / sizeof(FixedVector<T, N>);

  thrust::host_vector<FixedVector<T, N>> h_input(n);
  thrust::host_vector<FixedVector<T, N>> h_output(n);

  for (size_t i = 0; i < h_input.size(); i++)
  {
    h_input[i] = FixedVector<T, N>(static_cast<T>(i));
  }

  thrust::device_vector<FixedVector<T, N>> d_input = h_input;
  thrust::device_vector<FixedVector<T, N>> d_output(n);

  thrust::inclusive_scan(h_input.begin(), h_input.end(), h_output.begin());
  thrust::inclusive_scan(d_input.begin(), d_input.end(), d_output.begin());

  REQUIRE((h_output == d_output));

  thrust::exclusive_scan(h_input.begin(), h_input.end(), h_output.begin(), FixedVector<T, N>(0));
  thrust::exclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), FixedVector<T, N>(0));

  REQUIRE((h_output == d_output));
}

TEST_CASE("TestScanWithLargeTypes", "[scan]")
{
  test_scan_with_large_types<int, 1>();

#ifndef __QNX__
  test_scan_with_large_types<int, 8>();
  test_scan_with_large_types<int, 64>();
#endif
}

template <typename T>
struct plus_mod3
{
  T* table;

  plus_mod3(T* table)
      : table(table)
  {}

  _CCCL_HOST_DEVICE T operator()(T a, T b)
  {
    return table[(int) (a + b)];
  }
};

template <typename Vector>
void test_inclusive_scan_with_indirection()
{
  // add numbers modulo 3 with external lookup table
  using T = typename Vector::value_type;

  Vector data{0, 1, 2, 1, 2, 0, 1};
  Vector table{0, 1, 2, 0, 1, 2};
  thrust::inclusive_scan(data.begin(), data.end(), data.begin(), plus_mod3<T>(thrust::raw_pointer_cast(&table[0])));

  REQUIRE(data == (Vector{0, 1, 0, 1, 0, 0, 1}));
}
DECLARE_INTEGRAL_VECTOR_UNITTEST(test_inclusive_scan_with_indirection);

template <typename T>
struct const_ref_plus_mod3
{
  T* table;

  const_ref_plus_mod3(T* table)
      : table(table)
  {}

  _CCCL_HOST_DEVICE const T& operator()(T a, T b)
  {
    return table[(int) (a + b)];
  }
};

template <typename Vector>
void test_inclusive_scan_with_const_accumulator()
{
  // add numbers modulo 3 with external lookup table
  using T = typename Vector::value_type;

  Vector data{0, 1, 2, 1, 2, 0, 1};
  Vector table{0, 1, 2, 0, 1, 2};
  thrust::inclusive_scan(
    data.begin(), data.end(), data.begin(), const_ref_plus_mod3<T>(thrust::raw_pointer_cast(&table[0])));

  REQUIRE(data == (Vector{0, 1, 0, 1, 0, 0, 1}));
}
DECLARE_INTEGRAL_VECTOR_UNITTEST(test_inclusive_scan_with_const_accumulator);

struct only_set_when_expected_it
{
  long long expected;
  bool* flag;

  _CCCL_HOST_DEVICE only_set_when_expected_it operator++() const
  {
    return *this;
  }

  _CCCL_HOST_DEVICE only_set_when_expected_it operator++(int) const
  {
    return *this;
  }

  _CCCL_HOST_DEVICE only_set_when_expected_it operator*() const
  {
    return *this;
  }

  template <typename Difference>
  _CCCL_HOST_DEVICE only_set_when_expected_it operator+(Difference) const
  {
    return *this;
  }

  template <typename Index>
  _CCCL_HOST_DEVICE only_set_when_expected_it operator[](Index) const
  {
    return *this;
  }

  // Write-only test proxy: assignment records that the expected value was written.
  // There is no meaningful object to return.
  // NOLINTNEXTLINE(misc-unconventional-assign-operator)
  _CCCL_DEVICE void operator=(long long value) const
  {
    if (value == expected)
    {
      *flag = true;
    }
  }
};

namespace std
{
template <>
struct iterator_traits<only_set_when_expected_it>
{
  using value_type      = long long;
  using reference       = only_set_when_expected_it;
  using difference_type = ::cuda::std::ptrdiff_t;
};
} // namespace std

_CCCL_BEGIN_NAMESPACE_CUDA_STD
template <>
struct iterator_traits<only_set_when_expected_it>
{
  using value_type        = long long;
  using reference         = only_set_when_expected_it;
  using iterator_category = thrust::random_access_device_iterator_tag;
  using difference_type   = ::cuda::std::ptrdiff_t;
};
_CCCL_END_NAMESPACE_CUDA_STD

void test_inclusive_scan_with_big_indexes_helper(int magnitude)
{
  const cuda::constant_iterator<long long> begin(1);
  const cuda::constant_iterator<long long> end = begin + (1ll << magnitude);
  REQUIRE(::cuda::std::distance(begin, end) == (1ll << magnitude));

  thrust::device_ptr<bool> has_executed = thrust::device_malloc<bool>(1); // NOLINT(misc-const-correctness)
  *has_executed                         = false;

  const only_set_when_expected_it out = {(1ll << magnitude), thrust::raw_pointer_cast(has_executed)};

  thrust::inclusive_scan(thrust::device, begin, end, out);

  const bool has_executed_h = *has_executed;
  thrust::device_free(has_executed);

  REQUIRE(has_executed_h);
}

TEST_CASE("TestInclusiveScanWithBigIndexes", "[scan]")
{
  test_inclusive_scan_with_big_indexes_helper(30);
  test_inclusive_scan_with_big_indexes_helper(31);
#ifndef THRUST_FORCE_32_BIT_OFFSET_TYPE
  test_inclusive_scan_with_big_indexes_helper(32);
  test_inclusive_scan_with_big_indexes_helper(33);
#endif
}

void test_exclusive_scan_with_big_indexes_helper(int magnitude)
{
  const cuda::constant_iterator<long long> begin(1);
  const cuda::constant_iterator<long long> end = begin + (1ll << magnitude);
  REQUIRE(::cuda::std::distance(begin, end) == (1ll << magnitude));

  thrust::device_ptr<bool> has_executed = thrust::device_malloc<bool>(1); // NOLINT(misc-const-correctness)
  *has_executed                         = false;

  const only_set_when_expected_it out = {(1ll << magnitude) - 1, thrust::raw_pointer_cast(has_executed)};

  thrust::exclusive_scan(thrust::device, begin, end, out, 0ll);

  const bool has_executed_h = *has_executed;
  thrust::device_free(has_executed);

  REQUIRE(has_executed_h);
}

TEST_CASE("TestExclusiveScanWithBigIndexes", "[scan]")
{
  test_exclusive_scan_with_big_indexes_helper(30);
  test_exclusive_scan_with_big_indexes_helper(31);
#ifndef THRUST_FORCE_32_BIT_OFFSET_TYPE
  test_exclusive_scan_with_big_indexes_helper(32);
  test_exclusive_scan_with_big_indexes_helper(33);
#endif
}

struct Int
{
  int i{};
  _CCCL_HOST_DEVICE explicit Int(int num)
      : i(num)
  {}

  // TODO(bgruber): I think we should not need this constructors, but CUB fails to compile without it
  Int() = default;

  _CCCL_HOST_DEVICE friend Int operator+(Int const& a, Int const& b)
  {
    return Int{a.i + b.i};
  }

  _CCCL_HOST_DEVICE friend bool operator==(Int const& a, Int const& b)
  {
    return a.i == b.i;
  }

  friend std::ostream& operator<<(std::ostream& os, Int const& a)
  {
    return os << "Int{" << a.i << "}";
  }
};

TEST_CASE("TestScanWithUserDefinedTypeAndInit", "[scan]")
{
  {
    thrust::device_vector<Int> vec(5, Int{1});
    thrust::exclusive_scan(thrust::device, vec.cbegin(), vec.cend(), vec.begin(), Int{100}, ::cuda::std::plus<Int>());
    REQUIRE(vec == (thrust::device_vector<Int>{Int{100}, Int{101}, Int{102}, Int{103}, Int{104}}));
  }
  {
    thrust::device_vector<Int> vec(5, Int{1});
    thrust::inclusive_scan(thrust::device, vec.cbegin(), vec.cend(), vec.begin(), Int{100}, ::cuda::std::plus<Int>());
    REQUIRE(vec == (thrust::device_vector<Int>{Int{101}, Int{102}, Int{103}, Int{104}, Int{105}}));
  }
}

// Represents a permutation as a tuple of integers, see also: https://en.wikipedia.org/wiki/Permutation
// We need a distinct type (instead of an alias) for operator<< to be found via ADL
struct permutation_t : ::cuda::std::array<int, 5>
{
  permutation_t() = default;

  constexpr _CCCL_HOST_DEVICE permutation_t(int a, int b, int c, int d, int e)
      : ::cuda::std::array<int, 5>{a, b, c, d, e}
  {}

  friend std::ostream& operator<<(std::ostream& os, const permutation_t& p)
  {
    os << '{';
    for (std::size_t i = 0; i < p.size(); i++)
    {
      if (i > 0)
      {
        os << ", ";
      }
      os << p[i];
    }
    return os << '}';
  }
};

// Composes two permutations. This operation is associative, but not commutative.
struct composition_op_t
{
  _CCCL_HOST_DEVICE permutation_t operator()(permutation_t lhs, permutation_t rhs) const
  {
    permutation_t result;
    for (std::size_t i = 0; i < lhs.size(); i++)
    {
      const int sub = lhs[i];
      _CCCL_ASSERT(sub >= 0 && sub < 5, "Permutation index out of range. Reading invalid data?");
      result[i] = rhs[sub];
    }
    return result;
  }
};

TEST_CASE("TestInclusiveScanWithNonCommutativeOp", "[scan]")
{
  const thrust::device_vector<permutation_t> input = {
    {3, 2, 0, 1, 4},
    {2, 4, 0, 1, 3},
    {3, 2, 1, 4, 0},
    {4, 3, 1, 0, 2},
    {0, 3, 2, 4, 1},
    {3, 2, 1, 0, 4},
    {3, 4, 1, 2, 0},
    {4, 2, 1, 0, 3},
    {4, 0, 1, 3, 2},
    {0, 2, 3, 1, 4}};
  thrust::device_vector<permutation_t> output(10);
  constexpr auto identity = permutation_t{0, 1, 2, 3, 4};

  thrust::inclusive_scan(input.begin(), input.end(), output.begin(), composition_op_t{});
  REQUIRE(
    output
    == (thrust::device_vector<permutation_t>{
      {3, 2, 0, 1, 4},
      {1, 0, 2, 4, 3},
      {2, 3, 1, 0, 4},
      {1, 0, 3, 4, 2},
      {3, 0, 4, 1, 2},
      {0, 3, 4, 2, 1},
      {3, 2, 0, 1, 4},
      {0, 1, 4, 2, 3},
      {4, 0, 2, 1, 3},
      {4, 0, 3, 2, 1}}));

  thrust::exclusive_scan(input.begin(), input.end(), output.begin(), identity, composition_op_t{});
  REQUIRE(
    output
    == (thrust::device_vector<permutation_t>{
      {0, 1, 2, 3, 4},
      {3, 2, 0, 1, 4},
      {1, 0, 2, 4, 3},
      {2, 3, 1, 0, 4},
      {1, 0, 3, 4, 2},
      {3, 0, 4, 1, 2},
      {0, 3, 4, 2, 1},
      {3, 2, 0, 1, 4},
      {0, 1, 4, 2, 3},
      {4, 0, 2, 1, 3}}));
}

struct checking_identity
{
  static constexpr unsigned sentinel = 0x12345678;

  _CCCL_HOST_DEVICE unsigned operator()([[maybe_unused]] unsigned a, [[maybe_unused]] unsigned b) const
  {
    _CCCL_ASSERT(a == sentinel, "Unexpected value in scan operator. Reading invalid data?");
    _CCCL_ASSERT(b == sentinel, "Unexpected value in scan operator. Reading invalid data?");
    return sentinel;
  }
};

TEST_CASE("TestInclusiveScanForInvalidValues", "[scan]")
{
  using value_t = unsigned;

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
  // for the CUDA backend, only the lookahead implementation does not call the scan operator on out-of-bounds data
  cuda::compute_capability cc;
  REQUIRE(cub::detail::ptx_compute_cap(cc) == cudaSuccess);
  using policy_selector_t = cub::detail::scan::
    policy_selector_from_types<const value_t*, value_t*, value_t, unsigned long long, checking_identity>;
  if (policy_selector_t{}(cc).algorithm == cub::ScanAlgorithm::lookahead)
#endif // THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
  {
    for (const int n : {1, 100, 10'000})
    {
      const thrust::device_vector<value_t> input(n, checking_identity::sentinel);
      thrust::device_vector<value_t> output(n, thrust::no_init);

      thrust::inclusive_scan(input.begin(), input.end(), output.begin(), checking_identity{});
      REQUIRE(input == output);

      thrust::exclusive_scan(
        input.begin(), input.end(), output.begin(), checking_identity::sentinel, checking_identity{});
      REQUIRE(input == output);
    }
  }
}

// Adapted from issue: https://github.com/NVIDIA/cccl/issues/6317
TEST_CASE("TestScanBug6317", "[scan]")
{
  using T     = unsigned int;
  const int n = 1729;
  {
    thrust::device_vector<T> s = unittest::random_integers<T>(n);
    thrust::device_vector<T> d(n);
    const auto r = thrust::inclusive_scan(s.cbegin(), s.cend(), d.begin(), ::cuda::std::multiplies<>{});
    REQUIRE(d.end() == r);
    std::partial_sum(s.cbegin(), s.cend(), s.begin(), std::multiplies<>{});
    REQUIRE(s == d);
  }
  {
    thrust::device_vector<T> s = unittest::random_integers<T>(n);
    thrust::device_vector<T> d(n);
    const auto r = thrust::exclusive_scan(s.cbegin(), s.cend(), d.begin(), 42, ::cuda::std::multiplies<>{});
    REQUIRE(d.end() == r);
    thrust::exclusive_scan(s.cbegin(), s.cend(), s.begin(), 42, ::cuda::std::multiplies<>{});
    REQUIRE(s == d);
  }
}

// Test edge cases for parallel scan with non-additive operations
TEST_CASE("TestScanEdgeCases", "[scan]")
{
  // Test 1: Large array with inclusive_scan, multiplies, and init
  // Tests Step 1 fix with many threads
  {
    const int n = 10000;
    thrust::device_vector<int> d_input(n);
    using thrust::placeholders::_1;
    thrust::tabulate(d_input.begin(), d_input.end(), (_1 % 5) + 1);

    thrust::device_vector<int> d_output(n);
    auto r = thrust::inclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), 2, ::cuda::std::multiplies<>{});
    REQUIRE(d_output.end() == r);

    // Verify with host scan
    thrust::host_vector<int> h_input = d_input;
    thrust::host_vector<int> h_output(n);
    thrust::inclusive_scan(h_input.begin(), h_input.end(), h_output.begin(), 2, ::cuda::std::multiplies<>{});

    REQUIRE(d_output == h_output);
  }

  // Test 2: Boundary exactly at parallel_scan_threshold (1024)
  {
    const int n = 1024;
    thrust::device_vector<int> d_input(n);
    using thrust::placeholders::_1;
    thrust::tabulate(d_input.begin(), d_input.end(), _1 + 1);

    thrust::device_vector<int> d_output(n);
    auto r = thrust::inclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), 10, ::cuda::std::multiplies<>{});
    REQUIRE(d_output.end() == r);

    thrust::host_vector<int> h_input = d_input;
    thrust::host_vector<int> h_output(n);
    thrust::inclusive_scan(h_input.begin(), h_input.end(), h_output.begin(), 10, ::cuda::std::multiplies<>{});

    REQUIRE(d_output == h_output);
  }

  // Test 3: Below threshold (1023) should use serial path
  {
    const int n = 1023;
    thrust::device_vector<int> d_input(n);
    using thrust::placeholders::_1;
    thrust::tabulate(d_input.begin(), d_input.end(), (_1 % 3) + 1);

    thrust::device_vector<int> d_output(n);
    auto r = thrust::inclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), 5, ::cuda::std::multiplies<>{});
    REQUIRE(d_output.end() == r);

    thrust::host_vector<int> h_input = d_input;
    thrust::host_vector<int> h_output(n);
    thrust::inclusive_scan(h_input.begin(), h_input.end(), h_output.begin(), 5, ::cuda::std::multiplies<>{});

    REQUIRE(d_output == h_output);
  }

  // Test 4: Very small array (edge case for block distribution)
  {
    thrust::device_vector<int> d_input = {3, 7};
    thrust::device_vector<int> d_output(2);

    auto r = thrust::inclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), 2, ::cuda::std::multiplies<>{});
    REQUIRE(d_output.end() == r);

    const thrust::device_vector<int> expected = {6, 42};
    REQUIRE(d_output == expected);
  }

  // Test 5: exclusive_scan with large array and multiplies
  {
    const int n = 10000;
    thrust::device_vector<int> d_input(n);
    using thrust::placeholders::_1;
    thrust::tabulate(d_input.begin(), d_input.end(), (_1 % 3) + 1);

    thrust::device_vector<int> d_output(n);
    auto r = thrust::exclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), 5, ::cuda::std::multiplies<>{});
    REQUIRE(d_output.end() == r);

    thrust::host_vector<int> h_input = d_input;
    thrust::host_vector<int> h_output(n);
    thrust::exclusive_scan(h_input.begin(), h_input.end(), h_output.begin(), 5, ::cuda::std::multiplies<>{});

    REQUIRE(d_output == h_output);
  }

  // Test 6: exclusive_scan at boundary (1024 elements)
  {
    const int n = 1024;
    thrust::device_vector<int> d_input(n);
    using thrust::placeholders::_1;
    thrust::tabulate(d_input.begin(), d_input.end(), (_1 % 5) + 1);

    thrust::device_vector<int> d_output(n);
    auto r = thrust::exclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), 3, ::cuda::std::multiplies<>{});
    REQUIRE(d_output.end() == r);

    thrust::host_vector<int> h_input = d_input;
    thrust::host_vector<int> h_output(n);
    thrust::exclusive_scan(h_input.begin(), h_input.end(), h_output.begin(), 3, ::cuda::std::multiplies<>{});

    REQUIRE(d_output == h_output);
  }

  // Test 7: exclusive_scan with very small array
  {
    thrust::device_vector<int> d_input = {2, 4};
    thrust::device_vector<int> d_output(2);

    auto r = thrust::exclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), 3, ::cuda::std::multiplies<>{});
    REQUIRE(d_output.end() == r);

    const thrust::device_vector<int> expected = {3, 6};
    REQUIRE(d_output == expected);
  }

  // Test 8: inclusive_scan with large array and an init of a different type than the input
  {
    const int n = 10000;
    thrust::device_vector<float> d_input(n, 0.5f);
    thrust::device_vector<float> d_output(n);

    auto r = thrust::inclusive_scan(d_input.begin(), d_input.end(), d_output.begin(), 0, ::cuda::std::plus<>{});
    REQUIRE(d_output.end() == r);

    thrust::host_vector<float> expected(n);
    using thrust::placeholders::_1;
    thrust::tabulate(expected.begin(), expected.end(), (_1 + 1) * 0.5f);
    REQUIRE(d_output == expected);
  }
}
