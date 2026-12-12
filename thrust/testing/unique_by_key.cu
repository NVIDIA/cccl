#include <thrust/detail/config.h>

#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/discard_iterator.h>
#include <thrust/iterator/retag.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <thrust/unique.h>

#include <cuda/std/cstddef>
#include <cuda/std/iterator>
#include <cuda/std/utility>

#include <cstddef>
#include <cstdint>

#include <unittest/unittest.h>

template <typename ValueT>
struct index_to_value_t
{
  template <typename IndexT>
  _CCCL_HOST_DEVICE _CCCL_FORCEINLINE ValueT operator()(IndexT index)
  {
    if (static_cast<std::uint64_t>(index) == 4300000000ULL)
    {
      return static_cast<ValueT>(1);
    }

    return static_cast<ValueT>(0);
  }
};

template <typename ForwardIterator1, typename ForwardIterator2>
cuda::std::pair<ForwardIterator1, ForwardIterator2>
unique_by_key(my_system& system, ForwardIterator1 keys_first, ForwardIterator1, ForwardIterator2 values_first)
{
  system.validate_dispatch();
  return cuda::std::make_pair(keys_first, values_first);
}

TEST_CASE("TestUniqueByKeyDispatchExplicit", "[unique_by_key]")
{
  thrust::device_vector<int> vec(1);

  my_system sys(0); // NOLINT(misc-const-correctness)
  thrust::unique_by_key(sys, vec.begin(), vec.begin(), vec.begin());

  REQUIRE(sys.is_valid());
}

template <typename ForwardIterator1, typename ForwardIterator2>
cuda::std::pair<ForwardIterator1, ForwardIterator2>
unique_by_key(my_tag, ForwardIterator1 keys_first, ForwardIterator1, ForwardIterator2 values_first)
{
  *keys_first = 13;
  return cuda::std::make_pair(keys_first, values_first);
}

TEST_CASE("TestUniqueByKeyDispatchImplicit", "[unique_by_key]")
{
  thrust::device_vector<int> vec(1);

  thrust::unique_by_key(
    thrust::retag<my_tag>(vec.begin()), thrust::retag<my_tag>(vec.begin()), thrust::retag<my_tag>(vec.begin()));

  REQUIRE(13 == vec.front());
}

template <typename InputIterator1, typename InputIterator2, typename OutputIterator1, typename OutputIterator2>
cuda::std::pair<OutputIterator1, OutputIterator2> unique_by_key_copy(
  my_system& system,
  InputIterator1,
  InputIterator1,
  InputIterator2,
  OutputIterator1 keys_output,
  OutputIterator2 values_output)
{
  system.validate_dispatch();
  return cuda::std::make_pair(keys_output, values_output);
}

TEST_CASE("TestUniqueByKeyCopyDispatchExplicit", "[unique_by_key]")
{
  thrust::device_vector<int> vec(1);

  my_system sys(0); // NOLINT(misc-const-correctness)
  thrust::unique_by_key_copy(sys, vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin());

  REQUIRE(sys.is_valid());
}

template <typename InputIterator1, typename InputIterator2, typename OutputIterator1, typename OutputIterator2>
cuda::std::pair<OutputIterator1, OutputIterator2> unique_by_key_copy(
  my_tag, InputIterator1, InputIterator1, InputIterator2, OutputIterator1 keys_output, OutputIterator2 values_output)
{
  *keys_output = 13;
  return cuda::std::make_pair(keys_output, values_output);
}

TEST_CASE("TestUniqueByKeyCopyDispatchImplicit", "[unique_by_key]")
{
  thrust::device_vector<int> vec(1);

  thrust::unique_by_key_copy(
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()));

  REQUIRE(13 == vec.front());
}

template <typename T>
struct is_equal_div_10_unique
{
  _CCCL_HOST_DEVICE bool operator()(const T x, const T& y) const
  {
    return ((int) x / 10) == ((int) y / 10);
  }
};

template <typename Vector>
void initialize_keys(Vector& keys)
{
  keys.resize(9);
  keys = {11, 11, 21, 20, 21, 21, 21, 37, 37};
}

template <typename Vector>
void initialize_values(Vector& values)
{
  values.resize(9);
  values = {0, 1, 2, 3, 4, 5, 6, 7, 8};
}

template <typename Vector>
void test_unique_by_key_simple()
{
  using T = typename Vector::value_type;

  Vector keys;
  Vector values;

  typename cuda::std::pair<typename Vector::iterator, typename Vector::iterator> new_last;

  // basic test
  initialize_keys(keys);
  initialize_values(values);

  new_last = thrust::unique_by_key(keys.begin(), keys.end(), values.begin());

  REQUIRE(new_last.first - keys.begin() == 5);
  REQUIRE(new_last.second - values.begin() == 5);
  keys.resize(5);
  values.resize(5);
  Vector keys_ref{11, 21, 20, 21, 37};
  REQUIRE(keys == keys_ref);

  Vector values_ref{0, 2, 3, 4, 7};
  REQUIRE(values == values_ref);

  // test BinaryPredicate
  initialize_keys(keys);
  initialize_values(values);

  new_last = thrust::unique_by_key(keys.begin(), keys.end(), values.begin(), is_equal_div_10_unique<T>());

  REQUIRE(new_last.first - keys.begin() == 3);
  REQUIRE(new_last.second - values.begin() == 3);
  keys_ref.resize(3);
  keys.resize(3);
  keys_ref = {11, 21, 37};
  REQUIRE(keys == keys_ref);

  values.resize(3);
  values_ref.resize(3);
  values_ref = {0, 2, 7};
  REQUIRE(values == values_ref);
}
DECLARE_INTEGRAL_VECTOR_UNITTEST(test_unique_by_key_simple);

template <typename Vector>
void test_unique_copy_by_key_simple()
{
  using T = typename Vector::value_type;

  Vector keys;
  Vector values;

  typename cuda::std::pair<typename Vector::iterator, typename Vector::iterator> new_last;

  // basic test
  initialize_keys(keys);
  initialize_values(values);

  Vector output_keys(keys.size());
  Vector output_values(values.size());

  new_last =
    thrust::unique_by_key_copy(keys.begin(), keys.end(), values.begin(), output_keys.begin(), output_values.begin());

  REQUIRE(new_last.first - output_keys.begin() == 5);
  REQUIRE(new_last.second - output_values.begin() == 5);
  output_keys.resize(5);
  output_values.resize(5);
  Vector keys_ref{11, 21, 20, 21, 37};
  REQUIRE(output_keys == keys_ref);

  Vector values_ref{0, 2, 3, 4, 7};
  REQUIRE(output_values == values_ref);

  // test BinaryPredicate
  initialize_keys(keys);
  initialize_values(values);

  new_last = thrust::unique_by_key_copy(
    keys.begin(), keys.end(), values.begin(), output_keys.begin(), output_values.begin(), is_equal_div_10_unique<T>());

  REQUIRE(new_last.first - output_keys.begin() == 3);
  REQUIRE(new_last.second - output_values.begin() == 3);
  output_keys.resize(3);
  output_values.resize(3);
  keys_ref = {11, 21, 37};
  REQUIRE(output_keys == keys_ref);

  values_ref.resize(3);
  values_ref = {0, 2, 7};
  REQUIRE(output_values == values_ref);
}
DECLARE_INTEGRAL_VECTOR_UNITTEST(test_unique_copy_by_key_simple);

template <typename K>
struct TestUniqueByKey
{
  void operator()(const size_t n)
  {
    using V = unsigned int; // ValueType

    thrust::host_vector<K> h_keys   = unittest::random_integers<bool>(n);
    thrust::host_vector<V> h_vals   = unittest::random_integers<V>(n);
    thrust::device_vector<K> d_keys = h_keys;
    thrust::device_vector<V> d_vals = h_vals;

    using HostKeyIterator   = typename thrust::host_vector<K>::iterator;
    using HostValIterator   = thrust::host_vector<V>::iterator;
    using DeviceKeyIterator = typename thrust::device_vector<K>::iterator;
    using DeviceValIterator = thrust::device_vector<V>::iterator;

    using HostIteratorPair   = typename cuda::std::pair<HostKeyIterator, HostValIterator>;
    using DeviceIteratorPair = typename cuda::std::pair<DeviceKeyIterator, DeviceValIterator>;

    const HostIteratorPair h_last   = thrust::unique_by_key(h_keys.begin(), h_keys.end(), h_vals.begin());
    const DeviceIteratorPair d_last = thrust::unique_by_key(d_keys.begin(), d_keys.end(), d_vals.begin());

    REQUIRE(h_last.first - h_keys.begin() == d_last.first - d_keys.begin());
    REQUIRE(h_last.second - h_vals.begin() == d_last.second - d_vals.begin());

    const size_t N = h_last.first - h_keys.begin();

    h_keys.resize(N);
    h_vals.resize(N);
    d_keys.resize(N);
    d_vals.resize(N);

    REQUIRE(h_keys == d_keys);
    REQUIRE(h_vals == d_vals);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestUniqueByKey, IntegralTypes);

template <typename K>
struct TestUniqueCopyByKey
{
  void operator()(const size_t n)
  {
    using V = unsigned int; // ValueType

    thrust::host_vector<K> h_keys   = unittest::random_integers<bool>(n);
    thrust::host_vector<V> h_vals   = unittest::random_integers<V>(n);
    thrust::device_vector<K> d_keys = h_keys;
    thrust::device_vector<V> d_vals = h_vals;

    thrust::host_vector<K> h_keys_output(n);
    thrust::host_vector<V> h_vals_output(n);
    thrust::device_vector<K> d_keys_output(n);
    thrust::device_vector<V> d_vals_output(n);

    using HostKeyIterator   = typename thrust::host_vector<K>::iterator;
    using HostValIterator   = thrust::host_vector<V>::iterator;
    using DeviceKeyIterator = typename thrust::device_vector<K>::iterator;
    using DeviceValIterator = thrust::device_vector<V>::iterator;

    using HostIteratorPair   = typename cuda::std::pair<HostKeyIterator, HostValIterator>;
    using DeviceIteratorPair = typename cuda::std::pair<DeviceKeyIterator, DeviceValIterator>;

    const HostIteratorPair h_last = thrust::unique_by_key_copy(
      h_keys.begin(), h_keys.end(), h_vals.begin(), h_keys_output.begin(), h_vals_output.begin());
    const DeviceIteratorPair d_last = thrust::unique_by_key_copy(
      d_keys.begin(), d_keys.end(), d_vals.begin(), d_keys_output.begin(), d_vals_output.begin());

    REQUIRE(h_last.first - h_keys_output.begin() == d_last.first - d_keys_output.begin());
    REQUIRE(h_last.second - h_vals_output.begin() == d_last.second - d_vals_output.begin());

    const size_t N = h_last.first - h_keys_output.begin();

    h_keys_output.resize(N);
    h_vals_output.resize(N);
    d_keys_output.resize(N);
    d_vals_output.resize(N);

    REQUIRE(h_keys_output == d_keys_output);
    REQUIRE(h_vals_output == d_vals_output);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestUniqueCopyByKey, IntegralTypes);

template <typename K>
struct TestUniqueCopyByKeyToDiscardIterator
{
  void operator()(const size_t n)
  {
    using V = unsigned int; // ValueType

    thrust::host_vector<K> h_keys   = unittest::random_integers<bool>(n);
    thrust::host_vector<V> h_vals   = unittest::random_integers<V>(n);
    thrust::device_vector<K> d_keys = h_keys;
    thrust::device_vector<V> d_vals = h_vals;

    thrust::host_vector<V> h_vals_output(n);
    thrust::device_vector<V> d_vals_output(n);

    thrust::host_vector<K> h_keys_output(n);
    thrust::device_vector<K> d_keys_output(n);

    thrust::host_vector<K> h_unique_keys = h_keys;
    h_unique_keys.erase(thrust::unique(h_unique_keys.begin(), h_unique_keys.end()), h_unique_keys.end());

    const size_t num_unique_keys = h_unique_keys.size();

    // mask both outputs
    const cuda::std::pair<thrust::discard_iterator<>, thrust::discard_iterator<>> h_result1 =
      thrust::unique_by_key_copy(
        h_keys.begin(), h_keys.end(), h_vals.begin(), thrust::make_discard_iterator(), thrust::make_discard_iterator());

    const cuda::std::pair<thrust::discard_iterator<>, thrust::discard_iterator<>> d_result1 =
      thrust::unique_by_key_copy(
        d_keys.begin(), d_keys.end(), d_vals.begin(), thrust::make_discard_iterator(), thrust::make_discard_iterator());

    const cuda::std::pair<thrust::discard_iterator<>, thrust::discard_iterator<>> reference1 = cuda::std::make_pair(
      thrust::make_discard_iterator(static_cast<::cuda::std::ptrdiff_t>(num_unique_keys)),
      thrust::make_discard_iterator(static_cast<::cuda::std::ptrdiff_t>(num_unique_keys)));

    REQUIRE(reference1 == h_result1);
    REQUIRE(reference1 == d_result1);

    // mask values output
    const cuda::std::pair<typename thrust::host_vector<K>::iterator, thrust::discard_iterator<>> h_result2 =
      thrust::unique_by_key_copy(
        h_keys.begin(), h_keys.end(), h_vals.begin(), h_keys_output.begin(), thrust::make_discard_iterator());

    const cuda::std::pair<typename thrust::device_vector<K>::iterator, thrust::discard_iterator<>> d_result2 =
      thrust::unique_by_key_copy(
        d_keys.begin(), d_keys.end(), d_vals.begin(), d_keys_output.begin(), thrust::make_discard_iterator());

    const cuda::std::pair<typename thrust::host_vector<K>::iterator, thrust::discard_iterator<>> h_reference2 =
      cuda::std::make_pair(h_keys_output.begin() + static_cast<std::ptrdiff_t>(num_unique_keys),
                           thrust::make_discard_iterator(static_cast<::cuda::std::ptrdiff_t>(num_unique_keys)));

    const cuda::std::pair<typename thrust::device_vector<K>::iterator, thrust::discard_iterator<>> d_reference2 =
      cuda::std::make_pair(d_keys_output.begin() + static_cast<std::ptrdiff_t>(num_unique_keys),
                           thrust::make_discard_iterator(static_cast<::cuda::std::ptrdiff_t>(num_unique_keys)));

    REQUIRE(h_keys_output == d_keys_output);
    REQUIRE(h_reference2 == h_result2);
    REQUIRE(d_reference2 == d_result2);

    // mask keys output
    const cuda::std::pair<thrust::discard_iterator<>, thrust::host_vector<V>::iterator> h_result3 =
      thrust::unique_by_key_copy(
        h_keys.begin(), h_keys.end(), h_vals.begin(), thrust::make_discard_iterator(), h_vals_output.begin());

    const cuda::std::pair<thrust::discard_iterator<>, thrust::device_vector<V>::iterator> d_result3 =
      thrust::unique_by_key_copy(
        d_keys.begin(), d_keys.end(), d_vals.begin(), thrust::make_discard_iterator(), d_vals_output.begin());

    const cuda::std::pair<thrust::discard_iterator<>, thrust::host_vector<V>::iterator> h_reference3 =
      cuda::std::make_pair(thrust::make_discard_iterator(static_cast<::cuda::std::ptrdiff_t>(num_unique_keys)),
                           h_vals_output.begin() + static_cast<std::ptrdiff_t>(num_unique_keys));

    const cuda::std::pair<thrust::discard_iterator<>, thrust::device_vector<V>::iterator> d_reference3 =
      cuda::std::make_pair(thrust::make_discard_iterator(static_cast<::cuda::std::ptrdiff_t>(num_unique_keys)),
                           d_vals_output.begin() + static_cast<std::ptrdiff_t>(num_unique_keys));

    REQUIRE(h_vals_output == d_vals_output);
    REQUIRE(h_reference3 == h_result3);
    REQUIRE(d_reference3 == d_result3);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestUniqueCopyByKeyToDiscardIterator, IntegralTypes);

// OpenMP has issues with these tests, NVIDIA/cccl#1715
#if THRUST_DEVICE_SYSTEM != THRUST_DEVICE_SYSTEM_OMP

#  ifndef THRUST_FORCE_32_BIT_OFFSET_TYPE

template <typename K>
struct TestUniqueCopyByKeyLargeInput
{
  void operator()()
  {
    using type       = K;
    using index_type = std::int64_t;

    const std::size_t num_items = 4400000000ULL;
    const thrust::host_vector<type> reference_keys{static_cast<type>(0), static_cast<type>(1), static_cast<type>(0)};
    const thrust::host_vector<index_type> reference_values{0, 4300000000ULL, 4300000001ULL};

    auto keys_in   = thrust::make_transform_iterator(thrust::make_counting_iterator(0ULL), index_to_value_t<type>{});
    auto values_in = thrust::make_counting_iterator(0ULL);
    thrust::device_vector<type> keys_out(reference_keys.size());
    thrust::device_vector<index_type> values_out(reference_values.size());

    // Run test
    const auto selected_aut_end =
      thrust::unique_by_key_copy(keys_in, keys_in + num_items, values_in, keys_out.begin(), values_out.begin());

    // Ensure that we created the correct output
    auto const num_selected_out = ::cuda::std::distance(keys_out.begin(), selected_aut_end.first);
    REQUIRE(reference_keys.size() == static_cast<std::size_t>(num_selected_out));
    REQUIRE(num_selected_out == ::cuda::std::distance(values_out.begin(), selected_aut_end.second));
    keys_out.resize(num_selected_out);
    values_out.resize(num_selected_out);
    REQUIRE(reference_keys == keys_out);
    REQUIRE(reference_values == values_out);
  }
};
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestUniqueCopyByKeyLargeInput, IntegralTypes);

template <typename K>
struct TestUniqueCopyByKeyLargeOutCount
{
  void operator()()
  {
    constexpr std::size_t num_items = 4400000000ULL;

    auto keys_in   = thrust::make_counting_iterator(0ULL);
    auto values_in = thrust::make_counting_iterator(0ULL);

    // Run test
    auto keys_out   = thrust::make_discard_iterator();
    auto values_out = thrust::make_discard_iterator();
    const auto selected_aut_end =
      thrust::unique_by_key_copy(thrust::device, keys_in, keys_in + num_items, values_in, keys_out, values_out);

    // Ensure that we created the correct output
    auto const num_selected_out = ::cuda::std::distance(keys_out, selected_aut_end.first);
    REQUIRE(num_items == static_cast<std::size_t>(num_selected_out));
    REQUIRE(num_selected_out == ::cuda::std::distance(values_out, selected_aut_end.second));
  }
};
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestUniqueCopyByKeyLargeOutCount, IntegralTypes);

#  endif // THRUST_FORCE_32_BIT_OFFSET_TYPE

#endif // non-OpenMP backend

// This test fails only on GCC 6
#if !defined(__GNUC__) || __GNUC__ != 6

// Based on GitHub issue: https://github.com/NVIDIA/cccl/issues/1956
namespace
{
struct CompareFirst
{
  template <typename T>
  _CCCL_HOST_DEVICE bool operator()(T const& lhs, T const& rhs) const
  {
    return lhs.first == rhs.first;
  }
};
struct Entry
{
  std::int32_t a;
  float b;
};
} // namespace

TEST_CASE("TestKeysWithoutEqualityOperator", "[unique_by_key]")
{
  using Key = cuda::std::pair<std::int32_t, Entry>;

  const auto k1 = Key{1, {}};
  const auto k2 = Key{2, {}};
  const thrust::device_vector<Key> keys{k1, k1, k1, k2, k2};
  thrust::device_vector<Entry> data{{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}};

  thrust::device_vector<Key> unique_keys(5);
  thrust::device_vector<Entry> unique_data(5);

  const auto result = thrust::unique_by_key_copy(
    thrust::device, keys.cbegin(), keys.cend(), data.begin(), unique_keys.begin(), unique_data.begin(), CompareFirst{});

  unique_keys.erase(result.first, unique_keys.end());
  unique_data.erase(result.second, unique_data.end());

  auto unique_keys_h = thrust::host_vector<Key>(unique_keys);
  auto unique_data_h = thrust::host_vector<Entry>(unique_data);

  REQUIRE(unique_keys_h[0].first == k1.first);
  REQUIRE(unique_keys_h[0].second.a == k1.second.a);
  REQUIRE(unique_keys_h[0].second.b == k1.second.b);
  REQUIRE(unique_keys_h[1].first == k2.first);
  REQUIRE(unique_keys_h[1].second.a == k2.second.a);
  REQUIRE(unique_keys_h[1].second.b == k2.second.b);

  REQUIRE(unique_data_h[0].a == 0);
  REQUIRE(unique_data_h[0].b == 0);
  REQUIRE(unique_data_h[1].a == 3);
  REQUIRE(unique_data_h[1].b == 3);
}
#endif // !defined(__GNUC__) || __GNUC__ != 6

struct twice_as_int
{
  _CCCL_HOST_DEVICE int operator()(double d) const
  {
    return static_cast<int>(d * 2);
  }
};

template <template <typename...> class Vector>
void unique_by_key_copy_into_transform_output()
{
  const Vector<int> keys{1, 1, 2, 3, 3};
  const Vector<double> values{1.5, 9.0, 2.5, 3.5, 9.0};
  Vector<int> keys_out(3);
  Vector<int> values_out(3);

  // the values must reach the output iterator as double, not converted to its value_type (int) first
  thrust::unique_by_key_copy(
    keys.begin(),
    keys.end(),
    values.begin(),
    keys_out.begin(),
    thrust::make_transform_output_iterator(values_out.begin(), twice_as_int{}));

  const Vector<int> expected_keys{1, 2, 3};
  const Vector<int> expected_values{3, 5, 7};
  REQUIRE(keys_out == expected_keys);
  REQUIRE(values_out == expected_values);
}

TEST_CASE("TestUniqueByKeyCopyKeepsTheInputValueType", "[unique_by_key]")
{
  unique_by_key_copy_into_transform_output<thrust::host_vector>();
  unique_by_key_copy_into_transform_output<thrust::device_vector>();
}
