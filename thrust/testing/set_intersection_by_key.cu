#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/retag.h>
#include <thrust/set_operations.h>
#include <thrust/sort.h>

#include <cuda/std/utility>

#include <cstddef>
#include <ostream>

#include <unittest/unittest.h>

template <typename InputIterator1,
          typename InputIterator2,
          typename InputIterator3,
          typename OutputIterator1,
          typename OutputIterator2>
cuda::std::pair<OutputIterator1, OutputIterator2> set_intersection_by_key(
  my_system& system,
  InputIterator1,
  InputIterator1,
  InputIterator2,
  InputIterator2,
  InputIterator3,
  OutputIterator1 keys_result,
  OutputIterator2 values_result)
{
  system.validate_dispatch();
  return cuda::std::make_pair(keys_result, values_result);
}

TEST_CASE("TestSetIntersectionByKeyDispatchExplicit", "[set_intersection_by_key]")
{
  thrust::device_vector<int> vec(1);

  my_system sys(0); // NOLINT(misc-const-correctness)
  thrust::set_intersection_by_key(
    sys, vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin());

  REQUIRE(sys.is_valid());
}

template <typename InputIterator1,
          typename InputIterator2,
          typename InputIterator3,
          typename OutputIterator1,
          typename OutputIterator2>
cuda::std::pair<OutputIterator1, OutputIterator2> set_intersection_by_key(
  my_tag,
  InputIterator1,
  InputIterator1,
  InputIterator2,
  InputIterator2,
  InputIterator3,
  OutputIterator1 keys_result,
  OutputIterator2 values_result)
{
  *keys_result = 13;
  return cuda::std::make_pair(keys_result, values_result);
}

TEST_CASE("TestSetIntersectionByKeyDispatchImplicit", "[set_intersection_by_key]")
{
  thrust::device_vector<int> vec(1);

  thrust::set_intersection_by_key(
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()));

  REQUIRE(13 == vec.front());
}

template <typename Vector>
void test_set_intersection_by_key_simple()
{
  using Iterator = typename Vector::iterator;

  Vector a_key{0, 2, 4};
  Vector b_key{0, 3, 3, 4};
  Vector a_val(3, 0);

  Vector ref_key{0, 4};
  Vector ref_val{0, 0};
  Vector result_key(2);
  Vector result_val(2);

  const cuda::std::pair<Iterator, Iterator> end = thrust::set_intersection_by_key(
    a_key.begin(), a_key.end(), b_key.begin(), b_key.end(), a_val.begin(), result_key.begin(), result_val.begin());

  REQUIRE(result_key.end() == end.first);
  REQUIRE(result_val.end() == end.second);
  REQUIRE(ref_key == result_key);
  REQUIRE(ref_val == result_val);
}
DECLARE_VECTOR_UNITTEST(test_set_intersection_by_key_simple);

template <typename T>
void test_set_intersection_by_key(const size_t n)
{
  thrust::host_vector<T> random_keys = unittest::random_integers<unittest::int8_t>(n);
  thrust::host_vector<T> random_vals = unittest::random_integers<unittest::int8_t>(n);

  const size_t denominators[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};

  for (const size_t denominator : denominators)
  {
    const size_t size_a = n / denominator;

    thrust::host_vector<T> h_a_keys(random_keys.begin(), random_keys.begin() + size_a);
    thrust::host_vector<T> h_b_keys(random_keys.begin() + size_a, random_keys.end());

    thrust::host_vector<T> h_a_vals(random_vals.begin(), random_vals.begin() + size_a);

    thrust::stable_sort(h_a_keys.begin(), h_a_keys.end());
    thrust::stable_sort(h_b_keys.begin(), h_b_keys.end());

    thrust::device_vector<T> d_a_keys = h_a_keys;
    thrust::device_vector<T> d_b_keys = h_b_keys;

    thrust::device_vector<T> d_a_vals = h_a_vals;

    thrust::host_vector<T> h_result_keys(n);
    thrust::host_vector<T> h_result_vals(n);

    thrust::device_vector<T> d_result_keys(n);
    thrust::device_vector<T> d_result_vals(n);

    cuda::std::pair<typename thrust::host_vector<T>::iterator, typename thrust::host_vector<T>::iterator> h_end;

    cuda::std::pair<typename thrust::device_vector<T>::iterator, typename thrust::device_vector<T>::iterator> d_end;

    h_end = thrust::set_intersection_by_key(
      h_a_keys.begin(),
      h_a_keys.end(),
      h_b_keys.begin(),
      h_b_keys.end(),
      h_a_vals.begin(),
      h_result_keys.begin(),
      h_result_vals.begin());
    h_result_keys.erase(h_end.first, h_result_keys.end());
    h_result_vals.erase(h_end.second, h_result_vals.end());

    d_end = thrust::set_intersection_by_key(
      d_a_keys.begin(),
      d_a_keys.end(),
      d_b_keys.begin(),
      d_b_keys.end(),
      d_a_vals.begin(),
      d_result_keys.begin(),
      d_result_vals.begin());
    d_result_keys.erase(d_end.first, d_result_keys.end());
    d_result_vals.erase(d_end.second, d_result_vals.end());

    REQUIRE(h_result_keys == d_result_keys);
    REQUIRE(h_result_vals == d_result_vals);
  }
}
DECLARE_VARIABLE_UNITTEST(test_set_intersection_by_key);

template <typename T>
void test_set_intersection_by_key_equivalent_ranges(const size_t n)
{
  const thrust::host_vector<T> temp = unittest::random_integers<T>(n);

  thrust::host_vector<T> h_a_key = temp;
  thrust::sort(h_a_key.begin(), h_a_key.end());
  thrust::host_vector<T> h_b_key = h_a_key;

  thrust::host_vector<T> h_a_val = unittest::random_integers<T>(n);

  thrust::device_vector<T> d_a_key = h_a_key;
  thrust::device_vector<T> d_b_key = h_b_key;

  thrust::device_vector<T> d_a_val = h_a_val;

  thrust::host_vector<T> h_result_key(n);
  thrust::host_vector<T> h_result_val(n);
  thrust::device_vector<T> d_result_key(n);
  thrust::device_vector<T> d_result_val(n);

  cuda::std::pair<typename thrust::host_vector<T>::iterator, typename thrust::host_vector<T>::iterator> h_end;

  cuda::std::pair<typename thrust::device_vector<T>::iterator, typename thrust::device_vector<T>::iterator> d_end;

  h_end = thrust::set_intersection_by_key(
    h_a_key.begin(),
    h_a_key.end(),
    h_b_key.begin(),
    h_b_key.end(),
    h_a_val.begin(),
    h_result_key.begin(),
    h_result_val.begin());
  h_result_key.erase(h_end.first, h_result_key.end());
  h_result_val.erase(h_end.second, h_result_val.end());

  d_end = thrust::set_intersection_by_key(
    d_a_key.begin(),
    d_a_key.end(),
    d_b_key.begin(),
    d_b_key.end(),
    d_a_val.begin(),
    d_result_key.begin(),
    d_result_val.begin());
  d_result_key.erase(d_end.first, d_result_key.end());
  d_result_val.erase(d_end.second, d_result_val.end());

  REQUIRE(h_result_key == d_result_key);
  REQUIRE(h_result_val == d_result_val);
}
DECLARE_VARIABLE_UNITTEST(test_set_intersection_by_key_equivalent_ranges);

template <typename T>
void test_set_intersection_by_key_multiset(const size_t n)
{
  thrust::host_vector<T> vec = unittest::random_integers<int>(2 * n);

  // restrict elements to [min,13)
  for (typename thrust::host_vector<T>::iterator i = vec.begin(); i != vec.end(); ++i)
  {
    int temp = static_cast<int>(*i);
    temp %= 13;
    *i = temp;
  }

  thrust::host_vector<T> h_a_key(vec.begin(), vec.begin() + n);
  thrust::host_vector<T> h_b_key(vec.begin() + n, vec.end());

  thrust::sort(h_a_key.begin(), h_a_key.end());
  thrust::sort(h_b_key.begin(), h_b_key.end());

  thrust::host_vector<T> h_a_val = unittest::random_integers<T>(n);

  thrust::device_vector<T> d_a_key = h_a_key;
  thrust::device_vector<T> d_b_key = h_b_key;

  thrust::device_vector<T> d_a_val = h_a_val;

  thrust::host_vector<T> h_result_key(n);
  thrust::host_vector<T> h_result_val(n);
  thrust::device_vector<T> d_result_key(n);
  thrust::device_vector<T> d_result_val(n);

  cuda::std::pair<typename thrust::host_vector<T>::iterator, typename thrust::host_vector<T>::iterator> h_end;

  cuda::std::pair<typename thrust::device_vector<T>::iterator, typename thrust::device_vector<T>::iterator> d_end;

  h_end = thrust::set_intersection_by_key(
    h_a_key.begin(),
    h_a_key.end(),
    h_b_key.begin(),
    h_b_key.end(),
    h_a_val.begin(),
    h_result_key.begin(),
    h_result_val.begin());
  h_result_key.erase(h_end.first, h_result_key.end());
  h_result_val.erase(h_end.second, h_result_val.end());

  d_end = thrust::set_intersection_by_key(
    d_a_key.begin(),
    d_a_key.end(),
    d_b_key.begin(),
    d_b_key.end(),
    d_a_val.begin(),
    d_result_key.begin(),
    d_result_val.begin());
  d_result_key.erase(d_end.first, d_result_key.end());
  d_result_val.erase(d_end.second, d_result_val.end());

  REQUIRE(h_result_key == d_result_key);
  REQUIRE(h_result_val == d_result_val);
}
DECLARE_VARIABLE_UNITTEST(test_set_intersection_by_key_multiset);

struct no_default_ctor
{
  int value;

  _CCCL_HOST_DEVICE explicit no_default_ctor(int v)
      : value(v)
  {}

  _CCCL_HOST_DEVICE bool operator==(const no_default_ctor& other) const
  {
    return value == other.value;
  }

  friend std::ostream& operator<<(std::ostream& os, const no_default_ctor& x)
  {
    return os << x.value;
  }
};

template <template <typename...> class Vector>
void set_intersection_by_key_without_default_ctor()
{
  const Vector<int> keys1{0, 2, 4, 6};
  const Vector<int> keys2{1, 2, 4, 5};
  const Vector<no_default_ctor> values1{
    no_default_ctor{10}, no_default_ctor{12}, no_default_ctor{14}, no_default_ctor{16}};

  Vector<int> keys_result(2);
  Vector<no_default_ctor> values_result(2, no_default_ctor{0});

  const auto ends = thrust::set_intersection_by_key(
    keys1.begin(), keys1.end(), keys2.begin(), keys2.end(), values1.begin(), keys_result.begin(), values_result.begin());

  const Vector<int> expected_keys{2, 4};
  const Vector<no_default_ctor> expected_values{no_default_ctor{12}, no_default_ctor{14}};
  REQUIRE(ends.first == keys_result.end());
  REQUIRE(ends.second == values_result.end());
  REQUIRE(keys_result == expected_keys);
  REQUIRE(values_result == expected_values);
}

// the host backends do not need a default constructible value type, CUB still default constructs the values it loads
TEST_CASE("TestSetIntersectionByKeyValueWithoutDefaultConstructor", "[set_intersection_by_key]")
{
  set_intersection_by_key_without_default_ctor<thrust::host_vector>();
#if THRUST_DEVICE_SYSTEM != THRUST_DEVICE_SYSTEM_CUDA
  set_intersection_by_key_without_default_ctor<thrust::device_vector>();
#endif
}
