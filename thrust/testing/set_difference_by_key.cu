#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/retag.h>
#include <thrust/set_operations.h>
#include <thrust/sort.h>

#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/utility>

#include <cstddef>

#include <unittest/unittest.h>

template <typename InputIterator1,
          typename InputIterator2,
          typename InputIterator3,
          typename InputIterator4,
          typename OutputIterator1,
          typename OutputIterator2>
cuda::std::pair<OutputIterator1, OutputIterator2> set_difference_by_key(
  my_system& system,
  InputIterator1,
  InputIterator1,
  InputIterator2,
  InputIterator2,
  InputIterator3,
  InputIterator4,
  OutputIterator1 keys_result,
  OutputIterator2 values_result)
{
  system.validate_dispatch();
  return cuda::std::make_pair(keys_result, values_result);
}

TEST_CASE("TestSetDifferenceByKeyDispatchExplicit", "[set_difference_by_key]")
{
  thrust::device_vector<int> vec(1);

  my_system sys(0); // NOLINT(misc-const-correctness)
  thrust::set_difference_by_key(
    sys, vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin());

  REQUIRE(sys.is_valid());
}

template <typename InputIterator1,
          typename InputIterator2,
          typename InputIterator3,
          typename InputIterator4,
          typename OutputIterator1,
          typename OutputIterator2>
cuda::std::pair<OutputIterator1, OutputIterator2> set_difference_by_key(
  my_tag,
  InputIterator1,
  InputIterator1,
  InputIterator2,
  InputIterator2,
  InputIterator3,
  InputIterator4,
  OutputIterator1 keys_result,
  OutputIterator2 values_result)
{
  *keys_result = 13;
  return cuda::std::make_pair(keys_result, values_result);
}

TEST_CASE("TestSetDifferenceByKeyDispatchImplicit", "[set_difference_by_key]")
{
  thrust::device_vector<int> vec(1);

  thrust::set_difference_by_key(
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()));

  REQUIRE(13 == vec.front());
}

template <typename InputIterator1,
          typename InputIterator2,
          typename InputIterator3,
          typename InputIterator4,
          typename OutputIterator1,
          typename OutputIterator2,
          typename StrictWeakOrdering>
cuda::std::pair<OutputIterator1, OutputIterator2> set_difference_by_key(
  my_system& system,
  InputIterator1,
  InputIterator1,
  InputIterator2,
  InputIterator2,
  InputIterator3,
  InputIterator4,
  OutputIterator1 keys_result,
  OutputIterator2 values_result,
  StrictWeakOrdering)
{
  system.validate_dispatch();
  return cuda::std::make_pair(keys_result, values_result);
}

TEST_CASE("TestSetDifferenceByKeyNoValues2DispatchExplicit", "[set_difference_by_key]")
{
  thrust::device_vector<int> vec(1);

  my_system sys(0); // NOLINT(misc-const-correctness)
  thrust::set_difference_by_key(
    sys, vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin(), vec.begin());
  REQUIRE(sys.is_valid());

  my_system sys_comp(0); // NOLINT(misc-const-correctness)
  thrust::set_difference_by_key(
    sys_comp,
    vec.begin(),
    vec.begin(),
    vec.begin(),
    vec.begin(),
    vec.begin(),
    vec.begin(),
    vec.begin(),
    cuda::std::greater<int>());
  REQUIRE(sys_comp.is_valid());
}

TEST_CASE("TestSetDifferenceByKeyNoValues2DispatchImplicit", "[set_difference_by_key]")
{
  thrust::device_vector<int> vec(1);

  thrust::set_difference_by_key(
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()),
    thrust::retag<my_tag>(vec.begin()));

  REQUIRE(13 == vec.front());
}

namespace
{
struct non_default_constructible_val
{
  int v;
  non_default_constructible_val() = delete;
  constexpr explicit non_default_constructible_val(int x) noexcept
      : v(x)
  {}
  friend constexpr bool operator==(non_default_constructible_val a, non_default_constructible_val b) noexcept
  {
    return a.v == b.v;
  }
};

struct comparator_with_iterator_category
{
  using iterator_category = cuda::std::random_access_iterator_tag;

  _CCCL_HOST_DEVICE constexpr bool operator()(int a, int b) const noexcept
  {
    return a > b;
  }
};
} // namespace

TEST_CASE("TestSetDifferenceByKeyNoValues2NonDefaultConstructibleValue", "[set_difference_by_key]")
{
  const int a_keys[4]                           = {0, 2, 4, 5};
  const int b_keys[5]                           = {0, 3, 3, 4, 6};
  const non_default_constructible_val a_vals[4] = {
    non_default_constructible_val{10},
    non_default_constructible_val{20},
    non_default_constructible_val{30},
    non_default_constructible_val{40},
  };

  int result_keys[2]                           = {-1, -1};
  non_default_constructible_val result_vals[2] = {non_default_constructible_val{-1}, non_default_constructible_val{-1}};

  const auto end = thrust::set_difference_by_key(
    thrust::host, a_keys, a_keys + 4, b_keys, b_keys + 5, a_vals, result_keys, result_vals);

  REQUIRE(end.first == result_keys + 2);
  REQUIRE(end.second == result_vals + 2);
  REQUIRE(result_keys[0] == 2);
  REQUIRE(result_keys[1] == 5);
  REQUIRE(result_vals[0] == non_default_constructible_val{20});
  REQUIRE(result_vals[1] == non_default_constructible_val{40});
}

TEST_CASE("TestSetDifferenceByKeyNoValues2ComparatorWithIteratorCategory", "[set_difference_by_key]")
{
  thrust::host_vector<int> a_key{5, 4, 2, 0};
  thrust::host_vector<int> a_val{10, 20, 30, 40};
  thrust::host_vector<int> b_key{6, 4, 3, 3, 0};
  thrust::host_vector<int> result_key(2, -1);
  thrust::host_vector<int> result_val(2, -1);

  const auto end = thrust::set_difference_by_key(
    thrust::host,
    a_key.begin(),
    a_key.end(),
    b_key.begin(),
    b_key.end(),
    a_val.begin(),
    result_key.begin(),
    result_val.begin(),
    comparator_with_iterator_category{});

  REQUIRE(result_key.end() == end.first);
  REQUIRE(result_val.end() == end.second);
  REQUIRE((thrust::host_vector<int>{5, 2}) == result_key);
  REQUIRE((thrust::host_vector<int>{10, 30}) == result_val);
}

template <typename Vector>
void test_set_difference_by_key_simple()
{
  using Iterator = typename Vector::iterator;

  Vector a_key{0, 2, 4, 5};
  Vector b_key{0, 3, 3, 4, 6};
  Vector a_val(4, 0);
  Vector b_val(5, 1);

  Vector ref_key(2);
  Vector ref_val(2);
  ref_key[0] = 2;
  ref_key[1] = 5;
  ref_val[0] = 0;
  ref_val[1] = 0;

  Vector result_key(2);
  Vector result_val(2);

  const cuda::std::pair<Iterator, Iterator> end = thrust::set_difference_by_key(
    a_key.begin(),
    a_key.end(),
    b_key.begin(),
    b_key.end(),
    a_val.begin(),
    b_val.begin(),
    result_key.begin(),
    result_val.begin());

  REQUIRE(result_key.end() == end.first);
  REQUIRE(result_val.end() == end.second);
  REQUIRE(ref_key == result_key);
  REQUIRE(ref_val == result_val);
}
DECLARE_VECTOR_UNITTEST(test_set_difference_by_key_simple);

template <typename T>
void test_set_difference_by_key(const size_t n)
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
    thrust::host_vector<T> h_b_vals(random_vals.begin() + size_a, random_vals.end());

    thrust::stable_sort(h_a_keys.begin(), h_a_keys.end());
    thrust::stable_sort(h_b_keys.begin(), h_b_keys.end());

    thrust::device_vector<T> d_a_keys = h_a_keys;
    thrust::device_vector<T> d_b_keys = h_b_keys;

    thrust::device_vector<T> d_a_vals = h_a_vals;
    thrust::device_vector<T> d_b_vals = h_b_vals;

    thrust::host_vector<T> h_result_keys(n);
    thrust::host_vector<T> h_result_vals(n);

    thrust::device_vector<T> d_result_keys(n);
    thrust::device_vector<T> d_result_vals(n);

    cuda::std::pair<typename thrust::host_vector<T>::iterator, typename thrust::host_vector<T>::iterator> h_end;

    cuda::std::pair<typename thrust::device_vector<T>::iterator, typename thrust::device_vector<T>::iterator> d_end;

    h_end = thrust::set_difference_by_key(
      h_a_keys.begin(),
      h_a_keys.end(),
      h_b_keys.begin(),
      h_b_keys.end(),
      h_a_vals.begin(),
      h_b_vals.begin(),
      h_result_keys.begin(),
      h_result_vals.begin());
    h_result_keys.erase(h_end.first, h_result_keys.end());
    h_result_vals.erase(h_end.second, h_result_vals.end());

    d_end = thrust::set_difference_by_key(
      d_a_keys.begin(),
      d_a_keys.end(),
      d_b_keys.begin(),
      d_b_keys.end(),
      d_a_vals.begin(),
      d_b_vals.begin(),
      d_result_keys.begin(),
      d_result_vals.begin());
    d_result_keys.erase(d_end.first, d_result_keys.end());
    d_result_vals.erase(d_end.second, d_result_vals.end());

    REQUIRE(h_result_keys == d_result_keys);
    REQUIRE(h_result_vals == d_result_vals);
  }
}
DECLARE_VARIABLE_UNITTEST(test_set_difference_by_key);

template <typename T>
void test_set_difference_by_key_equivalent_ranges(const size_t n)
{
  const thrust::host_vector<T> temp = unittest::random_integers<T>(n);

  thrust::host_vector<T> h_a_key = temp;
  thrust::sort(h_a_key.begin(), h_a_key.end());
  thrust::host_vector<T> h_b_key = h_a_key;

  thrust::host_vector<T> h_a_val = unittest::random_integers<T>(n);
  thrust::host_vector<T> h_b_val = unittest::random_integers<T>(n);

  thrust::device_vector<T> d_a_key = h_a_key;
  thrust::device_vector<T> d_b_key = h_b_key;

  thrust::device_vector<T> d_a_val = h_a_val;
  thrust::device_vector<T> d_b_val = h_b_val;

  thrust::host_vector<T> h_result_key(n);
  thrust::host_vector<T> h_result_val(n);
  thrust::device_vector<T> d_result_key(n);
  thrust::device_vector<T> d_result_val(n);

  cuda::std::pair<typename thrust::host_vector<T>::iterator, typename thrust::host_vector<T>::iterator> h_end;

  cuda::std::pair<typename thrust::device_vector<T>::iterator, typename thrust::device_vector<T>::iterator> d_end;

  h_end = thrust::set_difference_by_key(
    h_a_key.begin(),
    h_a_key.end(),
    h_b_key.begin(),
    h_b_key.end(),
    h_a_val.begin(),
    h_b_val.begin(),
    h_result_key.begin(),
    h_result_val.begin());
  h_result_key.erase(h_end.first, h_result_key.end());
  h_result_val.erase(h_end.second, h_result_val.end());

  d_end = thrust::set_difference_by_key(
    d_a_key.begin(),
    d_a_key.end(),
    d_b_key.begin(),
    d_b_key.end(),
    d_a_val.begin(),
    d_b_val.begin(),
    d_result_key.begin(),
    d_result_val.begin());
  d_result_key.erase(d_end.first, d_result_key.end());
  d_result_val.erase(d_end.second, d_result_val.end());

  REQUIRE(h_result_key == d_result_key);
  REQUIRE(h_result_val == d_result_val);
}
DECLARE_VARIABLE_UNITTEST(test_set_difference_by_key_equivalent_ranges);

template <typename T>
void test_set_difference_by_key_multiset(const size_t n)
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
  thrust::host_vector<T> h_b_val = unittest::random_integers<T>(n);

  thrust::device_vector<T> d_a_key = h_a_key;
  thrust::device_vector<T> d_b_key = h_b_key;

  thrust::device_vector<T> d_a_val = h_a_val;
  thrust::device_vector<T> d_b_val = h_b_val;

  thrust::host_vector<T> h_result_key(n);
  thrust::host_vector<T> h_result_val(n);
  thrust::device_vector<T> d_result_key(n);
  thrust::device_vector<T> d_result_val(n);

  cuda::std::pair<typename thrust::host_vector<T>::iterator, typename thrust::host_vector<T>::iterator> h_end;

  cuda::std::pair<typename thrust::device_vector<T>::iterator, typename thrust::device_vector<T>::iterator> d_end;

  h_end = thrust::set_difference_by_key(
    h_a_key.begin(),
    h_a_key.end(),
    h_b_key.begin(),
    h_b_key.end(),
    h_a_val.begin(),
    h_b_val.begin(),
    h_result_key.begin(),
    h_result_val.begin());
  h_result_key.erase(h_end.first, h_result_key.end());
  h_result_val.erase(h_end.second, h_result_val.end());

  d_end = thrust::set_difference_by_key(
    d_a_key.begin(),
    d_a_key.end(),
    d_b_key.begin(),
    d_b_key.end(),
    d_a_val.begin(),
    d_b_val.begin(),
    d_result_key.begin(),
    d_result_val.begin());
  d_result_key.erase(d_end.first, d_result_key.end());
  d_result_val.erase(d_end.second, d_result_val.end());

  REQUIRE(h_result_key == d_result_key);
  REQUIRE(h_result_val == d_result_val);
}
DECLARE_VARIABLE_UNITTEST(test_set_difference_by_key_multiset);

template <typename Vector>
void test_set_difference_by_key_no_values2_simple()
{
  using Iterator = typename Vector::iterator;

  Vector a_key{0, 2, 4, 5};
  Vector b_key{0, 3, 3, 4, 6};
  Vector a_val{10, 20, 30, 40};

  Vector ref_key{2, 5};
  Vector ref_val{20, 40};

  Vector result_key(2);
  Vector result_val(2);

  const cuda::std::pair<Iterator, Iterator> end = thrust::set_difference_by_key(
    a_key.begin(), a_key.end(), b_key.begin(), b_key.end(), a_val.begin(), result_key.begin(), result_val.begin());

  REQUIRE(result_key.end() == end.first);
  REQUIRE(result_val.end() == end.second);
  REQUIRE(ref_key == result_key);
  REQUIRE(ref_val == result_val);
}
DECLARE_VECTOR_UNITTEST(test_set_difference_by_key_no_values2_simple);

template <typename T>
void test_set_difference_by_key_no_values2(const size_t n)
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

    thrust::host_vector<T> h_result_keys(n, thrust::default_init);
    thrust::host_vector<T> h_result_vals(n, thrust::default_init);

    thrust::device_vector<T> d_result_keys(n, thrust::default_init);
    thrust::device_vector<T> d_result_vals(n, thrust::default_init);

    const auto h_end = thrust::set_difference_by_key(
      h_a_keys.begin(),
      h_a_keys.end(),
      h_b_keys.begin(),
      h_b_keys.end(),
      h_a_vals.begin(),
      h_result_keys.begin(),
      h_result_vals.begin());
    h_result_keys.erase(h_end.first, h_result_keys.end());
    h_result_vals.erase(h_end.second, h_result_vals.end());

    const auto d_end = thrust::set_difference_by_key(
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
DECLARE_VARIABLE_UNITTEST(test_set_difference_by_key_no_values2);
