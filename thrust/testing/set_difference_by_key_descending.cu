#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/set_operations.h>
#include <thrust/sort.h>

#include <cuda/std/functional>
#include <cuda/std/utility>

#include <cstddef>

#include <unittest/unittest.h>

template <typename Vector>
void test_set_difference_by_key_descending_simple()
{
  using T        = typename Vector::value_type;
  using Iterator = typename Vector::iterator;

  Vector a_key{5, 4, 2, 0};
  Vector a_val(4, 0);
  Vector b_key{6, 4, 3, 3, 0};
  Vector b_val(5, 1);

  Vector ref_key{5, 2};
  Vector ref_val{0, 0};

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
    result_val.begin(),
    ::cuda::std::greater<T>());

  REQUIRE(result_key.end() == end.first);
  REQUIRE(result_val.end() == end.second);
  REQUIRE(ref_key == result_key);
  REQUIRE(ref_val == result_val);
}
DECLARE_VECTOR_UNITTEST(test_set_difference_by_key_descending_simple);

template <typename T>
void test_set_difference_by_key_descending(const size_t n)
{
  thrust::host_vector<T> temp = unittest::random_integers<T>(2 * n);
  thrust::host_vector<T> h_a_key(temp.begin(), temp.begin() + n);
  thrust::host_vector<T> h_b_key(temp.begin() + n, temp.end());

  thrust::sort(h_a_key.begin(), h_a_key.end(), ::cuda::std::greater<T>());
  thrust::sort(h_b_key.begin(), h_b_key.end(), ::cuda::std::greater<T>());

  thrust::host_vector<T> h_a_val = unittest::random_integers<T>(h_a_key.size());
  thrust::host_vector<T> h_b_val = unittest::random_integers<T>(h_b_key.size());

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
    h_result_val.begin(),
    ::cuda::std::greater<T>());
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
    d_result_val.begin(),
    ::cuda::std::greater<T>());
  d_result_key.erase(d_end.first, d_result_key.end());
  d_result_val.erase(d_end.second, d_result_val.end());

  REQUIRE(h_result_key == d_result_key);
  REQUIRE(h_result_val == d_result_val);
}
DECLARE_VARIABLE_UNITTEST(test_set_difference_by_key_descending);

template <typename Vector>
void test_set_difference_by_key_descending_no_values2_simple()
{
  using T        = typename Vector::value_type;
  using Iterator = typename Vector::iterator;

  Vector a_key{5, 4, 2, 0};
  Vector a_val{10, 20, 30, 40};
  Vector b_key{6, 4, 3, 3, 0};

  Vector ref_key{5, 2};
  Vector ref_val{10, 30};

  Vector result_key(2);
  Vector result_val(2);

  const cuda::std::pair<Iterator, Iterator> end = thrust::set_difference_by_key(
    a_key.begin(),
    a_key.end(),
    b_key.begin(),
    b_key.end(),
    a_val.begin(),
    result_key.begin(),
    result_val.begin(),
    cuda::std::greater<T>());

  REQUIRE(result_key.end() == end.first);
  REQUIRE(result_val.end() == end.second);
  REQUIRE(ref_key == result_key);
  REQUIRE(ref_val == result_val);
}
DECLARE_VECTOR_UNITTEST(test_set_difference_by_key_descending_no_values2_simple);

static bool host_greater_int(int a, int b)
{
  return a > b;
}

TEST_CASE("TestSetDifferenceByKeyNoValues2FunctionPointerComp", "[set_difference_by_key]")
{
  thrust::host_vector<int> a_key{5, 4, 2, 0};
  thrust::host_vector<int> a_val{10, 20, 30, 40};
  thrust::host_vector<int> b_key{6, 4, 3, 3, 0};

  thrust::host_vector<int> result_key(2, thrust::no_init);
  thrust::host_vector<int> result_val(2, thrust::no_init);

  const auto end = thrust::set_difference_by_key(
    a_key.begin(),
    a_key.end(),
    b_key.begin(),
    b_key.end(),
    a_val.begin(),
    result_key.begin(),
    result_val.begin(),
    &host_greater_int);

  REQUIRE(result_key.end() == end.first);
  REQUIRE(result_val.end() == end.second);
  REQUIRE((thrust::host_vector<int>{5, 2}) == result_key);
  REQUIRE((thrust::host_vector<int>{10, 30}) == result_val);

  thrust::fill(result_key.begin(), result_key.end(), -1);
  thrust::fill(result_val.begin(), result_val.end(), -1);

  const auto end_exec = thrust::set_difference_by_key(
    thrust::host,
    a_key.begin(),
    a_key.end(),
    b_key.begin(),
    b_key.end(),
    a_val.begin(),
    result_key.begin(),
    result_val.begin(),
    &host_greater_int);

  REQUIRE(result_key.end() == end_exec.first);
  REQUIRE(result_val.end() == end_exec.second);
  REQUIRE((thrust::host_vector<int>{5, 2}) == result_key);
  REQUIRE((thrust::host_vector<int>{10, 30}) == result_val);
}

template <typename T>
void test_set_difference_by_key_descending_no_values2(const size_t n)
{
  thrust::host_vector<T> temp = unittest::random_integers<T>(2 * n);
  thrust::host_vector<T> h_a_key(temp.begin(), temp.begin() + n);
  thrust::host_vector<T> h_b_key(temp.begin() + n, temp.end());

  thrust::sort(h_a_key.begin(), h_a_key.end(), cuda::std::greater<T>());
  thrust::sort(h_b_key.begin(), h_b_key.end(), cuda::std::greater<T>());

  thrust::host_vector<T> h_a_val = unittest::random_integers<T>(h_a_key.size());

  thrust::device_vector<T> d_a_key = h_a_key;
  thrust::device_vector<T> d_b_key = h_b_key;
  thrust::device_vector<T> d_a_val = h_a_val;

  thrust::host_vector<T> h_result_key(n, thrust::default_init);
  thrust::host_vector<T> h_result_val(n, thrust::default_init);
  thrust::device_vector<T> d_result_key(n, thrust::default_init);
  thrust::device_vector<T> d_result_val(n, thrust::default_init);

  const auto h_end = thrust::set_difference_by_key(
    h_a_key.begin(),
    h_a_key.end(),
    h_b_key.begin(),
    h_b_key.end(),
    h_a_val.begin(),
    h_result_key.begin(),
    h_result_val.begin(),
    cuda::std::greater<T>());
  h_result_key.erase(h_end.first, h_result_key.end());
  h_result_val.erase(h_end.second, h_result_val.end());

  const auto d_end = thrust::set_difference_by_key(
    d_a_key.begin(),
    d_a_key.end(),
    d_b_key.begin(),
    d_b_key.end(),
    d_a_val.begin(),
    d_result_key.begin(),
    d_result_val.begin(),
    cuda::std::greater<T>());
  d_result_key.erase(d_end.first, d_result_key.end());
  d_result_val.erase(d_end.second, d_result_val.end());

  REQUIRE(h_result_key == d_result_key);
  REQUIRE(h_result_val == d_result_val);
}
DECLARE_VARIABLE_UNITTEST(test_set_difference_by_key_descending_no_values2);
