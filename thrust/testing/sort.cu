#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/retag.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

#include <cuda/std/functional>
#include <cuda/std/limits>

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

#include <unittest/unittest.h>

template <typename RandomAccessIterator>
void sort(my_system& system, RandomAccessIterator, RandomAccessIterator)
{
  system.validate_dispatch();
}

TEST_CASE("TestSortDispatchExplicit", "[sort]")
{
  thrust::device_vector<int> vec(1);

  my_system sys(0); // NOLINT(misc-const-correctness)
  thrust::sort(sys, vec.begin(), vec.begin());

  REQUIRE(sys.is_valid());
}

template <typename RandomAccessIterator>
void sort(my_tag, RandomAccessIterator first, RandomAccessIterator)
{
  *first = 13;
}

TEST_CASE("TestSortDispatchImplicit", "[sort]")
{
  thrust::device_vector<int> vec(1);

  thrust::sort(thrust::retag<my_tag>(vec.begin()), thrust::retag<my_tag>(vec.begin()));

  REQUIRE(13 == vec.front());
}

template <class Vector>
void initialize_simple_key_sort_test(Vector& unsorted_keys, Vector& sorted_keys)
{
  unsorted_keys.resize(7);
  unsorted_keys = {1, 3, 6, 5, 2, 0, 4};

  sorted_keys.resize(7);
  sorted_keys = {0, 1, 2, 3, 4, 5, 6};
}

template <class Vector>
void test_sort_simple()
{
  Vector unsorted_keys;
  Vector sorted_keys;

  initialize_simple_key_sort_test(unsorted_keys, sorted_keys);

  thrust::sort(unsorted_keys.begin(), unsorted_keys.end());

  REQUIRE(unsorted_keys == sorted_keys);
}
DECLARE_VECTOR_UNITTEST(test_sort_simple);

template <typename T>
void test_sort_ascending_key(const size_t n)
{
  thrust::host_vector<T> h_data   = unittest::random_integers<T>(n);
  thrust::device_vector<T> d_data = h_data;

  thrust::sort(h_data.begin(), h_data.end(), ::cuda::std::less<T>());
  thrust::sort(d_data.begin(), d_data.end(), ::cuda::std::less<T>());

  REQUIRE(h_data == d_data);
}
DECLARE_VARIABLE_UNITTEST(test_sort_ascending_key);

TEST_CASE("TestSortDescendingKey", "[sort]")
{
  const size_t n = 10027;

  thrust::host_vector<int> h_data   = unittest::random_integers<int>(n);
  thrust::device_vector<int> d_data = h_data;

  thrust::sort(h_data.begin(), h_data.end(), ::cuda::std::greater<int>());
  thrust::sort(d_data.begin(), d_data.end(), ::cuda::std::greater<int>());

  REQUIRE(h_data == d_data);
}

TEST_CASE("TestSortBool", "[sort]")
{
  const size_t n = 10027;

  thrust::host_vector<bool> h_data   = unittest::random_integers<bool>(n);
  thrust::device_vector<bool> d_data = h_data;

  thrust::sort(h_data.begin(), h_data.end());
  thrust::sort(d_data.begin(), d_data.end());

  REQUIRE(h_data == d_data);
}

TEST_CASE("TestSortBoolDescending", "[sort]")
{
  const size_t n = 10027;

  thrust::host_vector<bool> h_data   = unittest::random_integers<bool>(n);
  thrust::device_vector<bool> d_data = h_data;

  thrust::sort(h_data.begin(), h_data.end(), ::cuda::std::greater<bool>());
  thrust::sort(d_data.begin(), d_data.end(), ::cuda::std::greater<bool>());

  REQUIRE(h_data == d_data);
}

// See also: https://github.com/NVIDIA/cccl/issues/4919
TEST_CASE("TestSortTrivial", "[sort]")
{
  thrust::host_vector<int> h_data    = {1, 0, -1, -2, -3};
  const thrust::host_vector<int> ref = {-3, -2, -1, 0, 1};

  thrust::sort(h_data.begin(), h_data.end());
  REQUIRE(h_data == ref);
}

// wchar_t is signed on most platforms, so the host radix sort has to order its negative values first
TEST_CASE("TestSortWideCharHost", "[sort]")
{
  using limits = ::cuda::std::numeric_limits<wchar_t>;

  const thrust::host_vector<wchar_t> keys = {
    wchar_t{3},
    static_cast<wchar_t>(-2),
    wchar_t{0},
    (limits::max) (),
    static_cast<wchar_t>(-100),
    (limits::min) (),
    wchar_t{7},
    wchar_t{3}};

  // the two wchar_t{3} keys tie everywhere, and where wchar_t is unsigned (limits::min)() is 0 and ties with wchar_t{0}
  std::vector<wchar_t> std_keys(keys.begin(), keys.end());
  std::stable_sort(std_keys.begin(), std_keys.end());
  const thrust::host_vector<wchar_t> ref_keys(std_keys.begin(), std_keys.end());

  thrust::host_vector<wchar_t> h_keys = keys;
  thrust::sort(h_keys.begin(), h_keys.end());
  REQUIRE(h_keys == ref_keys);

  h_keys = keys;
  thrust::stable_sort(thrust::seq, h_keys.begin(), h_keys.end());
  REQUIRE(h_keys == ref_keys);

  // the values check the tie order, so the reference has to be stable too
  std::vector<std::size_t> order(keys.size());
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return keys[a] < keys[b];
  });
  const thrust::host_vector<std::size_t> ref_values(order.begin(), order.end());

  h_keys = keys;
  thrust::host_vector<std::size_t> h_values(keys.size());
  thrust::sequence(h_values.begin(), h_values.end());
  thrust::stable_sort_by_key(h_keys.begin(), h_keys.end(), h_values.begin());
  REQUIRE(h_keys == ref_keys);
  REQUIRE(h_values == ref_values);

  h_keys = keys;
  thrust::sort(h_keys.begin(), h_keys.end(), ::cuda::std::greater<wchar_t>());
  thrust::host_vector<wchar_t> ref_keys_descending(ref_keys.rbegin(), ref_keys.rend());
  REQUIRE(h_keys == ref_keys_descending);
}
