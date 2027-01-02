#include <thrust/detail/config.h>

#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/retag.h>
#include <thrust/system/cpp/pointer.h>
#include <thrust/uninitialized_copy.h>

#include <cuda/std/utility>

#include <cstddef>
#include <iterator>
#include <sstream>

#include "copy_construct_test.h"
#include <unittest/unittest.h>

template <typename InputIterator, typename ForwardIterator>
ForwardIterator uninitialized_copy(my_system& system, InputIterator, InputIterator, ForwardIterator result)
{
  system.validate_dispatch();
  return result;
}

TEST_CASE("TestUninitializedCopyDispatchExplicit", "[uninitialized_copy]")
{
  thrust::device_vector<int> vec(1);

  my_system sys(0); // NOLINT(misc-const-correctness)
  thrust::uninitialized_copy(sys, vec.begin(), vec.begin(), vec.begin());

  REQUIRE(sys.is_valid());
}

template <typename InputIterator, typename ForwardIterator>
ForwardIterator uninitialized_copy(my_tag, InputIterator, InputIterator, ForwardIterator result)
{
  *result = 13;
  return result;
}

TEST_CASE("TestUninitializedCopyDispatchImplicit", "[uninitialized_copy]")
{
  thrust::device_vector<int> vec(1);

  thrust::uninitialized_copy(
    thrust::retag<my_tag>(vec.begin()), thrust::retag<my_tag>(vec.begin()), thrust::retag<my_tag>(vec.begin()));

  REQUIRE(13 == vec.front());
}

template <typename InputIterator, typename Size, typename ForwardIterator>
ForwardIterator uninitialized_copy_n(my_system& system, InputIterator, Size, ForwardIterator result)
{
  system.validate_dispatch();
  return result;
}

TEST_CASE("TestUninitializedCopyNDispatchExplicit", "[uninitialized_copy]")
{
  thrust::device_vector<int> vec(1);

  my_system sys(0); // NOLINT(misc-const-correctness)
  thrust::uninitialized_copy_n(sys, vec.begin(), vec.size(), vec.begin());

  REQUIRE(sys.is_valid());
}

template <typename InputIterator, typename Size, typename ForwardIterator>
ForwardIterator uninitialized_copy_n(my_tag, InputIterator, Size, ForwardIterator result)
{
  *result = 13;
  return result;
}

TEST_CASE("TestUninitializedCopyNDispatchImplicit", "[uninitialized_copy]")
{
  thrust::device_vector<int> vec(1);

  thrust::uninitialized_copy_n(thrust::retag<my_tag>(vec.begin()), vec.size(), thrust::retag<my_tag>(vec.begin()));

  REQUIRE(13 == vec.front());
}

template <class Vector>
void test_uninitialized_copy_simple_pod()
{
  Vector v1{0, 1, 2, 3, 4};

  // copy to Vector
  Vector v2(5);
  thrust::uninitialized_copy(v1.begin(), v1.end(), v2.begin());
  Vector ref{0, 1, 2, 3, 4};
  REQUIRE(v2 == ref);
}
DECLARE_VECTOR_UNITTEST(test_uninitialized_copy_simple_pod);

template <typename Vector>
void test_uninitialized_copy_n_simple_pod()
{
  Vector v1{0, 1, 2, 3, 4};

  // copy to Vector
  Vector v2(5);
  thrust::uninitialized_copy_n(v1.begin(), v1.size(), v2.begin());
  Vector ref{0, 1, 2, 3, 4};
  REQUIRE(v2 == ref);
}
DECLARE_VECTOR_UNITTEST(test_uninitialized_copy_n_simple_pod);

TEST_CASE("TestUninitializedCopyNonPODDevice", "[uninitialized_copy]")
{
  using T = CopyConstructTest;

  thrust::device_vector<T> v1(5);
  thrust::device_vector<T> v2(5);

  thrust::uninitialized_copy(v1.begin(), v1.end(), v2.begin());

  const size_t n_device = thrust::count_if(v2.begin(), v2.end(), is_copy_constructed_on_device{});
  const size_t n_host   = thrust::count_if(v2.begin(), v2.end(), is_copy_constructed_on_host{});
  if constexpr (THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA)
  {
    REQUIRE(n_device == v2.size());
    REQUIRE(n_host == 0u);
  }
  else
  {
    REQUIRE(n_device == 0u);
    REQUIRE(n_host == v2.size());
  }
}

TEST_CASE("TestUninitializedCopyNNonPODDevice", "[uninitialized_copy]")
{
  using T = CopyConstructTest;

  thrust::device_vector<T> v1(5);
  thrust::device_vector<T> v2(5);

  thrust::uninitialized_copy_n(v1.begin(), v1.size(), v2.begin());

  const size_t n_device = thrust::count_if(v2.begin(), v2.end(), is_copy_constructed_on_device{});
  const size_t n_host   = thrust::count_if(v2.begin(), v2.end(), is_copy_constructed_on_host{});
  if constexpr (THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA)
  {
    REQUIRE(n_device == v2.size());
    REQUIRE(n_host == 0u);
  }
  else
  {
    REQUIRE(n_device == 0u);
    REQUIRE(n_host == v2.size());
  }
}

TEST_CASE("TestUninitializedCopyNonPODHost", "[uninitialized_copy]")
{
  using T = CopyConstructTest;

  thrust::host_vector<T> v1(5);
  thrust::host_vector<T> v2(5);

  T x;
  REQUIRE_FALSE(x.copy_constructed_on_device);
  REQUIRE_FALSE(x.copy_constructed_on_host);

  x = v1[0];
  REQUIRE_FALSE(x.copy_constructed_on_device);
  REQUIRE_FALSE(x.copy_constructed_on_host);

  thrust::uninitialized_copy(v1.begin(), v1.end(), v2.begin());

  const size_t n_device = thrust::count_if(v2.begin(), v2.end(), is_copy_constructed_on_device{});
  const size_t n_host   = thrust::count_if(v2.begin(), v2.end(), is_copy_constructed_on_host{});
  REQUIRE(n_device == 0u);
  REQUIRE(n_host == v2.size());
}

TEST_CASE("TestUninitializedCopyNNonPODHost", "[uninitialized_copy]")
{
  using T = CopyConstructTest;

  thrust::host_vector<T> v1(5);
  thrust::host_vector<T> v2(5);

  T x;
  REQUIRE_FALSE(x.copy_constructed_on_device);
  REQUIRE_FALSE(x.copy_constructed_on_host);

  x = v1[0];
  REQUIRE_FALSE(x.copy_constructed_on_device);
  REQUIRE_FALSE(x.copy_constructed_on_host);

  thrust::uninitialized_copy_n(v1.begin(), v1.size(), v2.begin());

  const size_t n_device = thrust::count_if(v2.begin(), v2.end(), is_copy_constructed_on_device{});
  const size_t n_host   = thrust::count_if(v2.begin(), v2.end(), is_copy_constructed_on_host{});
  REQUIRE(n_device == 0u);
  REQUIRE(n_host == v2.size());
}

// https://github.com/NVIDIA/cccl/issues/723
TEST_CASE("TestUninitializedCopyNotAssignable", "[uninitialized_copy]")
{
  using T = cuda::std::pair<const int, float>;
  const thrust::host_vector<T> input{T{1, 1.5f}, T{2, 2.5f}, T{3, 3.5f}};

  UninitializedStorage<T, 3> storage;
  thrust::uninitialized_copy(input.begin(), input.end(), storage.begin());
  REQUIRE(storage.begin()[2].first == 3);
  REQUIRE(storage.begin()[2].second == 3.5f);

  UninitializedStorage<T, 3> storage_n;
  thrust::uninitialized_copy_n(input.begin(), input.size(), storage_n.begin());
  REQUIRE(storage_n.begin()[2].first == 3);
  REQUIRE(storage_n.begin()[2].second == 3.5f);

  const thrust::host_vector<T> copy(input); // NOLINT(performance-unnecessary-copy-initialization)
  REQUIRE(copy.size() == 3);
  REQUIRE(copy[2].first == 3);
}

TEST_CASE("TestUninitializedCopyDoesNotAssign", "[uninitialized_copy]")
{
  using T = AssignmentTest;
  const thrust::host_vector<T> input{T{1}, T{2}, T{3}};

  UninitializedStorage<T, 3> storage;
  thrust::uninitialized_copy(input.begin(), input.end(), storage.begin());
  for (const T& x : storage)
  {
    REQUIRE_FALSE(x.assigned);
  }
  REQUIRE(storage.begin()[2].value == 3);

  UninitializedStorage<T, 3> storage_n;
  thrust::uninitialized_copy_n(input.begin(), input.size(), storage_n.begin());
  for (const T& x : storage_n)
  {
    REQUIRE_FALSE(x.assigned);
  }

  const thrust::host_vector<T> copy(input); // NOLINT(performance-unnecessary-copy-initialization)
  for (const T& x : copy)
  {
    REQUIRE_FALSE(x.assigned);
  }
}

TEST_CASE("TestUninitializedCopyConstructsFromTheInputType", "[uninitialized_copy]")
{
  using T = ConstructFromIntTest;
  const thrust::host_vector<int> input{10, 20, 30};

  UninitializedStorage<T, 3> storage;
  thrust::uninitialized_copy(input.begin(), input.end(), storage.begin());
  REQUIRE(storage.begin()[0].value == 11);
  REQUIRE(storage.begin()[2].value == 31);

  UninitializedStorage<T, 3> storage_n;
  thrust::uninitialized_copy_n(input.begin(), input.size(), storage_n.begin());
  REQUIRE(storage_n.begin()[0].value == 11);
  REQUIRE(storage_n.begin()[2].value == 31);

  const thrust::host_vector<T> from_range(input.begin(), input.end());
  REQUIRE(from_range[0].value == 11);
  REQUIRE(from_range[2].value == 31);
}

TEST_CASE("TestUninitializedCopySinglePassInput", "[uninitialized_copy]")
{
  using T = ConstructFromIntTest;

  // a single pass input range must only be traversed once
  std::istringstream in("10 20 30");
  UninitializedStorage<T, 3> storage;
  T* end = thrust::uninitialized_copy(std::istream_iterator<int>(in), std::istream_iterator<int>(), storage.begin());
  REQUIRE(end == storage.end());
  REQUIRE(storage.begin()[0].value == 11);
  REQUIRE(storage.begin()[2].value == 31);

  std::istringstream in_n("10 20 30");
  UninitializedStorage<T, 3> storage_n;
  T* end_n = thrust::uninitialized_copy_n(std::istream_iterator<int>(in_n), 3, storage_n.begin());
  REQUIRE(end_n == storage_n.end());
  REQUIRE(storage_n.begin()[0].value == 11);
  REQUIRE(storage_n.begin()[2].value == 31);

  // a thrust::pointer output yields proxy references
  std::istringstream in_ptr("10 20 30");
  UninitializedStorage<T, 3> storage_ptr;
  const thrust::cpp::pointer<T> end_ptr = thrust::uninitialized_copy(
    std::istream_iterator<int>(in_ptr), std::istream_iterator<int>(), thrust::cpp::pointer<T>(storage_ptr.begin()));
  REQUIRE(end_ptr.get() == storage_ptr.end());
  REQUIRE(storage_ptr.begin()[0].value == 11);
  REQUIRE(storage_ptr.begin()[2].value == 31);
}

struct deleted_address_of
{
  int value; // no initializer: `thrust::default_init` only skips a trivial default constructor

  deleted_address_of() = default;

  // NOLINTNEXTLINE(modernize-use-equals-default) a trivial copy constructor would not construct each element
  _CCCL_HOST_DEVICE deleted_address_of(const deleted_address_of& other)
      : value(other.value)
  {}

  deleted_address_of& operator=(const deleted_address_of&) = default;

  void operator&() const = delete;
};

TEST_CASE("TestUninitializedCopyDeletedAddressOf", "[uninitialized_copy]")
{
  using T = deleted_address_of;

  // Elements must be constructed without their operator&
  thrust::host_vector<T> h1(2);
  thrust::host_vector<T> h2(2, thrust::default_init);
  h1[1].value = 1;
  thrust::uninitialized_copy(h1.begin(), h1.end(), h2.begin());
  REQUIRE(h2[1].value == 1);

  const thrust::device_vector<T> d1 = h1;
  thrust::device_vector<T> d2(2, thrust::default_init);
  thrust::uninitialized_copy(d1.begin(), d1.end(), d2.begin());
  REQUIRE(static_cast<T>(d2[1]).value == 1);
}
