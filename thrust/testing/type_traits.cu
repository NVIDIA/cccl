// Suppress deprecations for trivial relocation traits
#define CCCL_IGNORE_DEPRECATED_API

#include <thrust/detail/config.h>

#include <thrust/complex.h> // IWYU pragma: keep
#include <thrust/detail/type_traits.h> // IWYU pragma: keep
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/iterator_traits.h> // IWYU pragma: keep
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/type_traits/is_contiguous_iterator.h>
#include <thrust/type_traits/is_trivially_relocatable.h>

#include <cuda/iterator>
#include <cuda/std/complex>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <string>

#include <unittest/unittest.h>

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
#  include <cuda_fp16.h>
#endif // THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA

TEST_CASE("TestIsContiguousIterator", "[type_traits]")
{
  using HostVector   = thrust::host_vector<int>;
  using DeviceVector = thrust::device_vector<int>;

  REQUIRE(thrust::is_contiguous_iterator_v<int*>);
  REQUIRE(cuda::std::__has_contiguous_traversal<int*>);
  REQUIRE(thrust::is_contiguous_iterator_v<thrust::device_ptr<int>>);
  REQUIRE(cuda::std::__has_cuda_std_to_address<thrust::device_ptr<int>>);

  REQUIRE(thrust::is_contiguous_iterator_v<HostVector::iterator>);
  REQUIRE(cuda::std::__has_cuda_std_to_address<HostVector::iterator>);
  REQUIRE(thrust::is_contiguous_iterator_v<HostVector::const_iterator>);
  REQUIRE(cuda::std::__has_cuda_std_to_address<HostVector::const_iterator>);

  REQUIRE(thrust::is_contiguous_iterator_v<DeviceVector::iterator>);
  REQUIRE(cuda::std::__has_cuda_std_to_address<DeviceVector::iterator>);
  REQUIRE(thrust::is_contiguous_iterator_v<DeviceVector::const_iterator>);
  REQUIRE(cuda::std::__has_cuda_std_to_address<DeviceVector::const_iterator>);

  REQUIRE(thrust::is_contiguous_iterator_v<thrust::device_ptr<int>>);

  REQUIRE(thrust::is_contiguous_iterator_v<const thrust::device_ptr<int>>);
  REQUIRE(thrust::is_contiguous_iterator_v<volatile thrust::device_ptr<int>>);
  REQUIRE(thrust::is_contiguous_iterator_v<thrust::device_ptr<int>&>);
  REQUIRE(thrust::is_contiguous_iterator_v<const thrust::device_ptr<int>&>);
  REQUIRE(thrust::is_contiguous_iterator_v<volatile thrust::device_ptr<int>&>);

  using HostIteratorTuple = cuda::std::tuple<HostVector::iterator, HostVector::iterator>;

  using ConstantIterator  = cuda::constant_iterator<int>;
  using CountingIterator  = thrust::counting_iterator<int>;
  using TransformIterator = thrust::transform_iterator<cuda::std::identity, HostVector::iterator>;
  using ZipIterator       = thrust::zip_iterator<HostIteratorTuple>;

  REQUIRE_FALSE(thrust::is_contiguous_iterator_v<ConstantIterator>);
  REQUIRE_FALSE(thrust::is_contiguous_iterator_v<CountingIterator>);
  REQUIRE_FALSE(thrust::is_contiguous_iterator_v<TransformIterator>);
  REQUIRE_FALSE(thrust::is_contiguous_iterator_v<ZipIterator>);
}

struct NonTriviallyCopyable
{
  NonTriviallyCopyable(const NonTriviallyCopyable&) {} // NOLINT(modernize-use-equals-default)
};
THRUST_PROCLAIM_TRIVIALLY_RELOCATABLE(NonTriviallyCopyable);

static_assert(!::cuda::std::is_trivially_copyable_v<NonTriviallyCopyable>);
static_assert(thrust::is_trivially_relocatable<NonTriviallyCopyable>::value);

TEST_CASE("TestTriviallyRelocatable", "[type_traits]")
{
  static_assert(thrust::is_trivially_relocatable<int>::value);
#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
  static_assert(thrust::is_trivially_relocatable<__half>::value);
  static_assert(thrust::is_trivially_relocatable<int1>::value);
  static_assert(thrust::is_trivially_relocatable<int2>::value);
  static_assert(thrust::is_trivially_relocatable<int3>::value);
  static_assert(thrust::is_trivially_relocatable<int4>::value);
#  if _CCCL_HAS_INT128()
  static_assert(thrust::is_trivially_relocatable<__int128>::value);
#  endif // _CCCL_HAS_INT128()
#endif // THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
#if _CCCL_COMPILER(GCC, >=, 7)
  static_assert(thrust::is_trivially_relocatable<thrust::complex<float>>::value);
  static_assert(thrust::is_trivially_relocatable<::cuda::std::complex<float>>::value);
  static_assert(thrust::is_trivially_relocatable<cuda::std::pair<int, thrust::complex<float>>>::value);
  static_assert(thrust::is_trivially_relocatable<::cuda::std::pair<int, ::cuda::std::complex<float>>>::value);
  static_assert(thrust::is_trivially_relocatable<cuda::std::tuple<int, thrust::complex<float>, char>>::value);
  static_assert(thrust::is_trivially_relocatable<::cuda::std::tuple<int, ::cuda::std::complex<float>, char>>::value,
                "");
#endif // _CCCL_COMPILER(GCC, >=, 7)
  static_assert(thrust::is_trivially_relocatable<
                ::cuda::std::tuple<cuda::std::pair<int, cuda::std::tuple<int, ::cuda::std::tuple<>>>,
                                   cuda::std::tuple<::cuda::std::pair<int, cuda::std::tuple<>>, int>>>::value);

  static_assert(!thrust::is_trivially_relocatable<cuda::std::pair<int, std::string>>::value);
  static_assert(!thrust::is_trivially_relocatable<::cuda::std::pair<int, std::string>>::value);
  static_assert(!thrust::is_trivially_relocatable<cuda::std::tuple<int, float, std::string>>::value);
  static_assert(!thrust::is_trivially_relocatable<::cuda::std::tuple<int, float, std::string>>::value);

  // test propagation of relocatability through pair and tuple
  static_assert(thrust::is_trivially_relocatable<NonTriviallyCopyable>::value);
  static_assert(thrust::is_trivially_relocatable<cuda::std::pair<NonTriviallyCopyable, int>>::value);
  static_assert(thrust::is_trivially_relocatable<::cuda::std::pair<NonTriviallyCopyable, int>>::value);
  static_assert(thrust::is_trivially_relocatable<cuda::std::tuple<NonTriviallyCopyable>>::value);
  static_assert(thrust::is_trivially_relocatable<::cuda::std::tuple<NonTriviallyCopyable>>::value);
}
