#include <thrust/detail/config.h>

#include <thrust/detail/type_traits/pointer_traits.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/detail/normal_iterator.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/memory.h>
#include <thrust/system/cpp/pointer.h>
#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
#  include <thrust/system/cuda/pointer.h>
#endif // THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA

#include <cuda/std/__memory/allocator_traits.h>
#include <cuda/std/__type_traits/is_comparable.h>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/memory>
#include <cuda/std/type_traits>
#include <cuda/std/utility>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <type_traits>

#include <unittest/unittest.h>

#ifdef __cpp_lib_concepts
static_assert(std::indirectly_writable<thrust::device_ptr<uint8_t>, uint8_t>);
#endif // __cpp_lib_concepts
static_assert(cuda::std::indirectly_writable<thrust::device_ptr<uint8_t>, uint8_t>);

TEST_CASE("TestDevicePointerManipulation", "[device_ptr]")
{
  thrust::device_vector<int> data(5);

  thrust::device_ptr<int> begin(&data[0]);
  const thrust::device_ptr<int> end(&data[0] + 5);

  REQUIRE(end - begin == 5);

  begin++;
  begin--;

  REQUIRE(end - begin == 5);

  begin += 1;
  begin -= 1;

  REQUIRE(end - begin == 5);

  begin = begin + 1;
  begin = begin - 1;

  REQUIRE(end - begin == 5);

  begin = begin + (unsigned int) 1;
  begin = begin - (unsigned int) 1;

  REQUIRE(end - begin == 5);

  begin = begin + (size_t) 1;
  begin = begin - (size_t) 1;

  REQUIRE(end - begin == 5);

  begin = begin + (ptrdiff_t) 1;
  begin = begin - (ptrdiff_t) 1;

  REQUIRE(end - begin == 5);

  begin = begin + (thrust::device_ptr<int>::difference_type) 1;
  begin = begin - (thrust::device_ptr<int>::difference_type) 1;

  REQUIRE(end - begin == 5);
}

TEST_CASE("TestMakeDevicePointer", "[device_ptr]")
{
  using T = int;

  T* raw_ptr = nullptr;

  const thrust::device_ptr<T> p0 = thrust::device_pointer_cast(raw_ptr);

  REQUIRE(thrust::raw_pointer_cast(p0) == raw_ptr);

  const thrust::device_ptr<T> p1 = thrust::device_pointer_cast(p0);

  REQUIRE(p0 == p1);
}

template <typename Vector>
void test_raw_pointer_cast()
{
  using T = typename Vector::value_type;

  Vector vec(3);

  T* first;
  T* last;

  first = thrust::raw_pointer_cast(&vec[0]);
  last  = thrust::raw_pointer_cast(&vec[3]);
  REQUIRE(last - first == 3);

  first = thrust::raw_pointer_cast(&vec.front());
  last  = thrust::raw_pointer_cast(&vec.back());
  REQUIRE(last - first == 2);

  // Do we want these to work?
  // first = thrust::raw_pointer_cast(vec.begin());
  // last  = thrust::raw_pointer_cast(vec.end());
  // ASSERT_EQUAL(last - first, 3);
}
DECLARE_VECTOR_UNITTEST(test_raw_pointer_cast);

template <typename T>
void test_device_pointer_nullptr_compatibility()
{
  thrust::device_ptr<T> p0(nullptr);

  REQUIRE(nullptr == p0);
  REQUIRE(p0 == nullptr);

  p0 = nullptr;

  REQUIRE(nullptr == p0);
  REQUIRE(p0 == nullptr);
}
DECLARE_GENERIC_UNITTEST(test_device_pointer_nullptr_compatibility);

template <typename T>
void test_device_pointer_bool_conversion()
{
  const thrust::device_ptr<T> p0(nullptr);
  auto const b = bool(p0);

  REQUIRE_FALSE(b);
}
DECLARE_GENERIC_UNITTEST(test_device_pointer_bool_conversion);

TEST_CASE("TestDevicePointerCompare", "[device_ptr]")
{
  using T1 = int;

  thrust::device_vector<T1> v1 = {42, 1337};

  { // test same element type
    using device_ptr = thrust::device_ptr<T1>;

    const device_ptr ptr1 = v1.data();
    const device_ptr ptr2 = ptr1 + 1;

    // Equality
    REQUIRE(ptr1 == ptr1);
    REQUIRE_FALSE(ptr1 != ptr1);

    REQUIRE_FALSE(ptr1 == ptr2);
    REQUIRE(ptr1 != ptr2);

    // Relations
    REQUIRE(ptr1 < ptr2);
    REQUIRE(ptr1 <= ptr2);
    REQUIRE(ptr2 > ptr1);
    REQUIRE(ptr2 >= ptr1);

    REQUIRE_FALSE(ptr2 < ptr1);
    REQUIRE_FALSE(ptr2 <= ptr1);
    REQUIRE_FALSE(ptr1 > ptr2);
    REQUIRE_FALSE(ptr1 >= ptr2);
  }

  using T2 = float;
  { // Ensure different element types are not comparable
    using device_ptr = thrust::device_ptr<T1>;
    using other_ptr  = thrust::device_ptr<T2>;

    static_assert(thrust::detail::is_pointer_system_convertible_v<device_ptr, other_ptr>);
    static_assert(!::cuda::std::__is_cpp17_equality_comparable_v<device_ptr, other_ptr>);
    static_assert(!::cuda::std::__is_cpp17_less_than_comparable_v<device_ptr, other_ptr>);
  }

  { // test different pointer types
    using device_ptr = thrust::device_ptr<T1>;
    using other_ptr =
      thrust::pointer<T1, thrust::device_system_tag, thrust::tagged_reference<T1, thrust::device_system_tag>>;
    static_assert(!::cuda::std::is_same_v<device_ptr, other_ptr>);

    const device_ptr ptr1 = v1.data();
    const other_ptr ptr2{other_ptr{thrust::raw_pointer_cast(ptr1 + 1)}};

    // Equality
    REQUIRE(ptr1 == ptr1);
    REQUIRE_FALSE(ptr1 != ptr1);

    REQUIRE_FALSE(ptr1 == ptr2);
    REQUIRE(ptr1 != ptr2);

    // Relations
    REQUIRE(ptr1 < ptr2);
    REQUIRE(ptr1 <= ptr2);
    REQUIRE(ptr2 > ptr1);
    REQUIRE(ptr2 >= ptr1);

    REQUIRE_FALSE(ptr2 < ptr1);
    REQUIRE_FALSE(ptr2 <= ptr1);
    REQUIRE_FALSE(ptr1 > ptr2);
    REQUIRE_FALSE(ptr1 >= ptr2);
  }

  { // ensure that different pointer types with different element types are not comparable
    using device_ptr = thrust::device_ptr<T1>;
    using other_ptr =
      thrust::pointer<T2, thrust::device_system_tag, thrust::tagged_reference<T1, thrust::device_system_tag>>;

    static_assert(thrust::detail::is_pointer_system_convertible_v<device_ptr, other_ptr>);
    static_assert(!::cuda::std::__is_cpp17_equality_comparable_v<device_ptr, other_ptr>);
    static_assert(!::cuda::std::__is_cpp17_less_than_comparable_v<device_ptr, other_ptr>);
  }

  // For the non-cuda backends host_system_tag and device_system_tag are comparable
#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
  { // ensure that pointers with different tags are not comparable
    using device_ptr = thrust::device_ptr<T1>;
    using other_ptr =
      thrust::pointer<T1, thrust::host_system_tag, thrust::tagged_reference<T1, thrust::host_system_tag>>;

    static_assert(!thrust::detail::is_pointer_system_convertible_v<device_ptr, other_ptr>);
    static_assert(!::cuda::std::__is_cpp17_equality_comparable_v<device_ptr, other_ptr>);
    static_assert(!::cuda::std::__is_cpp17_less_than_comparable_v<device_ptr, other_ptr>);
  }
#endif // THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA

  { // ensure that different pointers with different tags and types are not comparable
    using device_ptr = thrust::device_ptr<T1>;
    using other_ptr =
      thrust::pointer<T2, thrust::host_system_tag, thrust::tagged_reference<T1, thrust::host_system_tag>>;

    // For the non-cuda backends host_system_tag and device_system_tag are comparable
    static_assert(thrust::detail::is_pointer_system_convertible_v<device_ptr, other_ptr>
                  == (THRUST_DEVICE_SYSTEM != THRUST_DEVICE_SYSTEM_CUDA));
    static_assert(!::cuda::std::__is_cpp17_equality_comparable_v<device_ptr, other_ptr>);
    static_assert(!::cuda::std::__is_cpp17_less_than_comparable_v<device_ptr, other_ptr>);
  }
}

template <typename Vector>
void test_to_address()
{
  using T = typename Vector::value_type;

  Vector vec(3);

  T* first;
  T* last;

  first = cuda::std::to_address(&vec[0]);
  last  = cuda::std::to_address(&vec[2]);
  REQUIRE(last - first == 2);

  first = cuda::std::to_address(&vec.front());
  last  = cuda::std::to_address(&vec.back());
  REQUIRE(last - first == 2);

  first = cuda::std::to_address(vec.begin());
  last  = cuda::std::to_address(vec.end());
  REQUIRE(last - first == 3);

  // The host standard library has to agree with cuda::std::pointer_traits
  using host_traits = std::pointer_traits<typename Vector::iterator>;
  first             = host_traits::to_address(vec.begin());
  last              = host_traits::to_address(vec.end());
  REQUIRE(last - first == 3);
}
DECLARE_VECTOR_UNITTEST(test_to_address);

// The constructor of thrust pointers from a raw pointer is explicit, so pointer_traits::pointer_to has to call it
TEST_CASE("TestPointerTraitsPointerTo", "[device_ptr]")
{
  int x = 42;

  const thrust::device_ptr<int> p = cuda::std::pointer_traits<thrust::device_ptr<int>>::pointer_to(x);
  REQUIRE(p.get() == &x);

  // a pointer to const accepts a mutable object, as `pointer_to(element_type&)` does
  const thrust::device_ptr<const int> pc = cuda::std::pointer_traits<thrust::device_ptr<const int>>::pointer_to(x);
  REQUIRE(pc.get() == &x);

  // and so does an object that converts to `element_type&`
  const cuda::std::reference_wrapper<int> ref{x};
  const thrust::device_ptr<int> pr = cuda::std::pointer_traits<thrust::device_ptr<int>>::pointer_to(ref);
  REQUIRE(pr.get() == &x);

  const thrust::device_ptr<void> pv = cuda::std::pointer_traits<thrust::device_ptr<void>>::pointer_to(x);
  REQUIRE(pv.get() == static_cast<void*>(&x));

  using tagged_ptr    = thrust::pointer<int, thrust::device_system_tag>;
  const tagged_ptr tp = cuda::std::pointer_traits<tagged_ptr>::pointer_to(x);
  REQUIRE(tp.get() == &x);
}

// The host standard library uses std::pointer_traits, which has to agree with cuda::std::pointer_traits
TEST_CASE("TestHostPointerTraits", "[device_ptr]")
{
  using host_traits = std::pointer_traits<thrust::device_ptr<int>>;
  static_assert(cuda::std::is_same_v<host_traits::pointer, thrust::device_ptr<int>>);
  static_assert(cuda::std::is_same_v<host_traits::element_type, int>);
  static_assert(cuda::std::is_same_v<host_traits::difference_type, std::ptrdiff_t>);
  static_assert(cuda::std::is_same_v<host_traits::rebind<const int>, thrust::device_ptr<const int>>);
  static_assert(cuda::std::is_same_v<host_traits::rebind<void>, thrust::device_ptr<void>>);

  int x = 42;

  const thrust::device_ptr<int> p = host_traits::pointer_to(x);
  REQUIRE(p.get() == &x);
  REQUIRE(host_traits::to_address(p) == &x);

  const thrust::device_ptr<const int> pc = std::pointer_traits<thrust::device_ptr<const int>>::pointer_to(x);
  REQUIRE(pc.get() == &x);

  const std::reference_wrapper<int> ref{x};
  const thrust::device_ptr<int> pr = host_traits::pointer_to(ref);
  REQUIRE(pr.get() == &x);

  // the primary template of std::pointer_traits has no pointer_to for void
  const thrust::device_ptr<void> pv = std::pointer_traits<thrust::device_ptr<void>>::pointer_to(x);
  REQUIRE(pv.get() == static_cast<void*>(&x));

  using tagged_ptr    = thrust::pointer<int, thrust::device_system_tag>;
  const tagged_ptr tp = std::pointer_traits<tagged_ptr>::pointer_to(x);
  REQUIRE(tp.get() == &x);
  REQUIRE(std::pointer_traits<tagged_ptr>::to_address(tp) == &x);
}

// The pointer traits of a normal_iterator take the difference_type of the iterator, which is not ptrdiff_t for every
// fancy pointer
struct short_difference_ptr
{
  using iterator_category = std::random_access_iterator_tag;
  using value_type        = int;
  using difference_type   = short;
  using pointer           = int*;
  using reference         = int&;
};
using short_difference_iterator = thrust::detail::normal_iterator<short_difference_ptr>;
static_assert(cuda::std::is_same_v<cuda::std::pointer_traits<short_difference_iterator>::difference_type, short>);
static_assert(cuda::std::is_same_v<std::pointer_traits<short_difference_iterator>::difference_type, short>);

// Verify that cuda::std::pointer_traits<device_ptr<T>>::rebind produces the
// correct pointer type, not a nested struct. This is required for
// cuda::std::allocator_traits to correctly compute void_pointer when an
// allocator uses device_ptr as its pointer type (e.g. rmm::mr::thrust_allocator).
// See GitHub issue #8485.
struct device_char_allocator
{
  using value_type = char;
  using pointer    = thrust::device_ptr<char>;
  pointer allocate(std::size_t n);
  void deallocate(pointer p, std::size_t);
};

// pointer_traits::rebind should produce a pointer type, not a rebind struct.
static_assert(
  cuda::std::is_same_v<cuda::std::pointer_traits<thrust::device_ptr<char>>::rebind<void>, thrust::device_ptr<void>>,
  "pointer_traits<device_ptr<char>>::rebind<void> should be device_ptr<void>");
static_assert(
  cuda::std::is_same_v<cuda::std::pointer_traits<thrust::device_ptr<int>>::rebind<float>, thrust::device_ptr<float>>,
  "pointer_traits<device_ptr<int>>::rebind<float> should be device_ptr<float>");

// allocator_traits::void_pointer must resolve to device_ptr<void> for allocators
// whose pointer type is device_ptr<T>.
static_assert(
  cuda::std::is_same_v<cuda::std::allocator_traits<device_char_allocator>::void_pointer, thrust::device_ptr<void>>,
  "allocator_traits::void_pointer should be device_ptr<void> for device_ptr-based allocators");

// Verify that std::pointer_traits<pointer<...>>::rebind rebinds the reference
// type together with the element type. The host standard library's primary
// template only replaces the first template argument, which would keep the
// original reference type and drop cv-qualifiers added by the rebind.
// See GitHub issue #13178.
using pointer_with_tagged_reference =
  thrust::pointer<int, thrust::device_system_tag, thrust::tagged_reference<int, thrust::device_system_tag>>;
static_assert(
  std::is_same_v<
    std::pointer_traits<pointer_with_tagged_reference>::rebind<const int>,
    thrust::pointer<const int, thrust::device_system_tag, thrust::tagged_reference<const int, thrust::device_system_tag>>>,
  "std::pointer_traits<pointer with tagged_reference>::rebind<const int> should rebind the tagged_reference");
static_assert(std::is_same_v<std::pointer_traits<thrust::cpp::pointer<double>>::rebind<const double>,
                             thrust::cpp::pointer<const double>>,
              "std::pointer_traits<cpp::pointer<double>>::rebind<const double> should be cpp::pointer<const double>");
static_assert(
  std::is_same_v<std::pointer_traits<thrust::device_ptr<int>>::rebind<const int>, thrust::device_ptr<const int>>,
  "std::pointer_traits<device_ptr<int>>::rebind<const int> should be device_ptr<const int>");
#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
static_assert(
  std::is_same_v<std::pointer_traits<thrust::cuda::pointer<int>>::rebind<const int>, thrust::cuda::pointer<const int>>,
  "std::pointer_traits<cuda::pointer<int>>::rebind<const int> should be cuda::pointer<const int>");
static_assert(std::is_same_v<std::pointer_traits<thrust::cuda::universal_pointer<int>>::rebind<const int>,
                             thrust::cuda::universal_pointer<const int>>,
              "std::pointer_traits<cuda::universal_pointer<int>>::rebind<const int> should be "
              "cuda::universal_pointer<const int>");
#endif // THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA

// iterator_traits<device_ptr<T>>::pointer must be the type returned by device_ptr<T>::operator->(), instead of the
// injected class name of device_ptr's base class. Otherwise adaptors like reverse_iterator fail to compile.
// See GitHub issue #11489.
static_assert(cuda::std::is_same_v<cuda::std::iterator_traits<thrust::device_ptr<int>>::pointer, int*>);
static_assert(cuda::std::is_same_v<cuda::std::iterator_traits<thrust::device_ptr<const int>>::pointer, const int*>);
static_assert(cuda::std::is_same_v<cuda::std::iterator_traits<thrust::device_ptr<void>>::pointer, void*>);
static_assert(
  cuda::std::is_same_v<cuda::std::iterator_traits<thrust::pointer<int, thrust::device_system_tag>>::pointer, int*>);

// the remaining member types are the ones of device_ptr
static_assert(cuda::std::is_same_v<cuda::std::iterator_traits<thrust::device_ptr<int>>::value_type, int>);
static_assert(cuda::std::is_same_v<cuda::std::iterator_traits<thrust::device_ptr<int>>::difference_type, ptrdiff_t>);
static_assert(
  cuda::std::is_same_v<cuda::std::iterator_traits<thrust::device_ptr<int>>::reference, thrust::device_reference<int>>);
static_assert(cuda::std::random_access_iterator<thrust::device_ptr<int>>);

using reverse_device_ptr = cuda::std::reverse_iterator<thrust::device_ptr<int>>;
static_assert(cuda::std::is_same_v<cuda::std::iterator_traits<reverse_device_ptr>::pointer, int*>);
static_assert(cuda::std::is_same_v<decltype(cuda::std::declval<const reverse_device_ptr&>().operator->()), int*>);
