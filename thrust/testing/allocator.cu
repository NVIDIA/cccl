#include <thrust/detail/config.h>

#include <thrust/device_allocator.h>
#include <thrust/device_malloc_allocator.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/system/cpp/execution_policy.h>
#include <thrust/system/cpp/vector.h>

#include <cuda/std/__memory/allocator_traits.h>
#include <cuda/std/memory>
#include <cuda/std/type_traits>

#include <nv/target>

#include <cstddef>
#include <memory>

#include <unittest/unittest.h>

// WAR NVIDIA/cccl#1731
// Some tests miscompile for non-CUDA backends on MSVC 2017 and 2019 (though 2022 is fine).
// This is due to a bug in the compiler that breaks __THRUST_DEFINE_HAS_MEMBER_FUNCTION.
#if defined(_MSC_VER) && _MSC_VER <= 1929 && THRUST_DEVICE_SYSTEM != THRUST_DEVICE_SYSTEM_CUDA
#  define WAR_BUG_1731
#endif

// The needs_copy_construct_via_allocator trait depends on has_member_function:
#ifndef WAR_BUG_1731

template <typename T>
struct my_allocator_with_custom_construct1 : thrust::device_malloc_allocator<T>
{
  my_allocator_with_custom_construct1() = default;

  _CCCL_HOST_DEVICE void construct(T* p)
  {
    *p = 13;
  }
};

template <typename T>
void test_allocator_custom_default_construct(size_t n)
{
  const thrust::device_vector<T> ref(n, 13);
  const thrust::device_vector<T, my_allocator_with_custom_construct1<T>> vec(n);

  REQUIRE(ref == vec);
}
DECLARE_VARIABLE_UNITTEST(test_allocator_custom_default_construct);

template <typename T>
struct my_allocator_with_custom_construct2 : thrust::device_malloc_allocator<T>
{
  my_allocator_with_custom_construct2() = default;

  template <typename Arg>
  _CCCL_HOST_DEVICE void construct(T* p, const Arg&)
  {
    *p = 13;
  }
};

template <typename T>
void test_allocator_custom_copy_construct(size_t n)
{
  const thrust::device_vector<T> ref(n, 13);
  thrust::device_vector<T> copy_from(n, 7);
  const thrust::device_vector<T, my_allocator_with_custom_construct2<T>> vec(copy_from.begin(), copy_from.end());

  REQUIRE(ref == vec);
}
DECLARE_VARIABLE_UNITTEST(test_allocator_custom_copy_construct);

#endif // !WAR_BUG_1731

// The has_member_destroy trait depends on has_member_function:
#ifndef WAR_BUG_1731

template <typename T>
struct my_allocator_with_custom_destroy
{
  // This is only used with thrust::cpp::vector:
  using system_type = thrust::cpp::tag;

  using value_type      = T;
  using reference       = T&;
  using const_reference = const T&;

  static bool g_state;

  _CCCL_HOST my_allocator_with_custom_destroy() {} // NOLINT(modernize-use-equals-default)

  _CCCL_HOST my_allocator_with_custom_destroy(const my_allocator_with_custom_destroy& other)
      : use_me_to_alloc(other.use_me_to_alloc)
  {}

  _CCCL_HOST ~my_allocator_with_custom_destroy() {} // NOLINT(modernize-use-equals-default)

  _CCCL_HOST_DEVICE void destroy(T*) noexcept
  {
    NV_IF_TARGET(NV_IS_HOST, (g_state = true;));
  }

  value_type* allocate(std::ptrdiff_t n)
  {
    return use_me_to_alloc.allocate(n);
  }

  void deallocate(value_type* ptr, std::ptrdiff_t n) noexcept
  {
    use_me_to_alloc.deallocate(ptr, n);
  }

  bool operator==(const my_allocator_with_custom_destroy&) const
  {
    return true;
  }

  bool operator!=(const my_allocator_with_custom_destroy& other) const
  {
    return !(*this == other);
  }

  using is_always_equal = ::cuda::std::true_type;

  // use composition rather than inheritance
  // to avoid inheriting std::allocator's member
  // function destroy
  std::allocator<T> use_me_to_alloc;
};

template <typename T>
bool my_allocator_with_custom_destroy<T>::g_state = false;

template <typename T>
void test_allocator_custom_destroy(size_t n)
{
  my_allocator_with_custom_destroy<T>::g_state = false;

  {
    const thrust::cpp::vector<T, my_allocator_with_custom_destroy<T>> vec(n);
  } // destroy everything

  // state should only be true when there are values to destroy:
  REQUIRE((n > 0) == my_allocator_with_custom_destroy<T>::g_state);
}
DECLARE_VARIABLE_UNITTEST(test_allocator_custom_destroy);

struct deleted_address_of
{
  int value;

  _CCCL_HOST_DEVICE deleted_address_of& operator=(int v)
  {
    value = v;
    return *this;
  }

  void operator&() const = delete;
};

TEST_CASE("TestAllocatorCustomConstructAndDestroyDeletedAddressOf", "[allocator]")
{
  using T = deleted_address_of;

  // Elements must be passed to the allocator without their operator&
  const thrust::device_vector<T, my_allocator_with_custom_construct1<T>> default_constructed(2);
  REQUIRE(static_cast<T>(default_constructed[1]).value == 13);

  const thrust::device_vector<T, my_allocator_with_custom_construct2<T>> fill_constructed(2, T{7});
  REQUIRE(static_cast<T>(fill_constructed[1]).value == 13);

  const thrust::device_vector<T> source(2, T{7});
  const thrust::device_vector<T, my_allocator_with_custom_construct2<T>> copy_constructed(source.begin(), source.end());
  REQUIRE(static_cast<T>(copy_constructed[1]).value == 13);

  my_allocator_with_custom_destroy<T>::g_state = false;
  {
    const thrust::cpp::vector<T, my_allocator_with_custom_destroy<T>> destroyed(2);
  }
  REQUIRE(my_allocator_with_custom_destroy<T>::g_state);
}

#endif // !WAR_BUG_1731

template <typename T>
struct my_minimal_allocator
{
  using value_type = T;

  // XXX ideally, we shouldn't require these two aliases
  using reference       = T&;
  using const_reference = const T&;

  _CCCL_HOST my_minimal_allocator() {} // NOLINT(modernize-use-equals-default)

  _CCCL_HOST my_minimal_allocator(const my_minimal_allocator& other)
      : use_me_to_alloc(other.use_me_to_alloc)
  {}

  _CCCL_HOST ~my_minimal_allocator() {} // NOLINT(modernize-use-equals-default)

  value_type* allocate(std::ptrdiff_t n)
  {
    return use_me_to_alloc.allocate(n);
  }

  void deallocate(value_type* ptr, std::ptrdiff_t n) noexcept
  {
    use_me_to_alloc.deallocate(ptr, n);
  }

  std::allocator<T> use_me_to_alloc;
};

template <typename T>
void test_allocator_minimal(size_t n)
{
  thrust::cpp::vector<int, my_minimal_allocator<int>> vec(n, 13);

  // XXX copy to h_vec because ASSERT_EQUAL doesn't know about cpp::vector
  const thrust::host_vector<int> h_vec(vec.begin(), vec.end());
  const thrust::host_vector<int> ref(n, 13);

  REQUIRE(ref == h_vec);
}
DECLARE_VARIABLE_UNITTEST(test_allocator_minimal);

TEST_CASE("TestAllocatorTraitsRebind", "[allocator]")
{
  REQUIRE(::cuda::std::is_same_v<
          typename cuda::std::allocator_traits<thrust::device_malloc_allocator<int>>::template rebind_traits<float>,
          typename cuda::std::allocator_traits<thrust::device_malloc_allocator<float>>>);

  REQUIRE(::cuda::std::is_same_v<
          typename cuda::std::allocator_traits<my_minimal_allocator<int>>::template rebind_traits<float>,
          typename cuda::std::allocator_traits<my_minimal_allocator<float>>>);
}

TEST_CASE("TestAllocatorTraitsRebindCpp11", "[allocator]")
{
  REQUIRE(::cuda::std::is_same_v<
          typename cuda::std::allocator_traits<thrust::device_malloc_allocator<int>>::template rebind_alloc<float>,
          thrust::device_malloc_allocator<float>>);

  REQUIRE(
    ::cuda::std::is_same_v<typename cuda::std::allocator_traits<my_minimal_allocator<int>>::template rebind_alloc<float>,
                           my_minimal_allocator<float>>);

  REQUIRE(::cuda::std::is_same_v<
          typename cuda::std::allocator_traits<thrust::device_malloc_allocator<int>>::template rebind_traits<float>,
          typename cuda::std::allocator_traits<thrust::device_malloc_allocator<float>>>);

  REQUIRE(::cuda::std::is_same_v<
          typename cuda::std::allocator_traits<my_minimal_allocator<int>>::template rebind_traits<float>,
          typename cuda::std::allocator_traits<my_minimal_allocator<float>>>);
}

TEST_CASE("TestPolicyWithVoidAllocator", "[allocator]")
{
  thrust::device_vector<int> v(1000);
  thrust::sequence(v.begin(), v.end());

  const thrust::device_allocator<void> alloc;
  REQUIRE(thrust::reduce(thrust::device(alloc), v.begin(), v.end()) == 499500);

  thrust::sort(thrust::device(alloc), v.begin(), v.end(), ::cuda::std::greater<int>());
  REQUIRE(v[0] == 999);
  REQUIRE(v[999] == 0);
}
