#include <thrust/detail/config.h>

#include <thrust/detail/execute_with_allocator_fwd.h>
#include <thrust/execution_policy.h>
#include <thrust/mr/allocator.h>
#include <thrust/mr/memory_resource.h>
#include <thrust/system/cpp/execution_policy.h>
#include <thrust/system/detail/sequential/execution_policy.h>
#include <thrust/system/omp/detail/execution_policy.h>
#include <thrust/system/tbb/detail/execution_policy.h>

#include <cuda/std/cstddef>

#include <cstddef>
#include <memory>

#include <unittest/unittest.h>

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
#  include <thrust/system/cuda/execution_policy.h>
#endif

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_HPX || THRUST_HOST_SYSTEM == THRUST_HOST_SYSTEM_HPX
#  include <thrust/system/hpx/execution_policy.h>
#endif

template <typename T>
struct test_allocator_t
{};

test_allocator_t<int> test_allocator             = test_allocator_t<int>();
const test_allocator_t<int> const_test_allocator = test_allocator_t<int>();

struct test_memory_resource_t final : thrust::mr::memory_resource<>
{
  void* do_allocate(std::size_t size, std::size_t) override
  {
    return reinterpret_cast<void*>(size); // NOLINT(performance-no-int-to-ptr)
  }

  void do_deallocate(void* ptr, std::size_t size, std::size_t) override
  {
    REQUIRE(ptr == reinterpret_cast<void*>(size)); // NOLINT(performance-no-int-to-ptr)
  }
} test_memory_resource;

template <typename Policy, template <typename> class CRTPBase>
struct policy_info
{
  using policy = Policy;

  template <template <typename, template <typename> class> class Template, typename Argument>
  struct apply_base_second
  {
    using type _CCCL_NODEBUG = Template<Argument, CRTPBase>;
  };
};

template <typename PolicyInfo>
struct TestAllocatorAttachment
{
  template <typename Expected, typename T>
  static void assert_correct(T)
  {
    REQUIRE(::cuda::std::is_same_v<
            T,
            typename PolicyInfo::template apply_base_second<thrust::detail::execute_with_allocator, Expected>::type>);
  }

  template <typename ExpectedResource, typename T>
  static void assert_npa_correct(T)
  {
    REQUIRE(::cuda::std::is_same_v<T,
                                   typename PolicyInfo::template apply_base_second<
                                     thrust::detail::execute_with_allocator,
                                     thrust::mr::allocator<cuda::std::max_align_t, ExpectedResource>>::type>);
  }

  template <typename Policy>
  void test_temporary_allocation_valid(Policy policy)
  {
    using thrust::detail::get_temporary_buffer;

    return_temporary_buffer(policy, get_temporary_buffer<int>(policy, 123).first, 123);
  }

  void operator()()
  {
    typename PolicyInfo::policy policy; // NOLINT(misc-const-correctness)

    // test correctness of attachment
    assert_correct<test_allocator_t<int>>(policy(test_allocator_t<int>()));
    assert_correct<test_allocator_t<int>&>(policy(test_allocator));
    assert_correct<test_allocator_t<int>>(policy(const_test_allocator));

    assert_npa_correct<test_memory_resource_t>(policy(&test_memory_resource));

    // test whether the resulting policy is actually usable
    // a real allocator is necessary here, unlike above
    std::allocator<int> alloc;
    const std::allocator<int> const_alloc;

    test_temporary_allocation_valid(policy(std::allocator<int>()));
    test_temporary_allocation_valid(policy(alloc));
    test_temporary_allocation_valid(policy(const_alloc));
    test_temporary_allocation_valid(policy(&test_memory_resource));
  }
};

using sequential_info = policy_info<thrust::detail::seq_t, thrust::system::detail::sequential::execution_policy>;
using cpp_par_info    = policy_info<thrust::system::cpp::detail::par_t, thrust::system::cpp::execution_policy>;
using omp_par_info    = policy_info<thrust::system::omp::detail::par_t, thrust::system::omp::execution_policy>;
using tbb_par_info    = policy_info<thrust::system::tbb::detail::par_t, thrust::system::tbb::execution_policy>;

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
using cuda_par_info = policy_info<thrust::system::cuda::detail::par_t, thrust::cuda_cub::execute_on_stream_base>;
#endif

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_HPX || THRUST_HOST_SYSTEM == THRUST_HOST_SYSTEM_HPX
using hpx_par_info = policy_info<thrust::system::hpx::detail::par_t, thrust::system::hpx::execution_policy>;
#endif

using test_types =
  unittest::type_list<sequential_info,
#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
                      cuda_par_info,
#endif
#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_HPX || THRUST_HOST_SYSTEM == THRUST_HOST_SYSTEM_HPX
                      hpx_par_info,
#endif
                      cpp_par_info,
                      omp_par_info,
                      tbb_par_info>;
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestAllocatorAttachment, test_types);
