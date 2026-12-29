#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/reduce.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cuda/iterator> // IWYU pragma: keep

#include <cstddef> // IWYU pragma: keep

#if _CCCL_HAS_NVFP16()
#  include <cuda_fp16.h>
#endif // _CCCL_HAS_NVFP16()

#include <unittest/unittest.h>

template <typename ExecutionPolicy, typename Iterator, typename T, typename Iterator2>
__global__ void reduce_kernel(ExecutionPolicy exec, Iterator first, Iterator last, T init, Iterator2 result)
{
  *result = thrust::reduce(exec, first, last, init);
}

#ifdef THRUST_TEST_DEVICE_SIDE
template <typename T, typename ExecutionPolicy>
void TestReduceDevice(ExecutionPolicy exec, const size_t n)
{
  thrust::host_vector<T> h_data   = unittest::random_integers<T>(n);
  thrust::device_vector<T> d_data = h_data;

  thrust::device_vector<T> d_result(1);

  T init = 13;

  T h_result = thrust::reduce(h_data.begin(), h_data.end(), init);

  reduce_kernel<<<1, 1>>>(exec, d_data.begin(), d_data.end(), init, d_result.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  REQUIRE(h_result == d_result[0]);
}

template <typename T>
struct TestReduceDeviceSeq
{
  void operator()(const size_t n)
  {
    TestReduceDevice<T>(thrust::seq, n);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestReduceDeviceSeq, IntegralTypes);

template <typename T>
struct TestReduceDeviceDevice
{
  void operator()(const size_t n)
  {
    TestReduceDevice<T>(thrust::device, n);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestReduceDeviceDevice, IntegralTypes);

template <typename T>
struct TestReduceDeviceNoSync
{
  void operator()(const size_t n)
  {
    TestReduceDevice<T>(thrust::cuda::par_nosync, n);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestReduceDeviceNoSync, IntegralTypes);
#endif

template <typename ExecutionPolicy>
void test_reduce_cuda_streams(ExecutionPolicy policy)
{
  using Vector = thrust::device_vector<int>;

  Vector v(3);
  v[0] = 1;
  v[1] = -2;
  v[2] = 3;

  cudaStream_t s;
  REQUIRE(cudaSuccess == cudaStreamCreate(&s));

  const auto streampolicy = policy.on(s);

  // no initializer
  REQUIRE(thrust::reduce(streampolicy, v.begin(), v.end()) == 2);

  // with initializer
  REQUIRE(thrust::reduce(streampolicy, v.begin(), v.end(), 10) == 12);

  REQUIRE(cudaSuccess == cudaStreamDestroy(s));
}

TEST_CASE("TestReduceCudaStreamsSync", "[reduce]")
{
  test_reduce_cuda_streams(thrust::cuda::par);
}

TEST_CASE("TestReduceCudaStreamsNoSync", "[reduce]")
{
  test_reduce_cuda_streams(thrust::cuda::par_nosync);
}

#ifdef THRUST_RDC_ENABLED
TEST_CASE("TestReduceLargeInput", "[reduce]")
{
  using T                 = unsigned long long;
  using OffsetT           = std::size_t;
  const OffsetT num_items = 1ull << 32;

  const cuda::constant_iterator<T> d_data(T{1});
  thrust::device_vector<T> d_result(1);

  reduce_kernel<<<1, 1>>>(thrust::device, d_data, d_data + num_items, T{}, d_result.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  REQUIRE(num_items == d_result[0]);
}
#endif

#if _CCCL_HAS_NVFP16() && !defined(__CUDA_NO_HALF_CONVERSIONS__)
TEST_CASE("TestReduceHalfProxyToFloat", "[reduce]")
{
  thrust::device_vector<__half> input(8193, __float2half_rn(1.0f));

  REQUIRE(thrust::reduce(input.begin(), input.end(), 0.0f) == 8193.0f);
  REQUIRE(thrust::reduce(input.rbegin(), input.rend(), 0.0f) == 8193.0f);

  input[5] = __float2half_rn(0.5f);
  thrust::device_vector<int> indices{1, 3, 5};
  const auto first = thrust::make_permutation_iterator(input.begin(), indices.begin());
  REQUIRE(thrust::reduce(first, first + 3, 0.0f) == 2.5f);
}
#endif // _CCCL_HAS_NVFP16() && !defined(__CUDA_NO_HALF_CONVERSIONS__)
