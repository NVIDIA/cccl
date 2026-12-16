#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <thrust/reduce.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cuda/iterator> // IWYU pragma: keep

#include <cstddef> // IWYU pragma: keep

#include <unittest/unittest.h>

template <typename ExecutionPolicy, typename InputIter, typename OutputIter, typename T>
__global__ void reduce_into_kernel(ExecutionPolicy exec, InputIter first, InputIter last, OutputIter result, T init)
{
  thrust::reduce_into(exec, first, last, result, init);
}

#ifdef THRUST_TEST_DEVICE_SIDE
template <typename T, typename ExecutionPolicy>
void TestReduceIntoDevice(ExecutionPolicy exec, const size_t n)
{
  thrust::host_vector<T> h_data   = unittest::random_integers<T>(n);
  thrust::device_vector<T> d_data = h_data;

  thrust::host_vector<T> h_result(1);
  thrust::device_vector<T> d_result(1);

  T init = 13;

  thrust::reduce_into(h_data.begin(), h_data.end(), h_result.begin(), init);

  reduce_into_kernel<<<1, 1>>>(exec, d_data.begin(), d_data.end(), d_result.begin(), init);
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  REQUIRE(h_result == d_result);
}

template <typename T>
struct TestReduceIntoDeviceSeq
{
  void operator()(const size_t n)
  {
    TestReduceIntoDevice<T>(thrust::seq, n);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestReduceIntoDeviceSeq, IntegralTypes);

template <typename T>
struct TestReduceIntoDeviceDevice
{
  void operator()(const size_t n)
  {
    TestReduceIntoDevice<T>(thrust::device, n);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestReduceIntoDeviceDevice, IntegralTypes);

template <typename T>
struct TestReduceIntoDeviceNoSync
{
  void operator()(const size_t n)
  {
    TestReduceIntoDevice<T>(thrust::cuda::par_nosync, n);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestReduceIntoDeviceNoSync, IntegralTypes);
#endif

template <typename ExecutionPolicy>
void test_reduce_into_cuda_streams(ExecutionPolicy policy)
{
  using Vector = thrust::device_vector<int>;

  Vector v = {1, -2, 3};

  Vector o(1);

  cudaStream_t s;
  REQUIRE(cudaSuccess == cudaStreamCreate(&s));

  const auto streampolicy = policy.on(s);

  // no initializer
  thrust::reduce_into(streampolicy, v.begin(), v.end(), o.begin());

  REQUIRE(cudaSuccess == cudaStreamSynchronize(s));
  REQUIRE(o[0] == 2);

  // with initializer
  thrust::reduce_into(streampolicy, v.begin(), v.end(), o.begin(), 10);

  REQUIRE(cudaSuccess == cudaStreamSynchronize(s));
  REQUIRE(o[0] == 12);

  REQUIRE(cudaSuccess == cudaStreamDestroy(s));
}

TEST_CASE("TestReduceIntoCudaStreamsSync", "[reduce_into]")
{
  test_reduce_into_cuda_streams(thrust::cuda::par);
}

TEST_CASE("TestReduceIntoCudaStreamsNoSync", "[reduce_into]")
{
  test_reduce_into_cuda_streams(thrust::cuda::par_nosync);
}

#ifdef THRUST_RDC_ENABLED
TEST_CASE("TestReduceIntoLargeInput", "[reduce_into]")
{
  using T                 = unsigned long long;
  using OffsetT           = std::size_t;
  const OffsetT num_items = 1ull << 32;

  const cuda::constant_iterator<T> d_data(T{1});
  thrust::device_vector<T> d_result(1);

  reduce_into_kernel<<<1, 1>>>(thrust::device, d_data, d_data + num_items, d_result.begin(), T{});
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  REQUIRE(num_items == d_result[0]);
}
#endif
