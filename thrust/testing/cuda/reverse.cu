#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <thrust/memory.h> // IWYU pragma: keep
#include <thrust/reverse.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cstddef> // IWYU pragma: keep

#include <unittest/unittest.h>

#ifdef THRUST_TEST_DEVICE_SIDE
template <typename ExecutionPolicy, typename Iterator>
__global__ void reverse_kernel(ExecutionPolicy exec, Iterator first, Iterator last)
{
  thrust::reverse(exec, first, last);
}

template <typename ExecutionPolicy>
void TestReverseDevice(ExecutionPolicy exec)
{
  size_t n                          = 1000;
  thrust::host_vector<int> h_data   = unittest::random_integers<int>(n);
  thrust::device_vector<int> d_data = h_data;

  thrust::reverse(h_data.begin(), h_data.end());

  reverse_kernel<<<1, 1>>>(exec, raw_pointer_cast(d_data.data()), raw_pointer_cast(d_data.data() + d_data.size()));
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  REQUIRE(h_data == d_data);
};

TEST_CASE("TestReverseDeviceSeq", "[reverse]")
{
  TestReverseDevice(thrust::seq);
}

TEST_CASE("TestReverseDeviceDevice", "[reverse]")
{
  TestReverseDevice(thrust::device);
}

template <typename ExecutionPolicy, typename Iterator1, typename Iterator2>
__global__ void reverse_copy_kernel(ExecutionPolicy exec, Iterator1 first, Iterator1 last, Iterator2 result)
{
  thrust::reverse_copy(exec, first, last, result);
}

template <typename ExecutionPolicy>
void TestReverseCopyDevice(ExecutionPolicy exec)
{
  size_t n                          = 1000;
  thrust::host_vector<int> h_data   = unittest::random_integers<int>(n);
  thrust::device_vector<int> d_data = h_data;

  thrust::host_vector<int> h_result(n);
  thrust::device_vector<int> d_result(n);

  thrust::reverse_copy(h_data.begin(), h_data.end(), h_result.begin());

  reverse_copy_kernel<<<1, 1>>>(exec, d_data.begin(), d_data.end(), d_result.begin());
  cudaError_t const err = cudaDeviceSynchronize();
  REQUIRE(cudaSuccess == err);

  REQUIRE(h_result == d_result);
};

TEST_CASE("TestReverseCopyDeviceSeq", "[reverse]")
{
  TestReverseCopyDevice(thrust::seq);
}

TEST_CASE("TestReverseCopyDeviceDevice", "[reverse]")
{
  TestReverseCopyDevice(thrust::device);
}
#endif

TEST_CASE("TestReverseCudaStreams", "[reverse]")
{
  using Vector = thrust::device_vector<int>;
  Vector data{1, 2, 3, 4, 5};

  cudaStream_t s;
  REQUIRE(cudaSuccess == cudaStreamCreate(&s));

  thrust::reverse(thrust::cuda::par.on(s), data.begin(), data.end());

  REQUIRE(cudaSuccess == cudaStreamSynchronize(s));

  const Vector ref{5, 4, 3, 2, 1};

  REQUIRE(ref == data);

  REQUIRE(cudaSuccess == cudaStreamDestroy(s));
}

TEST_CASE("TestReverseCopyCudaStreams", "[reverse]")
{
  using Vector = thrust::device_vector<int>;
  Vector data{1, 2, 3, 4, 5};

  Vector result(5);

  cudaStream_t s;
  REQUIRE(cudaSuccess == cudaStreamCreate(&s));

  thrust::reverse_copy(thrust::cuda::par.on(s), data.begin(), data.end(), result.begin());

  REQUIRE(cudaSuccess == cudaStreamSynchronize(s));

  const Vector ref{5, 4, 3, 2, 1};

  REQUIRE(ref == result);

  REQUIRE(cudaSuccess == cudaStreamDestroy(s));
}
