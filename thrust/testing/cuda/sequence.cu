#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/sequence.h>
#include <thrust/system/cuda/execution_policy.h>

#if _CCCL_HAS_NVFP16()
#  include <cuda_fp16.h>
#endif // _CCCL_HAS_NVFP16()

#include <unittest/unittest.h>

#ifdef THRUST_TEST_DEVICE_SIDE
template <typename ExecutionPolicy, typename Iterator>
__global__ void sequence_kernel(ExecutionPolicy exec, Iterator first, Iterator last)
{
  thrust::sequence(exec, first, last);
}

template <typename ExecutionPolicy, typename Iterator, typename T>
__global__ void sequence_kernel(ExecutionPolicy exec, Iterator first, Iterator last, T init)
{
  thrust::sequence(exec, first, last, init);
}

template <typename ExecutionPolicy, typename Iterator, typename T>
__global__ void sequence_kernel(ExecutionPolicy exec, Iterator first, Iterator last, T init, T step)
{
  thrust::sequence(exec, first, last, init, step);
}

template <typename ExecutionPolicy>
void TestSequenceDevice(ExecutionPolicy exec)
{
  thrust::device_vector<int> v(5);

  sequence_kernel<<<1, 1>>>(exec, v.begin(), v.end());
  {
    cudaError_t const err = cudaDeviceSynchronize();
    REQUIRE(cudaSuccess == err);
  }

  thrust::device_vector<int> ref{0, 1, 2, 3, 4};
  REQUIRE(v == ref);

  sequence_kernel<<<1, 1>>>(exec, v.begin(), v.end(), 10);
  {
    cudaError_t const err = cudaDeviceSynchronize();
    REQUIRE(cudaSuccess == err);
  }

  ref = {10, 11, 12, 13, 14};
  REQUIRE(v == ref);

  sequence_kernel<<<1, 1>>>(exec, v.begin(), v.end(), 10, 2);
  {
    cudaError_t const err = cudaDeviceSynchronize();
    REQUIRE(cudaSuccess == err);
  }

  ref = {10, 12, 14, 16, 18};
  REQUIRE(v == ref);
}

TEST_CASE("TestSequenceDeviceSeq", "[sequence]")
{
  TestSequenceDevice(thrust::seq);
}

TEST_CASE("TestSequenceDeviceDevice", "[sequence]")
{
  TestSequenceDevice(thrust::device);
}
#endif

TEST_CASE("TestSequenceCudaStreams", "[sequence]")
{
  using Vector = thrust::device_vector<int>;

  Vector v(5);

  cudaStream_t s;
  REQUIRE(cudaSuccess == cudaStreamCreate(&s));

  thrust::sequence(thrust::cuda::par.on(s), v.begin(), v.end());
  REQUIRE(cudaSuccess == cudaStreamSynchronize(s));

  Vector ref{0, 1, 2, 3, 4};
  REQUIRE(v == ref);

  thrust::sequence(thrust::cuda::par.on(s), v.begin(), v.end(), 10);
  REQUIRE(cudaSuccess == cudaStreamSynchronize(s));

  ref = {10, 11, 12, 13, 14};
  REQUIRE(v == ref);

  thrust::sequence(thrust::cuda::par.on(s), v.begin(), v.end(), 10, 2);
  REQUIRE(cudaSuccess == cudaStreamSynchronize(s));

  ref = {10, 12, 14, 16, 18};
  REQUIRE(v == ref);

  REQUIRE(cudaSuccess == cudaStreamDestroy(s));
}

#if _CCCL_HAS_NVFP16()
TEST_CASE("TestSequenceHalfIntegerIndex", "[sequence]")
{
  thrust::device_vector<__half> output(65521);
  const auto one = __float2half_rn(1.0f);

  // A zero step still produces the initial value when the index overflows half.
  thrust::sequence(output.begin(), output.end(), one, __float2half_rn(0.0f));
  REQUIRE(__half2float(output.back()) == 1.0f);

  thrust::sequence(output.begin(), output.end(), one, __float2half_rn(0.5f));
  REQUIRE(__half2float(output.back()) == 32768.0f);

  // The float FMA rounds 2049 + 2^-24 to 2049, which rounds to the even half value 2048.
  thrust::sequence(output.begin(), output.begin() + 2050, __float2half_rn(0x1p-24f), one);
  REQUIRE(__half2float(output[2049]) == 2048.0f);

  // Rounding the product before adding -16384 would give 1008/1024 instead of 1009/1024.
  thrust::sequence(output.begin(), output.begin() + 16370, __float2half_rn(-16384.0f), __float2half_rn(0x1.004p0f));
  REQUIRE(__half2float(output[16369]) == 1009.0f / 1024.0f);

  thrust::sequence(output.begin(), output.begin() + 3, __float2half_rn(-65504.0f), __float2half_rn(65504.0f));
  REQUIRE(__half2float(output[2]) == 65504.0f);
}
#endif // _CCCL_HAS_NVFP16()
