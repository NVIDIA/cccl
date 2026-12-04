#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cuda/std/cstdint>

#include <unittest/unittest.h>

// par_nosync allocates its temporary storage with cudaMallocAsync. With the default pool's release threshold of 0,
// every synchronization gives the freed storage back to the driver and the next call has to map it again, which
// halved the bandwidth of a repeated reduction (https://github.com/NVIDIA/cccl/issues/6559). libcu++ raises a zero
// threshold the first time it hands out the default pool, and only then, so this check needs a process in which
// `thrust::cuda::par_nosync.on(stream)` makes the first use of the default pool. Keep it the only test in this file.
TEST_CASE("TestParNoSyncOnStreamRaisesDefaultPoolReleaseThreshold", "[reduce]")
{
  int device{};
  REQUIRE(cudaSuccess == cudaGetDevice(&device));
  int pools_supported{};
  REQUIRE(cudaSuccess == cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported, device));
  if (!pools_supported)
  {
    return;
  }

  thrust::device_vector<int> v(1 << 20, 1);
  cudaStream_t s{};
  REQUIRE(cudaSuccess == cudaStreamCreate(&s));
  REQUIRE(thrust::reduce(thrust::cuda::par_nosync.on(s), v.begin(), v.end()) == (1 << 20));
  REQUIRE(cudaSuccess == cudaStreamSynchronize(s));
  REQUIRE(cudaSuccess == cudaStreamDestroy(s));

  cudaMemPool_t pool{};
  REQUIRE(cudaSuccess == cudaDeviceGetDefaultMemPool(&pool, device));
  cuda::std::uint64_t threshold{};
  REQUIRE(cudaSuccess == cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
  CHECK(threshold != 0);
}
