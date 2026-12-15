#include <thrust/execution_policy.h>
#include <thrust/set_operations.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>

#include <cuda/buffer>
#include <cuda/cccl_runtime_test_helper.cuh>
#include <cuda/launch>
#include <cuda/std/functional>
#include <cuda/std/initializer_list>
#include <cuda/stream>
#include <cuda/utility>

#include <unittest/unittest.h>

#ifdef THRUST_TEST_DEVICE_SIDE
struct set_difference_by_key_kernel
{
  template <typename ExecutionPolicy,
            typename Keys1,
            typename Keys2,
            typename Values1,
            typename Values2,
            typename KeysOutput,
            typename ValuesOutput>
  __device__ void operator()(
    ExecutionPolicy exec,
    Keys1 keys1,
    Keys2 keys2,
    Values1 values1,
    Values2 values2,
    KeysOutput keys_result,
    ValuesOutput values_result) const
  {
    auto end = thrust::set_difference_by_key(
      exec,
      keys1.begin(),
      keys1.end(),
      keys2.begin(),
      keys2.end(),
      values1.begin(),
      values2.begin(),
      keys_result.begin(),
      values_result.begin());
    TEST_ASSERT_DEVICE(end.first == keys_result.end());
    TEST_ASSERT_DEVICE(end.second == values_result.end());
  }
};

template <typename ExecutionPolicy>
void TestSetDifferenceByKeyDevice(ExecutionPolicy exec)
{
  const auto device = test_runtime::current_test_device();
  cuda::stream stream{device};

  auto a_key      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{0, 2, 4, 5});
  auto b_key      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{0, 3, 3, 4, 6});
  auto a_val      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{0, 0, 0, 0});
  auto b_val      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{1, 1, 1, 1, 1});
  auto result_key = cuda::make_device_buffer<int>(stream, device, 2, cuda::no_init);
  auto result_val = cuda::make_device_buffer<int>(stream, device, 2, cuda::no_init);

  cuda::launch(
    stream,
    test_runtime::single_thread_config(),
    set_difference_by_key_kernel{},
    exec,
    a_key,
    b_key,
    a_val,
    b_val,
    result_key,
    result_val);
  stream.sync();

  test_runtime::assert_equal(stream, result_key, {2, 5});
  test_runtime::assert_equal(stream, result_val, {0, 0});
}

TEST_CASE("TestSetDifferenceByKeyDeviceSeq", "[set_difference_by_key]")
{
  TestSetDifferenceByKeyDevice(thrust::seq);
}

TEST_CASE("TestSetDifferenceByKeyDeviceDevice", "[set_difference_by_key]")
{
  TestSetDifferenceByKeyDevice(thrust::device);
}

struct set_difference_by_key_no_values2_kernel
{
  template <typename ExecutionPolicy,
            typename Keys1,
            typename Keys2,
            typename Values1,
            typename KeysOutput,
            typename ValuesOutput>
  __device__ void operator()(
    ExecutionPolicy exec, Keys1 keys1, Keys2 keys2, Values1 values1, KeysOutput keys_result, ValuesOutput values_result)
    const
  {
    const auto end = thrust::set_difference_by_key(
      exec,
      keys1.begin(),
      keys1.end(),
      keys2.begin(),
      keys2.end(),
      values1.begin(),
      keys_result.begin(),
      values_result.begin());
    TEST_ASSERT_DEVICE(end.first == keys_result.end());
    TEST_ASSERT_DEVICE(end.second == values_result.end());
  }
};

struct set_difference_by_key_no_values2_comp_kernel
{
  template <typename ExecutionPolicy,
            typename Keys1,
            typename Keys2,
            typename Values1,
            typename KeysOutput,
            typename ValuesOutput>
  __device__ void operator()(
    ExecutionPolicy exec, Keys1 keys1, Keys2 keys2, Values1 values1, KeysOutput keys_result, ValuesOutput values_result)
    const
  {
    const auto end = thrust::set_difference_by_key(
      exec,
      keys1.begin(),
      keys1.end(),
      keys2.begin(),
      keys2.end(),
      values1.begin(),
      keys_result.begin(),
      values_result.begin(),
      cuda::std::greater<int>());
    TEST_ASSERT_DEVICE(end.first == keys_result.end());
    TEST_ASSERT_DEVICE(end.second == values_result.end());
  }
};

template <typename ExecutionPolicy>
void TestSetDifferenceByKeyNoValues2Device(ExecutionPolicy exec)
{
  const auto device = test_runtime::current_test_device();
  cuda::stream stream{device};

  auto a_key      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{0, 2, 4, 5});
  auto b_key      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{0, 3, 3, 4, 6});
  auto a_val      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{10, 20, 30, 40});
  auto result_key = cuda::make_device_buffer<int>(stream, device, 2, cuda::no_init);
  auto result_val = cuda::make_device_buffer<int>(stream, device, 2, cuda::no_init);

  cuda::launch(
    stream,
    test_runtime::single_thread_config(),
    set_difference_by_key_no_values2_kernel{},
    exec,
    a_key,
    b_key,
    a_val,
    result_key,
    result_val);
  stream.sync();

  test_runtime::assert_equal(stream, result_key, {2, 5});
  test_runtime::assert_equal(stream, result_val, {20, 40});

  auto a_key_desc = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{5, 4, 2, 0});
  auto b_key_desc = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{6, 4, 3, 3, 0});

  cuda::launch(
    stream,
    test_runtime::single_thread_config(),
    set_difference_by_key_no_values2_comp_kernel{},
    exec,
    a_key_desc,
    b_key_desc,
    a_val,
    result_key,
    result_val);
  stream.sync();

  test_runtime::assert_equal(stream, result_key, {5, 2});
  test_runtime::assert_equal(stream, result_val, {10, 30});
}

TEST_CASE("TestSetDifferenceByKeyNoValues2DeviceSeq", "[set_difference_by_key]")
{
  TestSetDifferenceByKeyNoValues2Device(thrust::seq);
}

TEST_CASE("TestSetDifferenceByKeyNoValues2DeviceDevice", "[set_difference_by_key]")
{
  TestSetDifferenceByKeyNoValues2Device(thrust::device);
}

TEST_CASE("TestSetDifferenceByKeyNoValues2DeviceNoSync", "[set_difference_by_key]")
{
  TestSetDifferenceByKeyNoValues2Device(thrust::cuda::par_nosync);
}
#endif

TEST_CASE("TestSetDifferenceByKeyCudaStreams", "[set_difference_by_key]")
{
  const auto device = test_runtime::current_test_device();
  const cuda::stream stream{device};

  auto a_key      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{0, 2, 4, 5});
  auto b_key      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{0, 3, 3, 4, 6});
  auto a_val      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{0, 0, 0, 0});
  auto b_val      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{1, 1, 1, 1, 1});
  auto result_key = cuda::make_device_buffer<int>(stream, device, 2, cuda::no_init);
  auto result_val = cuda::make_device_buffer<int>(stream, device, 2, cuda::no_init);

  auto end = thrust::set_difference_by_key(
    thrust::cuda::par.on(stream.get()),
    a_key.begin(),
    a_key.end(),
    b_key.begin(),
    b_key.end(),
    a_val.begin(),
    b_val.begin(),
    result_key.begin(),
    result_val.begin());

  REQUIRE(result_key.end() == end.first);
  REQUIRE(result_val.end() == end.second);
  test_runtime::assert_equal(stream, result_key, {2, 5});
  test_runtime::assert_equal(stream, result_val, {0, 0});
}

template <typename ExecutionPolicy>
void test_set_difference_by_key_no_values2_cuda_streams(ExecutionPolicy policy)
{
  const auto device = test_runtime::current_test_device();
  const cuda::stream stream{device};

  auto a_key      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{0, 2, 4, 5});
  auto b_key      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{0, 3, 3, 4, 6});
  auto a_val      = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{10, 20, 30, 40});
  auto result_key = cuda::make_device_buffer<int>(stream, device, 2, cuda::no_init);
  auto result_val = cuda::make_device_buffer<int>(stream, device, 2, cuda::no_init);

  const auto streampolicy = policy.on(stream.get());

  const auto end = thrust::set_difference_by_key(
    streampolicy,
    a_key.begin(),
    a_key.end(),
    b_key.begin(),
    b_key.end(),
    a_val.begin(),
    result_key.begin(),
    result_val.begin());
  stream.sync();

  REQUIRE(result_key.end() == end.first);
  REQUIRE(result_val.end() == end.second);
  test_runtime::assert_equal(stream, result_key, {2, 5});
  test_runtime::assert_equal(stream, result_val, {20, 40});

  auto a_key_desc = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{5, 4, 2, 0});
  auto b_key_desc = cuda::make_device_buffer<int>(stream, device, cuda::std::initializer_list<int>{6, 4, 3, 3, 0});

  const auto end_desc = thrust::set_difference_by_key(
    streampolicy,
    a_key_desc.begin(),
    a_key_desc.end(),
    b_key_desc.begin(),
    b_key_desc.end(),
    a_val.begin(),
    result_key.begin(),
    result_val.begin(),
    cuda::std::greater<int>());
  stream.sync();

  REQUIRE(result_key.end() == end_desc.first);
  REQUIRE(result_val.end() == end_desc.second);
  test_runtime::assert_equal(stream, result_key, {5, 2});
  test_runtime::assert_equal(stream, result_val, {10, 30});
}

TEST_CASE("TestSetDifferenceByKeyNoValues2CudaStreamsSync", "[set_difference_by_key]")
{
  test_set_difference_by_key_no_values2_cuda_streams(thrust::cuda::par);
}

TEST_CASE("TestSetDifferenceByKeyNoValues2CudaStreamsNoSync", "[set_difference_by_key]")
{
  test_set_difference_by_key_no_values2_cuda_streams(thrust::cuda::par_nosync);
}
