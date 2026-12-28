// This test also covers the deprecated error code names, which must keep compiling until they are removed.
#define CCCL_IGNORE_DEPRECATED_API

#include <thrust/system_error.h>

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
#  include <thrust/system/cuda/detail/util.h>
#  include <thrust/system/cuda/error.h>
#endif // THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA

#include <cerrno>
#include <ios>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>

#include <unittest/unittest.h>

// Throwing from a function avoids warnings about unreachable code after a throw expression inside CHECK_THROWS_AS
void throw_system_error(const std::error_code& ec)
{
  throw thrust::system_error(ec);
}

TEST_CASE("system_error is a std::system_error", "[system_error]")
{
  STATIC_REQUIRE(std::is_base_of<std::system_error, thrust::system_error>::value);
  STATIC_REQUIRE(std::is_same<thrust::system_error, thrust::system::system_error>::value);

  const std::error_code ec = std::make_error_code(std::errc::invalid_argument);

  CHECK(thrust::system_error(ec).code() == ec);
  CHECK(thrust::system_error(ec, "context").code() == ec);
  CHECK(thrust::system_error(ec, std::string("context")).code() == ec);
  CHECK(thrust::system_error(EINVAL, std::generic_category()).code() == ec);
  CHECK(thrust::system_error(EINVAL, std::generic_category(), "context").code() == ec);
  CHECK(thrust::system_error(EINVAL, std::generic_category(), std::string("context")).code() == ec);

  const std::string what = thrust::system_error(ec, "context").what();
  CHECK(what.find("context") != std::string::npos);
  CHECK(what.find(ec.message()) != std::string::npos);

  CHECK_THROWS_AS(throw_system_error(ec), thrust::system_error);
  CHECK_THROWS_AS(throw_system_error(ec), std::system_error);
  CHECK_THROWS_AS(throw_system_error(ec), std::runtime_error);
}

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
TEST_CASE("cuda_category reports CUDA Runtime errors", "[system_error]")
{
  STATIC_REQUIRE(std::is_same<decltype(thrust::cuda_category()), const std::error_category&>::value);
  CHECK(&thrust::cuda_category() == &thrust::system::cuda_category());
  CHECK(std::string(thrust::cuda_category().name()) == "cuda");
  CHECK(thrust::cuda_category().message(cudaErrorMemoryAllocation).find("cudaErrorMemoryAllocation")
        != std::string::npos);

  const std::error_code ec(cudaErrorMemoryAllocation, thrust::cuda_category());
  CHECK(ec.default_error_condition() == std::error_condition(cudaErrorMemoryAllocation, thrust::cuda_category()));
  CHECK(ec != std::error_code(cudaErrorMemoryAllocation, std::generic_category()));

  try
  {
    thrust::cuda_cub::throw_on_error(cudaErrorMemoryAllocation, "context");
    FAIL("throw_on_error did not throw");
  }
  catch (const thrust::system_error& e)
  {
    CHECK(e.code() == ec);
    CHECK(e.code().value() == cudaErrorMemoryAllocation);
    const std::string what = e.what();
    CHECK(what.find("context") != std::string::npos);
    CHECK(what.find("cudaErrorMemoryAllocation") != std::string::npos);
  }
}
#endif // THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA

TEST_CASE("deprecated error code names alias the std types", "[system_error]")
{
  STATIC_REQUIRE(std::is_same<thrust::error_code, std::error_code>::value);
  STATIC_REQUIRE(std::is_same<thrust::system::error_code, std::error_code>::value);
  STATIC_REQUIRE(std::is_same<thrust::error_condition, std::error_condition>::value);
  STATIC_REQUIRE(std::is_same<thrust::system::error_condition, std::error_condition>::value);
  STATIC_REQUIRE(std::is_same<thrust::error_category, std::error_category>::value);
  STATIC_REQUIRE(std::is_same<thrust::system::error_category, std::error_category>::value);

  CHECK(&thrust::generic_category() == &std::generic_category());
  CHECK(&thrust::system::generic_category() == &std::generic_category());
  CHECK(&thrust::system_category() == &std::system_category());
  CHECK(&thrust::system::system_category() == &std::system_category());

  STATIC_REQUIRE(thrust::is_error_condition_enum<thrust::errc::errc_t>::value);
  STATIC_REQUIRE(thrust::system::is_error_condition_enum<std::errc>::value);
  STATIC_REQUIRE(!thrust::is_error_condition_enum<int>::value);
  STATIC_REQUIRE(thrust::is_error_code_enum<std::io_errc>::value);
  STATIC_REQUIRE(!thrust::system::is_error_code_enum<thrust::errc::errc_t>::value);
}

TEST_CASE("deprecated errc matches std::errc", "[system_error]")
{
  const thrust::errc::errc_t e = thrust::system::errc::invalid_argument;
  const int value              = thrust::errc::invalid_argument;
  CHECK(value == EINVAL);
  CHECK(value == static_cast<int>(std::errc::invalid_argument));
  CHECK(static_cast<int>(thrust::errc::timed_out) == static_cast<int>(std::errc::timed_out));

  const thrust::error_condition cond = e;
  CHECK(cond == std::make_error_condition(std::errc::invalid_argument));
  CHECK(cond == thrust::make_error_condition(e));
  CHECK(cond == thrust::system::make_error_condition(e));
  CHECK(thrust::make_error_code(e) == std::make_error_code(std::errc::invalid_argument));
  CHECK(thrust::system::make_error_code(e) == thrust::errc::invalid_argument);
  CHECK(std::make_error_code(std::errc::invalid_argument) == thrust::errc::invalid_argument);
  CHECK(std::make_error_code(std::errc::invalid_argument) != thrust::errc::timed_out);
}

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
TEST_CASE("deprecated cuda errc converts to std::error_code", "[system_error]")
{
  STATIC_REQUIRE(thrust::is_error_code_enum<thrust::cuda::errc::errc_t>::value);
  STATIC_REQUIRE(std::is_same<thrust::cuda::errc::errc_t, thrust::system::cuda::errc::errc_t>::value);
  STATIC_REQUIRE(std::is_same<thrust::cuda::errc::errc_t, thrust::cuda_cub::errc::errc_t>::value);

  const std::error_code expected(cudaErrorMemoryAllocation, thrust::cuda_category());

  const thrust::error_code ec = thrust::cuda::errc::memory_allocation;
  CHECK(ec == expected);
  CHECK(ec == thrust::cuda::errc::memory_allocation);
  CHECK(ec != thrust::cuda::errc::invalid_value);
  CHECK(thrust::system::make_error_code(thrust::system::cuda::errc::memory_allocation) == expected);
  CHECK(thrust::system::make_error_condition(thrust::cuda_cub::errc::memory_allocation)
        == std::error_condition(cudaErrorMemoryAllocation, thrust::cuda_category()));

  thrust::error_code assigned;
  assigned = thrust::cuda::errc::memory_allocation;
  CHECK(assigned == expected);

  CHECK(thrust::system_error(thrust::cuda::errc::memory_allocation).code() == expected);
}
#endif // THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
