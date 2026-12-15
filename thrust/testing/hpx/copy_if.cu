#include <thrust/copy.h>

#include "test_executor.h"
#include <unittest/unittest.h>

struct is_even
{
  __host__ __device__ bool operator()(int x) const
  {
    return (x % 2) == 0;
  }
};

struct is_true
{
  __host__ __device__ bool operator()(int x) const
  {
    return x != 0;
  }
};

template <typename ExecutionPolicy>
void TestCopyIf(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: copy_if without stencil
  {
    const Vector input{1, 2, 3, 4, 5, 6};
    Vector output(6, 0);

    auto out_end = thrust::copy_if(exec, input.begin(), input.end(), output.begin(), is_even{});
    CHECK(out_end - output.begin() == 3);
    CHECK(output[0] == 2);
    CHECK(output[1] == 4);
    CHECK(output[2] == 6);
  }

  // Test 2: copy_if with stencil
  {
    const Vector input{10, 20, 30, 40, 50, 60};
    const Vector stencil{1, 0, 1, 0, 1, 0};
    Vector output(6, 0);

    auto out_end = thrust::copy_if(exec, input.begin(), input.end(), stencil.begin(), output.begin(), is_true{});
    CHECK(out_end - output.begin() == 3);
    CHECK(output[0] == 10);
    CHECK(output[1] == 30);
    CHECK(output[2] == 50);
  }

  // Test 3: empty range
  {
    const Vector empty_in;
    Vector empty_out;

    auto out_end = thrust::copy_if(exec, empty_in.begin(), empty_in.end(), empty_out.begin(), is_even{});
    CHECK(out_end - empty_out.begin() == 0);
  }
}

void TestCopyIfPar()
{
  TestCopyIf(thrust::hpx::par);
}
TEST_CASE("TestCopyIfPar", "[copy_if]")
{
  TestCopyIfPar();
}

void TestCopyIfParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCopyIf(thrust::hpx::par.on(exec));
}
TEST_CASE("TestCopyIfParOnSequencedExecutor", "[copy_if]")
{
  TestCopyIfParOnSequencedExecutor();
}

void TestCopyIfParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCopyIf(thrust::hpx::par.on(exec));
}
TEST_CASE("TestCopyIfParOnTestSyncExecutor", "[copy_if]")
{
  TestCopyIfParOnTestSyncExecutor();
}

void TestCopyIfParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCopyIf(thrust::hpx::par.with(acs));
}
TEST_CASE("TestCopyIfParWithAutoChunkSize", "[copy_if]")
{
  TestCopyIfParWithAutoChunkSize();
}

void TestCopyIfParUnseq()
{
  TestCopyIf(thrust::hpx::par_unseq);
}
TEST_CASE("TestCopyIfParUnseq", "[copy_if]")
{
  TestCopyIfParUnseq();
}

void TestCopyIfParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCopyIf(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestCopyIfParUnseqOnSequencedExecutor", "[copy_if]")
{
  TestCopyIfParUnseqOnSequencedExecutor();
}

void TestCopyIfParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCopyIf(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestCopyIfParUnseqOnTestSyncExecutor", "[copy_if]")
{
  TestCopyIfParUnseqOnTestSyncExecutor();
}

void TestCopyIfParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCopyIf(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestCopyIfParUnseqWithAutoChunkSize", "[copy_if]")
{
  TestCopyIfParUnseqWithAutoChunkSize();
}

void TestCopyIfSeq()
{
  TestCopyIf(thrust::hpx::seq);
}
TEST_CASE("TestCopyIfSeq", "[copy_if]")
{
  TestCopyIfSeq();
}

void TestCopyIfSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCopyIf(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestCopyIfSeqOnSequencedExecutor", "[copy_if]")
{
  TestCopyIfSeqOnSequencedExecutor();
}

void TestCopyIfSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCopyIf(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestCopyIfSeqOnTestSyncExecutor", "[copy_if]")
{
  TestCopyIfSeqOnTestSyncExecutor();
}

void TestCopyIfSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCopyIf(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestCopyIfSeqWithAutoChunkSize", "[copy_if]")
{
  TestCopyIfSeqWithAutoChunkSize();
}

void TestCopyIfUnseq()
{
  TestCopyIf(thrust::hpx::unseq);
}
TEST_CASE("TestCopyIfUnseq", "[copy_if]")
{
  TestCopyIfUnseq();
}

void TestCopyIfUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCopyIf(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestCopyIfUnseqOnSequencedExecutor", "[copy_if]")
{
  TestCopyIfUnseqOnSequencedExecutor();
}

void TestCopyIfUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCopyIf(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestCopyIfUnseqOnTestSyncExecutor", "[copy_if]")
{
  TestCopyIfUnseqOnTestSyncExecutor();
}

void TestCopyIfUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCopyIf(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestCopyIfUnseqWithAutoChunkSize", "[copy_if]")
{
  TestCopyIfUnseqWithAutoChunkSize();
}
