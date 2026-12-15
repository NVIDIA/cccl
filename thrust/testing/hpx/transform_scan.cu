#include <thrust/functional.h>
#include <thrust/transform_scan.h>

#include "test_executor.h"
#include <unittest/unittest.h>

struct negate
{
  __host__ __device__ int operator()(int x) const
  {
    return -x;
  }
};

template <typename ExecutionPolicy>
void TestTransformScan(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: transform_inclusive_scan without init
  {
    const Vector input{1, 2, 3, 4};
    Vector output(4, 0);

    auto end =
      thrust::transform_inclusive_scan(exec, input.begin(), input.end(), output.begin(), negate{}, thrust::plus<int>{});
    CHECK(end - output.begin() == 4);
    CHECK(output[0] == -1);
    CHECK(output[1] == -3);
    CHECK(output[2] == -6);
    CHECK(output[3] == -10);
  }

  // Test 2: transform_inclusive_scan with init
  {
    const Vector input{1, 2, 3, 4};
    Vector output(4, 0);

    auto end = thrust::transform_inclusive_scan(
      exec, input.begin(), input.end(), output.begin(), negate{}, 10, thrust::plus<int>{});
    CHECK(end - output.begin() == 4);
    CHECK(output[0] == 9);
    CHECK(output[1] == 7);
    CHECK(output[2] == 4);
    CHECK(output[3] == 0);
  }

  // Test 3: transform_exclusive_scan
  {
    const Vector input{1, 2, 3, 4};
    Vector output(4, 0);

    auto end = thrust::transform_exclusive_scan(
      exec, input.begin(), input.end(), output.begin(), negate{}, 0, thrust::plus<int>{});
    CHECK(end - output.begin() == 4);
    CHECK(output[0] == 0);
    CHECK(output[1] == -1);
    CHECK(output[2] == -3);
    CHECK(output[3] == -6);
  }

  // Test 4: empty range
  {
    const Vector empty;
    Vector out;

    auto end =
      thrust::transform_inclusive_scan(exec, empty.begin(), empty.end(), out.begin(), negate{}, thrust::plus<int>{});
    CHECK(end - out.begin() == 0);
  }
}

void TestTransformScanPar()
{
  TestTransformScan(thrust::hpx::par);
}
TEST_CASE("TestTransformScanPar", "[transform_scan]")
{
  TestTransformScanPar();
}

void TestTransformScanParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransformScan(thrust::hpx::par.on(exec));
}
TEST_CASE("TestTransformScanParOnSequencedExecutor", "[transform_scan]")
{
  TestTransformScanParOnSequencedExecutor();
}

void TestTransformScanParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransformScan(thrust::hpx::par.on(exec));
}
TEST_CASE("TestTransformScanParOnTestSyncExecutor", "[transform_scan]")
{
  TestTransformScanParOnTestSyncExecutor();
}

void TestTransformScanParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransformScan(thrust::hpx::par.with(acs));
}
TEST_CASE("TestTransformScanParWithAutoChunkSize", "[transform_scan]")
{
  TestTransformScanParWithAutoChunkSize();
}

void TestTransformScanParUnseq()
{
  TestTransformScan(thrust::hpx::par_unseq);
}
TEST_CASE("TestTransformScanParUnseq", "[transform_scan]")
{
  TestTransformScanParUnseq();
}

void TestTransformScanParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransformScan(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestTransformScanParUnseqOnSequencedExecutor", "[transform_scan]")
{
  TestTransformScanParUnseqOnSequencedExecutor();
}

void TestTransformScanParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransformScan(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestTransformScanParUnseqOnTestSyncExecutor", "[transform_scan]")
{
  TestTransformScanParUnseqOnTestSyncExecutor();
}

void TestTransformScanParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransformScan(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestTransformScanParUnseqWithAutoChunkSize", "[transform_scan]")
{
  TestTransformScanParUnseqWithAutoChunkSize();
}

void TestTransformScanSeq()
{
  TestTransformScan(thrust::hpx::seq);
}
TEST_CASE("TestTransformScanSeq", "[transform_scan]")
{
  TestTransformScanSeq();
}

void TestTransformScanSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransformScan(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestTransformScanSeqOnSequencedExecutor", "[transform_scan]")
{
  TestTransformScanSeqOnSequencedExecutor();
}

void TestTransformScanSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransformScan(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestTransformScanSeqOnTestSyncExecutor", "[transform_scan]")
{
  TestTransformScanSeqOnTestSyncExecutor();
}

void TestTransformScanSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransformScan(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestTransformScanSeqWithAutoChunkSize", "[transform_scan]")
{
  TestTransformScanSeqWithAutoChunkSize();
}

void TestTransformScanUnseq()
{
  TestTransformScan(thrust::hpx::unseq);
}
TEST_CASE("TestTransformScanUnseq", "[transform_scan]")
{
  TestTransformScanUnseq();
}

void TestTransformScanUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransformScan(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestTransformScanUnseqOnSequencedExecutor", "[transform_scan]")
{
  TestTransformScanUnseqOnSequencedExecutor();
}

void TestTransformScanUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransformScan(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestTransformScanUnseqOnTestSyncExecutor", "[transform_scan]")
{
  TestTransformScanUnseqOnTestSyncExecutor();
}

void TestTransformScanUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransformScan(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestTransformScanUnseqWithAutoChunkSize", "[transform_scan]")
{
  TestTransformScanUnseqWithAutoChunkSize();
}
