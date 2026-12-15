#include <thrust/scan.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestScan(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  const Vector input{1, 3, 5, 7, 9};

  // Test inclusive_scan (without init)
  {
    Vector output(input.size());
    const Vector ref{1, 4, 9, 16, 25};

    auto iter = thrust::inclusive_scan(exec, input.begin(), input.end(), output.begin());

    CHECK(output == ref);
    CHECK(iter == output.end());
  }

  // Test inclusive_scan with custom binary op
  {
    Vector output(input.size());
    const Vector ref{1, 3, 15, 105, 945};

    auto iter = thrust::inclusive_scan(exec, input.begin(), input.end(), output.begin(), thrust::multiplies<T>());

    CHECK(output == ref);
    CHECK(iter == output.end());
  }

  // Test inclusive_scan with init
  {
    Vector output(input.size());
    const Vector ref{11, 14, 19, 26, 35};

    auto iter = thrust::inclusive_scan(exec, input.begin(), input.end(), output.begin(), (T) 10, thrust::plus<T>());

    CHECK(output == ref);
    CHECK(iter == output.end());
  }

  // Test exclusive_scan (default init 0)
  {
    Vector output(input.size());
    const Vector ref{0, 1, 4, 9, 16};

    auto iter = thrust::exclusive_scan(exec, input.begin(), input.end(), output.begin());

    CHECK(output == ref);
    CHECK(iter == output.end());
  }

  // Test exclusive_scan with custom init
  {
    Vector output(input.size());
    const Vector ref{10, 11, 14, 19, 26};

    auto iter = thrust::exclusive_scan(exec, input.begin(), input.end(), output.begin(), (T) 10);

    CHECK(output == ref);
    CHECK(iter == output.end());
  }

  // Test exclusive_scan with custom init and binary op
  {
    Vector output(input.size());
    const Vector ref{2, 2, 6, 30, 210};

    auto iter =
      thrust::exclusive_scan(exec, input.begin(), input.end(), output.begin(), (T) 2, thrust::multiplies<T>());

    CHECK(output == ref);
    CHECK(iter == output.end());
  }

  // Test empty ranges
  {
    Vector empty_in;
    Vector empty_out;

    auto iter_inc = thrust::inclusive_scan(exec, empty_in.begin(), empty_in.end(), empty_out.begin());
    CHECK(iter_inc == empty_out.end());

    auto iter_exc = thrust::exclusive_scan(exec, empty_in.begin(), empty_in.end(), empty_out.begin(), (T) 0);
    CHECK(iter_exc == empty_out.end());
  }
}

void TestScanPar()
{
  TestScan(thrust::hpx::par);
}
TEST_CASE("TestScanPar", "[scan]")
{
  TestScanPar();
}

void TestScanParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestScan(thrust::hpx::par.on(exec));
}
TEST_CASE("TestScanParOnSequencedExecutor", "[scan]")
{
  TestScanParOnSequencedExecutor();
}

void TestScanParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestScan(thrust::hpx::par.on(exec));
}
TEST_CASE("TestScanParOnTestSyncExecutor", "[scan]")
{
  TestScanParOnTestSyncExecutor();
}

void TestScanParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestScan(thrust::hpx::par.with(acs));
}
TEST_CASE("TestScanParWithAutoChunkSize", "[scan]")
{
  TestScanParWithAutoChunkSize();
}

void TestScanParUnseq()
{
  TestScan(thrust::hpx::par_unseq);
}
TEST_CASE("TestScanParUnseq", "[scan]")
{
  TestScanParUnseq();
}

void TestScanParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestScan(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestScanParUnseqOnSequencedExecutor", "[scan]")
{
  TestScanParUnseqOnSequencedExecutor();
}

void TestScanParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestScan(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestScanParUnseqOnTestSyncExecutor", "[scan]")
{
  TestScanParUnseqOnTestSyncExecutor();
}

void TestScanParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestScan(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestScanParUnseqWithAutoChunkSize", "[scan]")
{
  TestScanParUnseqWithAutoChunkSize();
}

void TestScanSeq()
{
  TestScan(thrust::hpx::seq);
}
TEST_CASE("TestScanSeq", "[scan]")
{
  TestScanSeq();
}

void TestScanSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestScan(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestScanSeqOnSequencedExecutor", "[scan]")
{
  TestScanSeqOnSequencedExecutor();
}

void TestScanSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestScan(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestScanSeqOnTestSyncExecutor", "[scan]")
{
  TestScanSeqOnTestSyncExecutor();
}

void TestScanSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestScan(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestScanSeqWithAutoChunkSize", "[scan]")
{
  TestScanSeqWithAutoChunkSize();
}

void TestScanUnseq()
{
  TestScan(thrust::hpx::unseq);
}
TEST_CASE("TestScanUnseq", "[scan]")
{
  TestScanUnseq();
}

void TestScanUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestScan(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestScanUnseqOnSequencedExecutor", "[scan]")
{
  TestScanUnseqOnSequencedExecutor();
}

void TestScanUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestScan(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestScanUnseqOnTestSyncExecutor", "[scan]")
{
  TestScanUnseqOnTestSyncExecutor();
}

void TestScanUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestScan(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestScanUnseqWithAutoChunkSize", "[scan]")
{
  TestScanUnseqWithAutoChunkSize();
}
