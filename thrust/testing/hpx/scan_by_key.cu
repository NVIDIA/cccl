#include <thrust/functional.h>
#include <thrust/scan.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestScanByKey(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  const Vector keys{0, 1, 1, 1, 0, 1, 1};
  const Vector vals{1, 2, 3, 4, 5, 6, 7};

  // Test 1: inclusive_scan_by_key
  {
    Vector output(7, 0);
    auto end = thrust::inclusive_scan_by_key(exec, keys.begin(), keys.end(), vals.begin(), output.begin());
    CHECK(end - output.begin() == 7);
    const Vector ref{1, 2, 5, 9, 5, 6, 13};
    CHECK(output == ref);
  }

  // Test 2: inclusive_scan_by_key with custom binary op
  {
    Vector output(7, 0);
    auto end = thrust::inclusive_scan_by_key(
      exec, keys.begin(), keys.end(), vals.begin(), output.begin(), thrust::equal_to<int>(), thrust::plus<int>());
    CHECK(end - output.begin() == 7);
    const Vector ref{1, 2, 5, 9, 5, 6, 13};
    CHECK(output == ref);
  }

  // Test 3: exclusive_scan_by_key with init
  {
    Vector output(7, 0);
    auto end = thrust::exclusive_scan_by_key(exec, keys.begin(), keys.end(), vals.begin(), output.begin(), 10);
    CHECK(end - output.begin() == 7);
    const Vector ref{10, 10, 12, 15, 10, 10, 16};
    CHECK(output == ref);
  }

  // Test 4: exclusive_scan_by_key default init
  {
    Vector output(7, 0);
    auto end = thrust::exclusive_scan_by_key(exec, keys.begin(), keys.end(), vals.begin(), output.begin());
    CHECK(end - output.begin() == 7);
    const Vector ref{0, 0, 2, 5, 0, 0, 6};
    CHECK(output == ref);
  }

  // Test 5: empty range
  {
    const Vector empty_keys;
    const Vector empty_vals;
    Vector empty_out;
    auto end =
      thrust::inclusive_scan_by_key(exec, empty_keys.begin(), empty_keys.end(), empty_vals.begin(), empty_out.begin());
    CHECK(end - empty_out.begin() == 0);
  }
}

void TestScanByKeyPar()
{
  TestScanByKey(thrust::hpx::par);
}
TEST_CASE("TestScanByKeyPar", "[scan_by_key]")
{
  TestScanByKeyPar();
}

void TestScanByKeyParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestScanByKey(thrust::hpx::par.on(exec));
}
TEST_CASE("TestScanByKeyParOnSequencedExecutor", "[scan_by_key]")
{
  TestScanByKeyParOnSequencedExecutor();
}

void TestScanByKeyParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestScanByKey(thrust::hpx::par.on(exec));
}
TEST_CASE("TestScanByKeyParOnTestSyncExecutor", "[scan_by_key]")
{
  TestScanByKeyParOnTestSyncExecutor();
}

void TestScanByKeyParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestScanByKey(thrust::hpx::par.with(acs));
}
TEST_CASE("TestScanByKeyParWithAutoChunkSize", "[scan_by_key]")
{
  TestScanByKeyParWithAutoChunkSize();
}

void TestScanByKeyParUnseq()
{
  TestScanByKey(thrust::hpx::par_unseq);
}
TEST_CASE("TestScanByKeyParUnseq", "[scan_by_key]")
{
  TestScanByKeyParUnseq();
}

void TestScanByKeyParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestScanByKey(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestScanByKeyParUnseqOnSequencedExecutor", "[scan_by_key]")
{
  TestScanByKeyParUnseqOnSequencedExecutor();
}

void TestScanByKeyParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestScanByKey(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestScanByKeyParUnseqOnTestSyncExecutor", "[scan_by_key]")
{
  TestScanByKeyParUnseqOnTestSyncExecutor();
}

void TestScanByKeyParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestScanByKey(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestScanByKeyParUnseqWithAutoChunkSize", "[scan_by_key]")
{
  TestScanByKeyParUnseqWithAutoChunkSize();
}

void TestScanByKeySeq()
{
  TestScanByKey(thrust::hpx::seq);
}
TEST_CASE("TestScanByKeySeq", "[scan_by_key]")
{
  TestScanByKeySeq();
}

void TestScanByKeySeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestScanByKey(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestScanByKeySeqOnSequencedExecutor", "[scan_by_key]")
{
  TestScanByKeySeqOnSequencedExecutor();
}

void TestScanByKeySeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestScanByKey(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestScanByKeySeqOnTestSyncExecutor", "[scan_by_key]")
{
  TestScanByKeySeqOnTestSyncExecutor();
}

void TestScanByKeySeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestScanByKey(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestScanByKeySeqWithAutoChunkSize", "[scan_by_key]")
{
  TestScanByKeySeqWithAutoChunkSize();
}

void TestScanByKeyUnseq()
{
  TestScanByKey(thrust::hpx::unseq);
}
TEST_CASE("TestScanByKeyUnseq", "[scan_by_key]")
{
  TestScanByKeyUnseq();
}

void TestScanByKeyUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestScanByKey(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestScanByKeyUnseqOnSequencedExecutor", "[scan_by_key]")
{
  TestScanByKeyUnseqOnSequencedExecutor();
}

void TestScanByKeyUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestScanByKey(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestScanByKeyUnseqOnTestSyncExecutor", "[scan_by_key]")
{
  TestScanByKeyUnseqOnTestSyncExecutor();
}

void TestScanByKeyUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestScanByKey(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestScanByKeyUnseqWithAutoChunkSize", "[scan_by_key]")
{
  TestScanByKeyUnseqWithAutoChunkSize();
}
