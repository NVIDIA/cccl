#include <thrust/mismatch.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestMismatch(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: mismatch exists
  {
    const Vector a{1, 2, 3, 4, 5};
    const Vector b{1, 2, 9, 4, 5};

    auto result = thrust::mismatch(exec, a.begin(), a.end(), b.begin());
    CHECK(result.first - a.begin() == 2);
    CHECK(result.second - b.begin() == 2);
    CHECK(*result.first == 3);
    CHECK(*result.second == 9);
  }

  // Test 2: no mismatch
  {
    const Vector a{1, 2, 3, 4, 5};
    const Vector b{1, 2, 3, 4, 5};

    auto result = thrust::mismatch(exec, a.begin(), a.end(), b.begin());
    CHECK(result.first - a.begin() == 5);
    CHECK(result.second - b.begin() == 5);
  }

  // Test 3: empty range
  {
    const Vector a;
    const Vector b;

    auto result = thrust::mismatch(exec, a.begin(), a.end(), b.begin());
    CHECK(result.first - a.begin() == 0);
    CHECK(result.second - b.begin() == 0);
  }
}

void TestMismatchPar()
{
  TestMismatch(thrust::hpx::par);
}
TEST_CASE("TestMismatchPar", "[mismatch]")
{
  TestMismatchPar();
}

void TestMismatchParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestMismatch(thrust::hpx::par.on(exec));
}
TEST_CASE("TestMismatchParOnSequencedExecutor", "[mismatch]")
{
  TestMismatchParOnSequencedExecutor();
}

void TestMismatchParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestMismatch(thrust::hpx::par.on(exec));
}
TEST_CASE("TestMismatchParOnTestSyncExecutor", "[mismatch]")
{
  TestMismatchParOnTestSyncExecutor();
}

void TestMismatchParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestMismatch(thrust::hpx::par.with(acs));
}
TEST_CASE("TestMismatchParWithAutoChunkSize", "[mismatch]")
{
  TestMismatchParWithAutoChunkSize();
}

void TestMismatchParUnseq()
{
  TestMismatch(thrust::hpx::par_unseq);
}
TEST_CASE("TestMismatchParUnseq", "[mismatch]")
{
  TestMismatchParUnseq();
}

void TestMismatchParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestMismatch(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestMismatchParUnseqOnSequencedExecutor", "[mismatch]")
{
  TestMismatchParUnseqOnSequencedExecutor();
}

void TestMismatchParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestMismatch(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestMismatchParUnseqOnTestSyncExecutor", "[mismatch]")
{
  TestMismatchParUnseqOnTestSyncExecutor();
}

void TestMismatchParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestMismatch(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestMismatchParUnseqWithAutoChunkSize", "[mismatch]")
{
  TestMismatchParUnseqWithAutoChunkSize();
}

void TestMismatchSeq()
{
  TestMismatch(thrust::hpx::seq);
}
TEST_CASE("TestMismatchSeq", "[mismatch]")
{
  TestMismatchSeq();
}

void TestMismatchSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestMismatch(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestMismatchSeqOnSequencedExecutor", "[mismatch]")
{
  TestMismatchSeqOnSequencedExecutor();
}

void TestMismatchSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestMismatch(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestMismatchSeqOnTestSyncExecutor", "[mismatch]")
{
  TestMismatchSeqOnTestSyncExecutor();
}

void TestMismatchSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestMismatch(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestMismatchSeqWithAutoChunkSize", "[mismatch]")
{
  TestMismatchSeqWithAutoChunkSize();
}

void TestMismatchUnseq()
{
  TestMismatch(thrust::hpx::unseq);
}
TEST_CASE("TestMismatchUnseq", "[mismatch]")
{
  TestMismatchUnseq();
}

void TestMismatchUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestMismatch(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestMismatchUnseqOnSequencedExecutor", "[mismatch]")
{
  TestMismatchUnseqOnSequencedExecutor();
}

void TestMismatchUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestMismatch(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestMismatchUnseqOnTestSyncExecutor", "[mismatch]")
{
  TestMismatchUnseqOnTestSyncExecutor();
}

void TestMismatchUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestMismatch(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestMismatchUnseqWithAutoChunkSize", "[mismatch]")
{
  TestMismatchUnseqWithAutoChunkSize();
}
