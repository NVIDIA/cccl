#include <thrust/swap.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestSwapRanges(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: non-empty swap_ranges
  {
    Vector v1{1, 2, 3};
    Vector v2{4, 5, 6};

    auto res = thrust::swap_ranges(exec, v1.begin(), v1.end(), v2.begin());
    CHECK(res - v2.begin() == 3);

    CHECK(v1[0] == 4);
    CHECK(v1[1] == 5);
    CHECK(v1[2] == 6);

    CHECK(v2[0] == 1);
    CHECK(v2[1] == 2);
    CHECK(v2[2] == 3);
  }

  // Test 2: empty swap_ranges
  {
    Vector empty1;
    Vector empty2;

    auto res = thrust::swap_ranges(exec, empty1.begin(), empty1.end(), empty2.begin());
    CHECK(res - empty2.begin() == 0);
  }
}

void TestSwapRangesPar()
{
  TestSwapRanges(thrust::hpx::par);
}
TEST_CASE("TestSwapRangesPar", "[swap_ranges]")
{
  TestSwapRangesPar();
}

void TestSwapRangesParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSwapRanges(thrust::hpx::par.on(exec));
}
TEST_CASE("TestSwapRangesParOnSequencedExecutor", "[swap_ranges]")
{
  TestSwapRangesParOnSequencedExecutor();
}

void TestSwapRangesParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSwapRanges(thrust::hpx::par.on(exec));
}
TEST_CASE("TestSwapRangesParOnTestSyncExecutor", "[swap_ranges]")
{
  TestSwapRangesParOnTestSyncExecutor();
}

void TestSwapRangesParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSwapRanges(thrust::hpx::par.with(acs));
}
TEST_CASE("TestSwapRangesParWithAutoChunkSize", "[swap_ranges]")
{
  TestSwapRangesParWithAutoChunkSize();
}

void TestSwapRangesParUnseq()
{
  TestSwapRanges(thrust::hpx::par_unseq);
}
TEST_CASE("TestSwapRangesParUnseq", "[swap_ranges]")
{
  TestSwapRangesParUnseq();
}

void TestSwapRangesParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSwapRanges(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestSwapRangesParUnseqOnSequencedExecutor", "[swap_ranges]")
{
  TestSwapRangesParUnseqOnSequencedExecutor();
}

void TestSwapRangesParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSwapRanges(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestSwapRangesParUnseqOnTestSyncExecutor", "[swap_ranges]")
{
  TestSwapRangesParUnseqOnTestSyncExecutor();
}

void TestSwapRangesParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSwapRanges(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestSwapRangesParUnseqWithAutoChunkSize", "[swap_ranges]")
{
  TestSwapRangesParUnseqWithAutoChunkSize();
}

void TestSwapRangesSeq()
{
  TestSwapRanges(thrust::hpx::seq);
}
TEST_CASE("TestSwapRangesSeq", "[swap_ranges]")
{
  TestSwapRangesSeq();
}

void TestSwapRangesSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSwapRanges(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestSwapRangesSeqOnSequencedExecutor", "[swap_ranges]")
{
  TestSwapRangesSeqOnSequencedExecutor();
}

void TestSwapRangesSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSwapRanges(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestSwapRangesSeqOnTestSyncExecutor", "[swap_ranges]")
{
  TestSwapRangesSeqOnTestSyncExecutor();
}

void TestSwapRangesSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSwapRanges(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestSwapRangesSeqWithAutoChunkSize", "[swap_ranges]")
{
  TestSwapRangesSeqWithAutoChunkSize();
}

void TestSwapRangesUnseq()
{
  TestSwapRanges(thrust::hpx::unseq);
}
TEST_CASE("TestSwapRangesUnseq", "[swap_ranges]")
{
  TestSwapRangesUnseq();
}

void TestSwapRangesUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSwapRanges(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestSwapRangesUnseqOnSequencedExecutor", "[swap_ranges]")
{
  TestSwapRangesUnseqOnSequencedExecutor();
}

void TestSwapRangesUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSwapRanges(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestSwapRangesUnseqOnTestSyncExecutor", "[swap_ranges]")
{
  TestSwapRangesUnseqOnTestSyncExecutor();
}

void TestSwapRangesUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSwapRanges(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestSwapRangesUnseqWithAutoChunkSize", "[swap_ranges]")
{
  TestSwapRangesUnseqWithAutoChunkSize();
}
