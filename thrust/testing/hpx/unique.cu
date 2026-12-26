#include <thrust/unique.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestUnique(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: unique with default predicate
  {
    Vector data{11, 11, 12, 20, 21, 21, 31, 31, 37};
    auto new_last = thrust::unique(exec, data.begin(), data.end());
    CHECK(new_last - data.begin() == 6);
    CHECK(data[0] == 11);
    CHECK(data[1] == 12);
    CHECK(data[2] == 20);
    CHECK(data[3] == 21);
    CHECK(data[4] == 31);
    CHECK(data[5] == 37);
  }

  // Test 2: unique_copy
  {
    const Vector data{11, 11, 12, 20, 21, 21, 31, 31, 37};
    Vector out(6, 0);
    auto out_end = thrust::unique_copy(exec, data.begin(), data.end(), out.begin());
    CHECK(out_end - out.begin() == 6);
    CHECK(out[0] == 11);
    CHECK(out[1] == 12);
    CHECK(out[2] == 20);
    CHECK(out[3] == 21);
    CHECK(out[4] == 31);
    CHECK(out[5] == 37);
  }

  // Test 3: unique_count
  {
    const Vector data{11, 11, 12, 20, 21, 21, 31, 31, 37};
    CHECK(thrust::unique_count(exec, data.begin(), data.end()) == 6);
  }

  // Test 4: empty range
  {
    Vector empty;
    auto new_last = thrust::unique(exec, empty.begin(), empty.end());
    CHECK(new_last - empty.begin() == 0);
  }
}

void TestUniquePar()
{
  TestUnique(thrust::hpx::par);
}
TEST_CASE("TestUniquePar", "[unique]")
{
  TestUniquePar();
}

void TestUniqueParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUnique(thrust::hpx::par.on(exec));
}
TEST_CASE("TestUniqueParOnSequencedExecutor", "[unique]")
{
  TestUniqueParOnSequencedExecutor();
}

void TestUniqueParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUnique(thrust::hpx::par.on(exec));
}
TEST_CASE("TestUniqueParOnTestSyncExecutor", "[unique]")
{
  TestUniqueParOnTestSyncExecutor();
}

void TestUniqueParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUnique(thrust::hpx::par.with(acs));
}
TEST_CASE("TestUniqueParWithAutoChunkSize", "[unique]")
{
  TestUniqueParWithAutoChunkSize();
}

void TestUniqueParUnseq()
{
  TestUnique(thrust::hpx::par_unseq);
}
TEST_CASE("TestUniqueParUnseq", "[unique]")
{
  TestUniqueParUnseq();
}

void TestUniqueParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUnique(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestUniqueParUnseqOnSequencedExecutor", "[unique]")
{
  TestUniqueParUnseqOnSequencedExecutor();
}

void TestUniqueParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUnique(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestUniqueParUnseqOnTestSyncExecutor", "[unique]")
{
  TestUniqueParUnseqOnTestSyncExecutor();
}

void TestUniqueParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUnique(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestUniqueParUnseqWithAutoChunkSize", "[unique]")
{
  TestUniqueParUnseqWithAutoChunkSize();
}

void TestUniqueSeq()
{
  TestUnique(thrust::hpx::seq);
}
TEST_CASE("TestUniqueSeq", "[unique]")
{
  TestUniqueSeq();
}

void TestUniqueSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUnique(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestUniqueSeqOnSequencedExecutor", "[unique]")
{
  TestUniqueSeqOnSequencedExecutor();
}

void TestUniqueSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUnique(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestUniqueSeqOnTestSyncExecutor", "[unique]")
{
  TestUniqueSeqOnTestSyncExecutor();
}

void TestUniqueSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUnique(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestUniqueSeqWithAutoChunkSize", "[unique]")
{
  TestUniqueSeqWithAutoChunkSize();
}

void TestUniqueUnseq()
{
  TestUnique(thrust::hpx::unseq);
}
TEST_CASE("TestUniqueUnseq", "[unique]")
{
  TestUniqueUnseq();
}

void TestUniqueUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUnique(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestUniqueUnseqOnSequencedExecutor", "[unique]")
{
  TestUniqueUnseqOnSequencedExecutor();
}

void TestUniqueUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUnique(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestUniqueUnseqOnTestSyncExecutor", "[unique]")
{
  TestUniqueUnseqOnTestSyncExecutor();
}

void TestUniqueUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUnique(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestUniqueUnseqWithAutoChunkSize", "[unique]")
{
  TestUniqueUnseqWithAutoChunkSize();
}
