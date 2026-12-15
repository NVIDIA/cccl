#include <thrust/logical.h>

#include "test_executor.h"
#include <unittest/unittest.h>

struct greater_than_zero
{
  __host__ __device__ bool operator()(int x) const
  {
    return x > 0;
  }
};

template <typename ExecutionPolicy>
void TestLogical(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test all_of
  {
    const Vector all_pos{1, 2, 3, 4};
    const Vector some_pos{1, -2, 3, -4};

    CHECK(thrust::all_of(exec, all_pos.begin(), all_pos.end(), greater_than_zero{}) == true);
    CHECK(thrust::all_of(exec, some_pos.begin(), some_pos.end(), greater_than_zero{}) == false);
  }

  // Test any_of
  {
    const Vector some_pos{1, -2, 3, -4};
    const Vector none_pos{-1, -2, -3, -4};

    CHECK(thrust::any_of(exec, some_pos.begin(), some_pos.end(), greater_than_zero{}) == true);
    CHECK(thrust::any_of(exec, none_pos.begin(), none_pos.end(), greater_than_zero{}) == false);
  }

  // Test none_of
  {
    const Vector none_pos{-1, -2, -3, -4};
    const Vector some_pos{1, -2, 3, -4};

    CHECK(thrust::none_of(exec, none_pos.begin(), none_pos.end(), greater_than_zero{}) == true);
    CHECK(thrust::none_of(exec, some_pos.begin(), some_pos.end(), greater_than_zero{}) == false);
  }

  // Test empty range
  {
    const Vector empty;
    CHECK(thrust::all_of(exec, empty.begin(), empty.end(), greater_than_zero{}) == true);
    CHECK(thrust::any_of(exec, empty.begin(), empty.end(), greater_than_zero{}) == false);
    CHECK(thrust::none_of(exec, empty.begin(), empty.end(), greater_than_zero{}) == true);
  }
}

void TestLogicalPar()
{
  TestLogical(thrust::hpx::par);
}
TEST_CASE("TestLogicalPar", "[logical]")
{
  TestLogicalPar();
}

void TestLogicalParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestLogical(thrust::hpx::par.on(exec));
}
TEST_CASE("TestLogicalParOnSequencedExecutor", "[logical]")
{
  TestLogicalParOnSequencedExecutor();
}

void TestLogicalParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestLogical(thrust::hpx::par.on(exec));
}
TEST_CASE("TestLogicalParOnTestSyncExecutor", "[logical]")
{
  TestLogicalParOnTestSyncExecutor();
}

void TestLogicalParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestLogical(thrust::hpx::par.with(acs));
}
TEST_CASE("TestLogicalParWithAutoChunkSize", "[logical]")
{
  TestLogicalParWithAutoChunkSize();
}

void TestLogicalParUnseq()
{
  TestLogical(thrust::hpx::par_unseq);
}
TEST_CASE("TestLogicalParUnseq", "[logical]")
{
  TestLogicalParUnseq();
}

void TestLogicalParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestLogical(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestLogicalParUnseqOnSequencedExecutor", "[logical]")
{
  TestLogicalParUnseqOnSequencedExecutor();
}

void TestLogicalParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestLogical(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestLogicalParUnseqOnTestSyncExecutor", "[logical]")
{
  TestLogicalParUnseqOnTestSyncExecutor();
}

void TestLogicalParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestLogical(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestLogicalParUnseqWithAutoChunkSize", "[logical]")
{
  TestLogicalParUnseqWithAutoChunkSize();
}

void TestLogicalSeq()
{
  TestLogical(thrust::hpx::seq);
}
TEST_CASE("TestLogicalSeq", "[logical]")
{
  TestLogicalSeq();
}

void TestLogicalSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestLogical(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestLogicalSeqOnSequencedExecutor", "[logical]")
{
  TestLogicalSeqOnSequencedExecutor();
}

void TestLogicalSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestLogical(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestLogicalSeqOnTestSyncExecutor", "[logical]")
{
  TestLogicalSeqOnTestSyncExecutor();
}

void TestLogicalSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestLogical(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestLogicalSeqWithAutoChunkSize", "[logical]")
{
  TestLogicalSeqWithAutoChunkSize();
}

void TestLogicalUnseq()
{
  TestLogical(thrust::hpx::unseq);
}
TEST_CASE("TestLogicalUnseq", "[logical]")
{
  TestLogicalUnseq();
}

void TestLogicalUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestLogical(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestLogicalUnseqOnSequencedExecutor", "[logical]")
{
  TestLogicalUnseqOnSequencedExecutor();
}

void TestLogicalUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestLogical(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestLogicalUnseqOnTestSyncExecutor", "[logical]")
{
  TestLogicalUnseqOnTestSyncExecutor();
}

void TestLogicalUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestLogical(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestLogicalUnseqWithAutoChunkSize", "[logical]")
{
  TestLogicalUnseqWithAutoChunkSize();
}
