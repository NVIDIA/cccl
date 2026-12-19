#include <thrust/sequence.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestSequence(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: sequence default
  {
    Vector data(5, 0);
    thrust::sequence(exec, data.begin(), data.end());
    for (int i = 0; i < 5; ++i)
    {
      CHECK(data[i] == i);
    }
  }

  // Test 2: sequence with init and step
  {
    Vector data(5, 0);
    thrust::sequence(exec, data.begin(), data.end(), 10, 2);
    CHECK(data[0] == 10);
    CHECK(data[1] == 12);
    CHECK(data[2] == 14);
    CHECK(data[3] == 16);
    CHECK(data[4] == 18);
  }

  // Test 3: empty
  {
    Vector empty;
    thrust::sequence(exec, empty.begin(), empty.end());
    CHECK(empty.size() == 0);
  }
}

void TestSequencePar()
{
  TestSequence(thrust::hpx::par);
}
TEST_CASE("TestSequencePar", "[sequence]")
{
  TestSequencePar();
}

void TestSequenceParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSequence(thrust::hpx::par.on(exec));
}
TEST_CASE("TestSequenceParOnSequencedExecutor", "[sequence]")
{
  TestSequenceParOnSequencedExecutor();
}

void TestSequenceParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSequence(thrust::hpx::par.on(exec));
}
TEST_CASE("TestSequenceParOnTestSyncExecutor", "[sequence]")
{
  TestSequenceParOnTestSyncExecutor();
}

void TestSequenceParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSequence(thrust::hpx::par.with(acs));
}
TEST_CASE("TestSequenceParWithAutoChunkSize", "[sequence]")
{
  TestSequenceParWithAutoChunkSize();
}

void TestSequenceParUnseq()
{
  TestSequence(thrust::hpx::par_unseq);
}
TEST_CASE("TestSequenceParUnseq", "[sequence]")
{
  TestSequenceParUnseq();
}

void TestSequenceParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSequence(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestSequenceParUnseqOnSequencedExecutor", "[sequence]")
{
  TestSequenceParUnseqOnSequencedExecutor();
}

void TestSequenceParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSequence(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestSequenceParUnseqOnTestSyncExecutor", "[sequence]")
{
  TestSequenceParUnseqOnTestSyncExecutor();
}

void TestSequenceParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSequence(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestSequenceParUnseqWithAutoChunkSize", "[sequence]")
{
  TestSequenceParUnseqWithAutoChunkSize();
}

void TestSequenceSeq()
{
  TestSequence(thrust::hpx::seq);
}
TEST_CASE("TestSequenceSeq", "[sequence]")
{
  TestSequenceSeq();
}

void TestSequenceSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSequence(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestSequenceSeqOnSequencedExecutor", "[sequence]")
{
  TestSequenceSeqOnSequencedExecutor();
}

void TestSequenceSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSequence(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestSequenceSeqOnTestSyncExecutor", "[sequence]")
{
  TestSequenceSeqOnTestSyncExecutor();
}

void TestSequenceSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSequence(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestSequenceSeqWithAutoChunkSize", "[sequence]")
{
  TestSequenceSeqWithAutoChunkSize();
}

void TestSequenceUnseq()
{
  TestSequence(thrust::hpx::unseq);
}
TEST_CASE("TestSequenceUnseq", "[sequence]")
{
  TestSequenceUnseq();
}

void TestSequenceUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSequence(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestSequenceUnseqOnSequencedExecutor", "[sequence]")
{
  TestSequenceUnseqOnSequencedExecutor();
}

void TestSequenceUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSequence(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestSequenceUnseqOnTestSyncExecutor", "[sequence]")
{
  TestSequenceUnseqOnTestSyncExecutor();
}

void TestSequenceUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSequence(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestSequenceUnseqWithAutoChunkSize", "[sequence]")
{
  TestSequenceUnseqWithAutoChunkSize();
}
