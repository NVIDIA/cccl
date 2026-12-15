#include <thrust/adjacent_difference.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestAdjacentDifference(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  {
    Vector input{1, 4, 6, 13, 20};
    Vector output(5);
    Vector ref{1, 3, 2, 7, 7};

    auto result = thrust::adjacent_difference(exec, input.begin(), input.end(), output.begin());

    CHECK(output == ref);
    CHECK(result == output.end());
  }
  {
    Vector input{1, 4, 6, 13, 20};
    Vector output(5);
    Vector ref{1, 5, 10, 19, 33};

    auto result = thrust::adjacent_difference(exec, input.begin(), input.end(), output.begin(), thrust::plus<T>());

    CHECK(output == ref);
    CHECK(result == output.end());
  }
}

void TestAdjacentDifferencePar()
{
  TestAdjacentDifference(thrust::hpx::par);
}
TEST_CASE("TestAdjacentDifferencePar", "[adjacent_difference]")
{
  TestAdjacentDifferencePar();
}

void TestAdjacentDifferenceParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestAdjacentDifference(thrust::hpx::par.on(exec));
}
TEST_CASE("TestAdjacentDifferenceParOnSequencedExecutor", "[adjacent_difference]")
{
  TestAdjacentDifferenceParOnSequencedExecutor();
}

void TestAdjacentDifferenceParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestAdjacentDifference(thrust::hpx::par.on(exec));
}
TEST_CASE("TestAdjacentDifferenceParOnTestSyncExecutor", "[adjacent_difference]")
{
  TestAdjacentDifferenceParOnTestSyncExecutor();
}

void TestAdjacentDifferenceParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestAdjacentDifference(thrust::hpx::par.with(acs));
}
TEST_CASE("TestAdjacentDifferenceParWithAutoChunkSize", "[adjacent_difference]")
{
  TestAdjacentDifferenceParWithAutoChunkSize();
}

void TestAdjacentDifferenceParUnseq()
{
  TestAdjacentDifference(thrust::hpx::par_unseq);
}
TEST_CASE("TestAdjacentDifferenceParUnseq", "[adjacent_difference]")
{
  TestAdjacentDifferenceParUnseq();
}

void TestAdjacentDifferenceParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestAdjacentDifference(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestAdjacentDifferenceParUnseqOnSequencedExecutor", "[adjacent_difference]")
{
  TestAdjacentDifferenceParUnseqOnSequencedExecutor();
}

void TestAdjacentDifferenceParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestAdjacentDifference(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestAdjacentDifferenceParUnseqOnTestSyncExecutor", "[adjacent_difference]")
{
  TestAdjacentDifferenceParUnseqOnTestSyncExecutor();
}

void TestAdjacentDifferenceParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestAdjacentDifference(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestAdjacentDifferenceParUnseqWithAutoChunkSize", "[adjacent_difference]")
{
  TestAdjacentDifferenceParUnseqWithAutoChunkSize();
}

void TestAdjacentDifferenceSeq()
{
  TestAdjacentDifference(thrust::hpx::seq);
}
TEST_CASE("TestAdjacentDifferenceSeq", "[adjacent_difference]")
{
  TestAdjacentDifferenceSeq();
}

void TestAdjacentDifferenceSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestAdjacentDifference(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestAdjacentDifferenceSeqOnSequencedExecutor", "[adjacent_difference]")
{
  TestAdjacentDifferenceSeqOnSequencedExecutor();
}

void TestAdjacentDifferenceSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestAdjacentDifference(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestAdjacentDifferenceSeqOnTestSyncExecutor", "[adjacent_difference]")
{
  TestAdjacentDifferenceSeqOnTestSyncExecutor();
}

void TestAdjacentDifferenceSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestAdjacentDifference(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestAdjacentDifferenceSeqWithAutoChunkSize", "[adjacent_difference]")
{
  TestAdjacentDifferenceSeqWithAutoChunkSize();
}

void TestAdjacentDifferenceUnseq()
{
  TestAdjacentDifference(thrust::hpx::unseq);
}
TEST_CASE("TestAdjacentDifferenceUnseq", "[adjacent_difference]")
{
  TestAdjacentDifferenceUnseq();
}

void TestAdjacentDifferenceUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestAdjacentDifference(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestAdjacentDifferenceUnseqOnSequencedExecutor", "[adjacent_difference]")
{
  TestAdjacentDifferenceUnseqOnSequencedExecutor();
}

void TestAdjacentDifferenceUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestAdjacentDifference(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestAdjacentDifferenceUnseqOnTestSyncExecutor", "[adjacent_difference]")
{
  TestAdjacentDifferenceUnseqOnTestSyncExecutor();
}

void TestAdjacentDifferenceUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestAdjacentDifference(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestAdjacentDifferenceUnseqWithAutoChunkSize", "[adjacent_difference]")
{
  TestAdjacentDifferenceUnseqWithAutoChunkSize();
}
