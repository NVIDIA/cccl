#include <thrust/extrema.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestExtrema(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test min_element & max_element
  {
    const Vector data{5, 2, 8, 1, 9, 3};

    auto min_it = thrust::min_element(exec, data.begin(), data.end());
    CHECK(min_it - data.begin() == 3);
    CHECK(*min_it == 1);

    auto max_it = thrust::max_element(exec, data.begin(), data.end());
    CHECK(max_it - data.begin() == 4);
    CHECK(*max_it == 9);
  }

  // Test minmax_element
  {
    const Vector data{5, 2, 8, 1, 9, 3};

    auto result = thrust::minmax_element(exec, data.begin(), data.end());
    CHECK(result.first - data.begin() == 3);
    CHECK(*result.first == 1);
    CHECK(result.second - data.begin() == 4);
    CHECK(*result.second == 9);
  }

  // Test empty range
  {
    const Vector empty;
    auto min_it = thrust::min_element(exec, empty.begin(), empty.end());
    CHECK(min_it - empty.begin() == 0);

    auto max_it = thrust::max_element(exec, empty.begin(), empty.end());
    CHECK(max_it - empty.begin() == 0);

    auto result = thrust::minmax_element(exec, empty.begin(), empty.end());
    CHECK(result.first - empty.begin() == 0);
    CHECK(result.second - empty.begin() == 0);
  }
}

void TestExtremaPar()
{
  TestExtrema(thrust::hpx::par);
}
TEST_CASE("TestExtremaPar", "[extrema]")
{
  TestExtremaPar();
}

void TestExtremaParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestExtrema(thrust::hpx::par.on(exec));
}
TEST_CASE("TestExtremaParOnSequencedExecutor", "[extrema]")
{
  TestExtremaParOnSequencedExecutor();
}

void TestExtremaParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestExtrema(thrust::hpx::par.on(exec));
}
TEST_CASE("TestExtremaParOnTestSyncExecutor", "[extrema]")
{
  TestExtremaParOnTestSyncExecutor();
}

void TestExtremaParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestExtrema(thrust::hpx::par.with(acs));
}
TEST_CASE("TestExtremaParWithAutoChunkSize", "[extrema]")
{
  TestExtremaParWithAutoChunkSize();
}

void TestExtremaParUnseq()
{
  TestExtrema(thrust::hpx::par_unseq);
}
TEST_CASE("TestExtremaParUnseq", "[extrema]")
{
  TestExtremaParUnseq();
}

void TestExtremaParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestExtrema(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestExtremaParUnseqOnSequencedExecutor", "[extrema]")
{
  TestExtremaParUnseqOnSequencedExecutor();
}

void TestExtremaParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestExtrema(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestExtremaParUnseqOnTestSyncExecutor", "[extrema]")
{
  TestExtremaParUnseqOnTestSyncExecutor();
}

void TestExtremaParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestExtrema(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestExtremaParUnseqWithAutoChunkSize", "[extrema]")
{
  TestExtremaParUnseqWithAutoChunkSize();
}

void TestExtremaSeq()
{
  TestExtrema(thrust::hpx::seq);
}
TEST_CASE("TestExtremaSeq", "[extrema]")
{
  TestExtremaSeq();
}

void TestExtremaSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestExtrema(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestExtremaSeqOnSequencedExecutor", "[extrema]")
{
  TestExtremaSeqOnSequencedExecutor();
}

void TestExtremaSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestExtrema(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestExtremaSeqOnTestSyncExecutor", "[extrema]")
{
  TestExtremaSeqOnTestSyncExecutor();
}

void TestExtremaSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestExtrema(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestExtremaSeqWithAutoChunkSize", "[extrema]")
{
  TestExtremaSeqWithAutoChunkSize();
}

void TestExtremaUnseq()
{
  TestExtrema(thrust::hpx::unseq);
}
TEST_CASE("TestExtremaUnseq", "[extrema]")
{
  TestExtremaUnseq();
}

void TestExtremaUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestExtrema(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestExtremaUnseqOnSequencedExecutor", "[extrema]")
{
  TestExtremaUnseqOnSequencedExecutor();
}

void TestExtremaUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestExtrema(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestExtremaUnseqOnTestSyncExecutor", "[extrema]")
{
  TestExtremaUnseqOnTestSyncExecutor();
}

void TestExtremaUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestExtrema(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestExtremaUnseqWithAutoChunkSize", "[extrema]")
{
  TestExtremaUnseqWithAutoChunkSize();
}
