#include <thrust/count.h>

#include "test_executor.h"
#include <unittest/unittest.h>

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_MSVC(4244 4267) // possible loss of data

template <typename ExecutionPolicy>
void TestCount([[maybe_unused]] ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  Vector data{1, 6, 1, 9, 2};

  {
    CHECK(thrust::count(data.begin(), data.end(), 0) == 0);
    CHECK(thrust::count(data.begin(), data.end(), 1) == 2);
    CHECK(thrust::count(data.begin(), data.end(), 2) == 1);
  }
  {
    auto greater_than_five = [](const T& x) {
      return x > 5;
    };
    CHECK(thrust::count_if(data.begin(), data.end(), greater_than_five) == 2);
  }
}

void TestCountPar()
{
  TestCount(thrust::hpx::par);
}
TEST_CASE("TestCountPar", "[count]")
{
  TestCountPar();
}

void TestCountParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCount(thrust::hpx::par.on(exec));
}
TEST_CASE("TestCountParOnSequencedExecutor", "[count]")
{
  TestCountParOnSequencedExecutor();
}

void TestCountParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCount(thrust::hpx::par.on(exec));
}
TEST_CASE("TestCountParOnTestSyncExecutor", "[count]")
{
  TestCountParOnTestSyncExecutor();
}

void TestCountParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCount(thrust::hpx::par.with(acs));
}
TEST_CASE("TestCountParWithAutoChunkSize", "[count]")
{
  TestCountParWithAutoChunkSize();
}

void TestCountParUnseq()
{
  TestCount(thrust::hpx::par_unseq);
}
TEST_CASE("TestCountParUnseq", "[count]")
{
  TestCountParUnseq();
}

void TestCountParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCount(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestCountParUnseqOnSequencedExecutor", "[count]")
{
  TestCountParUnseqOnSequencedExecutor();
}

void TestCountParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCount(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestCountParUnseqOnTestSyncExecutor", "[count]")
{
  TestCountParUnseqOnTestSyncExecutor();
}

void TestCountParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCount(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestCountParUnseqWithAutoChunkSize", "[count]")
{
  TestCountParUnseqWithAutoChunkSize();
}

void TestCountSeq()
{
  TestCount(thrust::hpx::seq);
}
TEST_CASE("TestCountSeq", "[count]")
{
  TestCountSeq();
}

void TestCountSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCount(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestCountSeqOnSequencedExecutor", "[count]")
{
  TestCountSeqOnSequencedExecutor();
}

void TestCountSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCount(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestCountSeqOnTestSyncExecutor", "[count]")
{
  TestCountSeqOnTestSyncExecutor();
}

void TestCountSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCount(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestCountSeqWithAutoChunkSize", "[count]")
{
  TestCountSeqWithAutoChunkSize();
}

void TestCountUnseq()
{
  TestCount(thrust::hpx::unseq);
}
TEST_CASE("TestCountUnseq", "[count]")
{
  TestCountUnseq();
}

void TestCountUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCount(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestCountUnseqOnSequencedExecutor", "[count]")
{
  TestCountUnseqOnSequencedExecutor();
}

void TestCountUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCount(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestCountUnseqOnTestSyncExecutor", "[count]")
{
  TestCountUnseqOnTestSyncExecutor();
}

void TestCountUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCount(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestCountUnseqWithAutoChunkSize", "[count]")
{
  TestCountUnseqWithAutoChunkSize();
}

_CCCL_DIAG_POP
