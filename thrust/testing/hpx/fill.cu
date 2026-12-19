#include <thrust/fill.h>

#include "test_executor.h"
#include <unittest/unittest.h>

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_MSVC(4244 4267) // possible loss of data

template <typename ExecutionPolicy>
void TestFill([[maybe_unused]] ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  Vector ref{1, 1, 1, 1, 1};

  {
    Vector v{0, 1, 2, 3, 4};

    thrust::fill(v.begin(), v.end(), (T) 1);

    CHECK(v == ref);
  }
  {
    Vector v{0, 1, 2, 3, 4};

    thrust::fill_n(v.begin(), v.size(), (T) 1);

    CHECK(v == ref);
  }
}

void TestFillPar()
{
  TestFill(thrust::hpx::par);
}
TEST_CASE("TestFillPar", "[fill]")
{
  TestFillPar();
}

void TestFillParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestFill(thrust::hpx::par.on(exec));
}
TEST_CASE("TestFillParOnSequencedExecutor", "[fill]")
{
  TestFillParOnSequencedExecutor();
}

void TestFillParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestFill(thrust::hpx::par.on(exec));
}
TEST_CASE("TestFillParOnTestSyncExecutor", "[fill]")
{
  TestFillParOnTestSyncExecutor();
}

void TestFillParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestFill(thrust::hpx::par.with(acs));
}
TEST_CASE("TestFillParWithAutoChunkSize", "[fill]")
{
  TestFillParWithAutoChunkSize();
}

void TestFillParUnseq()
{
  TestFill(thrust::hpx::par_unseq);
}
TEST_CASE("TestFillParUnseq", "[fill]")
{
  TestFillParUnseq();
}

void TestFillParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestFill(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestFillParUnseqOnSequencedExecutor", "[fill]")
{
  TestFillParUnseqOnSequencedExecutor();
}

void TestFillParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestFill(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestFillParUnseqOnTestSyncExecutor", "[fill]")
{
  TestFillParUnseqOnTestSyncExecutor();
}

void TestFillParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestFill(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestFillParUnseqWithAutoChunkSize", "[fill]")
{
  TestFillParUnseqWithAutoChunkSize();
}

void TestFillSeq()
{
  TestFill(thrust::hpx::seq);
}
TEST_CASE("TestFillSeq", "[fill]")
{
  TestFillSeq();
}

void TestFillSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestFill(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestFillSeqOnSequencedExecutor", "[fill]")
{
  TestFillSeqOnSequencedExecutor();
}

void TestFillSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestFill(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestFillSeqOnTestSyncExecutor", "[fill]")
{
  TestFillSeqOnTestSyncExecutor();
}

void TestFillSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestFill(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestFillSeqWithAutoChunkSize", "[fill]")
{
  TestFillSeqWithAutoChunkSize();
}

void TestFillUnseq()
{
  TestFill(thrust::hpx::unseq);
}
TEST_CASE("TestFillUnseq", "[fill]")
{
  TestFillUnseq();
}

void TestFillUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestFill(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestFillUnseqOnSequencedExecutor", "[fill]")
{
  TestFillUnseqOnSequencedExecutor();
}

void TestFillUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestFill(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestFillUnseqOnTestSyncExecutor", "[fill]")
{
  TestFillUnseqOnTestSyncExecutor();
}

void TestFillUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestFill(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestFillUnseqWithAutoChunkSize", "[fill]")
{
  TestFillUnseqWithAutoChunkSize();
}

_CCCL_DIAG_POP
