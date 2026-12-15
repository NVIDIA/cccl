#include <thrust/copy.h>

#include "test_executor.h"
#include <unittest/unittest.h>

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_MSVC(4244 4267) // possible loss of data

template <typename ExecutionPolicy>
void TestCopy(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  Vector ref{0, 1, 2, 3, 4};

  {
    Vector v{1, 1, 1, 1, 1};

    thrust::copy(ref.cbegin(), ref.cend(), v.begin());

    CHECK(v == ref);
  }
  {
    Vector v{1, 1, 1, 1, 1};

    thrust::copy_n(ref.cbegin(), ref.size(), v.begin());

    CHECK(v == ref);
  }
}

void TestCopyPar()
{
  TestCopy(thrust::hpx::par);
}
TEST_CASE("TestCopyPar", "[copy]")
{
  TestCopyPar();
}

void TestCopyParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCopy(thrust::hpx::par.on(exec));
}
TEST_CASE("TestCopyParOnSequencedExecutor", "[copy]")
{
  TestCopyParOnSequencedExecutor();
}

void TestCopyParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCopy(thrust::hpx::par.on(exec));
}
TEST_CASE("TestCopyParOnTestSyncExecutor", "[copy]")
{
  TestCopyParOnTestSyncExecutor();
}

void TestCopyParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCopy(thrust::hpx::par.with(acs));
}
TEST_CASE("TestCopyParWithAutoChunkSize", "[copy]")
{
  TestCopyParWithAutoChunkSize();
}

void TestCopyParUnseq()
{
  TestCopy(thrust::hpx::par_unseq);
}
TEST_CASE("TestCopyParUnseq", "[copy]")
{
  TestCopyParUnseq();
}

void TestCopyParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCopy(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestCopyParUnseqOnSequencedExecutor", "[copy]")
{
  TestCopyParUnseqOnSequencedExecutor();
}

void TestCopyParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCopy(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestCopyParUnseqOnTestSyncExecutor", "[copy]")
{
  TestCopyParUnseqOnTestSyncExecutor();
}

void TestCopyParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCopy(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestCopyParUnseqWithAutoChunkSize", "[copy]")
{
  TestCopyParUnseqWithAutoChunkSize();
}

void TestCopySeq()
{
  TestCopy(thrust::hpx::seq);
}
TEST_CASE("TestCopySeq", "[copy]")
{
  TestCopySeq();
}

void TestCopySeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCopy(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestCopySeqOnSequencedExecutor", "[copy]")
{
  TestCopySeqOnSequencedExecutor();
}

void TestCopySeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCopy(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestCopySeqOnTestSyncExecutor", "[copy]")
{
  TestCopySeqOnTestSyncExecutor();
}

void TestCopySeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCopy(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestCopySeqWithAutoChunkSize", "[copy]")
{
  TestCopySeqWithAutoChunkSize();
}

void TestCopyUnseq()
{
  TestCopy(thrust::hpx::unseq);
}
TEST_CASE("TestCopyUnseq", "[copy]")
{
  TestCopyUnseq();
}

void TestCopyUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestCopy(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestCopyUnseqOnSequencedExecutor", "[copy]")
{
  TestCopyUnseqOnSequencedExecutor();
}

void TestCopyUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestCopy(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestCopyUnseqOnTestSyncExecutor", "[copy]")
{
  TestCopyUnseqOnTestSyncExecutor();
}

void TestCopyUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestCopy(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestCopyUnseqWithAutoChunkSize", "[copy]")
{
  TestCopyUnseqWithAutoChunkSize();
}

_CCCL_DIAG_POP
