#include <thrust/equal.h>

#include "test_executor.h"
#include <unittest/unittest.h>

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_MSVC(4244 4267) // possible loss of data

template <typename ExecutionPolicy>
void TestEqual([[maybe_unused]] ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  Vector v1{5, 2, 0, 0, 0};
  Vector v2{5, 2, 0, 6, 1};

  {
    CHECK(thrust::equal(v1.begin(), v1.end(), v1.begin()) == true);
    CHECK(thrust::equal(v1.begin(), v1.end(), v2.begin()) == false);

    CHECK(thrust::equal(v1.begin(), v1.begin() + 0, v1.begin()) == true);
    CHECK(thrust::equal(v1.begin(), v1.begin() + 1, v1.begin()) == true);
    CHECK(thrust::equal(v1.begin(), v1.begin() + 3, v2.begin()) == true);
    CHECK(thrust::equal(v1.begin(), v1.begin() + 4, v2.begin()) == false);
  }
  {
    CHECK(thrust::equal(v1.begin(), v1.end(), v2.begin(), thrust::less_equal<T>()) == true);
    CHECK(thrust::equal(v1.begin(), v1.end(), v2.begin(), thrust::greater<T>()) == false);
  }
}

void TestEqualPar()
{
  TestEqual(thrust::hpx::par);
}
TEST_CASE("TestEqualPar", "[equal]")
{
  TestEqualPar();
}

void TestEqualParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestEqual(thrust::hpx::par.on(exec));
}
TEST_CASE("TestEqualParOnSequencedExecutor", "[equal]")
{
  TestEqualParOnSequencedExecutor();
}

void TestEqualParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestEqual(thrust::hpx::par.on(exec));
}
TEST_CASE("TestEqualParOnTestSyncExecutor", "[equal]")
{
  TestEqualParOnTestSyncExecutor();
}

void TestEqualParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestEqual(thrust::hpx::par.with(acs));
}
TEST_CASE("TestEqualParWithAutoChunkSize", "[equal]")
{
  TestEqualParWithAutoChunkSize();
}

void TestEqualParUnseq()
{
  TestEqual(thrust::hpx::par_unseq);
}
TEST_CASE("TestEqualParUnseq", "[equal]")
{
  TestEqualParUnseq();
}

void TestEqualParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestEqual(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestEqualParUnseqOnSequencedExecutor", "[equal]")
{
  TestEqualParUnseqOnSequencedExecutor();
}

void TestEqualParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestEqual(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestEqualParUnseqOnTestSyncExecutor", "[equal]")
{
  TestEqualParUnseqOnTestSyncExecutor();
}

void TestEqualParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestEqual(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestEqualParUnseqWithAutoChunkSize", "[equal]")
{
  TestEqualParUnseqWithAutoChunkSize();
}

void TestEqualSeq()
{
  TestEqual(thrust::hpx::seq);
}
TEST_CASE("TestEqualSeq", "[equal]")
{
  TestEqualSeq();
}

void TestEqualSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestEqual(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestEqualSeqOnSequencedExecutor", "[equal]")
{
  TestEqualSeqOnSequencedExecutor();
}

void TestEqualSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestEqual(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestEqualSeqOnTestSyncExecutor", "[equal]")
{
  TestEqualSeqOnTestSyncExecutor();
}

void TestEqualSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestEqual(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestEqualSeqWithAutoChunkSize", "[equal]")
{
  TestEqualSeqWithAutoChunkSize();
}

void TestEqualUnseq()
{
  TestEqual(thrust::hpx::unseq);
}
TEST_CASE("TestEqualUnseq", "[equal]")
{
  TestEqualUnseq();
}

void TestEqualUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestEqual(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestEqualUnseqOnSequencedExecutor", "[equal]")
{
  TestEqualUnseqOnSequencedExecutor();
}

void TestEqualUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestEqual(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestEqualUnseqOnTestSyncExecutor", "[equal]")
{
  TestEqualUnseqOnTestSyncExecutor();
}

void TestEqualUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestEqual(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestEqualUnseqWithAutoChunkSize", "[equal]")
{
  TestEqualUnseqWithAutoChunkSize();
}

_CCCL_DIAG_POP
