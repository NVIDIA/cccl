#include <thrust/uninitialized_fill.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestUninitializedFill(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: uninitialized_fill
  {
    Vector v(5, 0);
    thrust::uninitialized_fill(exec, v.begin(), v.end(), 7);
    const Vector ref(5, 7);
    CHECK(v == ref);
  }

  // Test 2: uninitialized_fill_n
  {
    Vector v(5, 0);
    auto end = thrust::uninitialized_fill_n(exec, v.begin(), 3, 9);
    CHECK(end - v.begin() == 3);
    CHECK(v[0] == 9);
    CHECK(v[1] == 9);
    CHECK(v[2] == 9);
    CHECK(v[3] == 0);
    CHECK(v[4] == 0);
  }

  // Test 3: empty
  {
    Vector v;
    thrust::uninitialized_fill(exec, v.begin(), v.end(), 42);
    CHECK(v.size() == 0);
  }
}

void TestUninitializedFillPar()
{
  TestUninitializedFill(thrust::hpx::par);
}
TEST_CASE("TestUninitializedFillPar", "[uninitialized_fill]")
{
  TestUninitializedFillPar();
}

void TestUninitializedFillParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUninitializedFill(thrust::hpx::par.on(exec));
}
TEST_CASE("TestUninitializedFillParOnSequencedExecutor", "[uninitialized_fill]")
{
  TestUninitializedFillParOnSequencedExecutor();
}

void TestUninitializedFillParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUninitializedFill(thrust::hpx::par.on(exec));
}
TEST_CASE("TestUninitializedFillParOnTestSyncExecutor", "[uninitialized_fill]")
{
  TestUninitializedFillParOnTestSyncExecutor();
}

void TestUninitializedFillParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUninitializedFill(thrust::hpx::par.with(acs));
}
TEST_CASE("TestUninitializedFillParWithAutoChunkSize", "[uninitialized_fill]")
{
  TestUninitializedFillParWithAutoChunkSize();
}

void TestUninitializedFillParUnseq()
{
  TestUninitializedFill(thrust::hpx::par_unseq);
}
TEST_CASE("TestUninitializedFillParUnseq", "[uninitialized_fill]")
{
  TestUninitializedFillParUnseq();
}

void TestUninitializedFillParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUninitializedFill(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestUninitializedFillParUnseqOnSequencedExecutor", "[uninitialized_fill]")
{
  TestUninitializedFillParUnseqOnSequencedExecutor();
}

void TestUninitializedFillParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUninitializedFill(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestUninitializedFillParUnseqOnTestSyncExecutor", "[uninitialized_fill]")
{
  TestUninitializedFillParUnseqOnTestSyncExecutor();
}

void TestUninitializedFillParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUninitializedFill(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestUninitializedFillParUnseqWithAutoChunkSize", "[uninitialized_fill]")
{
  TestUninitializedFillParUnseqWithAutoChunkSize();
}

void TestUninitializedFillSeq()
{
  TestUninitializedFill(thrust::hpx::seq);
}
TEST_CASE("TestUninitializedFillSeq", "[uninitialized_fill]")
{
  TestUninitializedFillSeq();
}

void TestUninitializedFillSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUninitializedFill(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestUninitializedFillSeqOnSequencedExecutor", "[uninitialized_fill]")
{
  TestUninitializedFillSeqOnSequencedExecutor();
}

void TestUninitializedFillSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUninitializedFill(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestUninitializedFillSeqOnTestSyncExecutor", "[uninitialized_fill]")
{
  TestUninitializedFillSeqOnTestSyncExecutor();
}

void TestUninitializedFillSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUninitializedFill(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestUninitializedFillSeqWithAutoChunkSize", "[uninitialized_fill]")
{
  TestUninitializedFillSeqWithAutoChunkSize();
}

void TestUninitializedFillUnseq()
{
  TestUninitializedFill(thrust::hpx::unseq);
}
TEST_CASE("TestUninitializedFillUnseq", "[uninitialized_fill]")
{
  TestUninitializedFillUnseq();
}

void TestUninitializedFillUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUninitializedFill(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestUninitializedFillUnseqOnSequencedExecutor", "[uninitialized_fill]")
{
  TestUninitializedFillUnseqOnSequencedExecutor();
}

void TestUninitializedFillUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUninitializedFill(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestUninitializedFillUnseqOnTestSyncExecutor", "[uninitialized_fill]")
{
  TestUninitializedFillUnseqOnTestSyncExecutor();
}

void TestUninitializedFillUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUninitializedFill(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestUninitializedFillUnseqWithAutoChunkSize", "[uninitialized_fill]")
{
  TestUninitializedFillUnseqWithAutoChunkSize();
}
