#include <thrust/reduce.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestReduce(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  Vector v{1, -2, 3};

  // no initializer
  CHECK(thrust::reduce(exec, v.begin(), v.end()) == 2);

  // with initializer
  CHECK(thrust::reduce(exec, v.begin(), v.end(), (T) 10) == 12);
}

void TestReducePar()
{
  TestReduce(thrust::hpx::par);
}
TEST_CASE("TestReducePar", "[reduce]")
{
  TestReducePar();
}

void TestReduceParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReduce(thrust::hpx::par.on(exec));
}
TEST_CASE("TestReduceParOnSequencedExecutor", "[reduce]")
{
  TestReduceParOnSequencedExecutor();
}

void TestReduceParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReduce(thrust::hpx::par.on(exec));
}
TEST_CASE("TestReduceParOnTestSyncExecutor", "[reduce]")
{
  TestReduceParOnTestSyncExecutor();
}

void TestReduceParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReduce(thrust::hpx::par.with(acs));
}
TEST_CASE("TestReduceParWithAutoChunkSize", "[reduce]")
{
  TestReduceParWithAutoChunkSize();
}

void TestReduceParUnseq()
{
  TestReduce(thrust::hpx::par_unseq);
}
TEST_CASE("TestReduceParUnseq", "[reduce]")
{
  TestReduceParUnseq();
}

void TestReduceParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReduce(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestReduceParUnseqOnSequencedExecutor", "[reduce]")
{
  TestReduceParUnseqOnSequencedExecutor();
}

void TestReduceParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReduce(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestReduceParUnseqOnTestSyncExecutor", "[reduce]")
{
  TestReduceParUnseqOnTestSyncExecutor();
}

void TestReduceParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReduce(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestReduceParUnseqWithAutoChunkSize", "[reduce]")
{
  TestReduceParUnseqWithAutoChunkSize();
}

void TestReduceSeq()
{
  TestReduce(thrust::hpx::seq);
}
TEST_CASE("TestReduceSeq", "[reduce]")
{
  TestReduceSeq();
}

void TestReduceSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReduce(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestReduceSeqOnSequencedExecutor", "[reduce]")
{
  TestReduceSeqOnSequencedExecutor();
}

void TestReduceSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReduce(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestReduceSeqOnTestSyncExecutor", "[reduce]")
{
  TestReduceSeqOnTestSyncExecutor();
}

void TestReduceSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReduce(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestReduceSeqWithAutoChunkSize", "[reduce]")
{
  TestReduceSeqWithAutoChunkSize();
}

void TestReduceUnseq()
{
  TestReduce(thrust::hpx::unseq);
}
TEST_CASE("TestReduceUnseq", "[reduce]")
{
  TestReduceUnseq();
}

void TestReduceUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReduce(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestReduceUnseqOnSequencedExecutor", "[reduce]")
{
  TestReduceUnseqOnSequencedExecutor();
}

void TestReduceUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReduce(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestReduceUnseqOnTestSyncExecutor", "[reduce]")
{
  TestReduceUnseqOnTestSyncExecutor();
}

void TestReduceUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReduce(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestReduceUnseqWithAutoChunkSize", "[reduce]")
{
  TestReduceUnseqWithAutoChunkSize();
}
