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
TEST_CASE("TestReducePar", "[transform_reduce]")
{
  TestReducePar();
}

void TestReduceParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReduce(thrust::hpx::par.on(exec));
}
TEST_CASE("TestReduceParOnSequencedExecutor", "[transform_reduce]")
{
  TestReduceParOnSequencedExecutor();
}

void TestReduceParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReduce(thrust::hpx::par.on(exec));
}
TEST_CASE("TestReduceParOnTestSyncExecutor", "[transform_reduce]")
{
  TestReduceParOnTestSyncExecutor();
}

void TestReduceParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReduce(thrust::hpx::par.with(acs));
}
TEST_CASE("TestReduceParWithAutoChunkSize", "[transform_reduce]")
{
  TestReduceParWithAutoChunkSize();
}

void TestReduceParUnseq()
{
  TestReduce(thrust::hpx::par_unseq);
}
TEST_CASE("TestReduceParUnseq", "[transform_reduce]")
{
  TestReduceParUnseq();
}

void TestReduceParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReduce(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestReduceParUnseqOnSequencedExecutor", "[transform_reduce]")
{
  TestReduceParUnseqOnSequencedExecutor();
}

void TestReduceParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReduce(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestReduceParUnseqOnTestSyncExecutor", "[transform_reduce]")
{
  TestReduceParUnseqOnTestSyncExecutor();
}

void TestReduceParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReduce(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestReduceParUnseqWithAutoChunkSize", "[transform_reduce]")
{
  TestReduceParUnseqWithAutoChunkSize();
}

void TestReduceSeq()
{
  TestReduce(thrust::hpx::seq);
}
TEST_CASE("TestReduceSeq", "[transform_reduce]")
{
  TestReduceSeq();
}

void TestReduceSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReduce(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestReduceSeqOnSequencedExecutor", "[transform_reduce]")
{
  TestReduceSeqOnSequencedExecutor();
}

void TestReduceSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReduce(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestReduceSeqOnTestSyncExecutor", "[transform_reduce]")
{
  TestReduceSeqOnTestSyncExecutor();
}

void TestReduceSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReduce(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestReduceSeqWithAutoChunkSize", "[transform_reduce]")
{
  TestReduceSeqWithAutoChunkSize();
}

void TestReduceUnseq()
{
  TestReduce(thrust::hpx::unseq);
}
TEST_CASE("TestReduceUnseq", "[transform_reduce]")
{
  TestReduceUnseq();
}

void TestReduceUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReduce(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestReduceUnseqOnSequencedExecutor", "[transform_reduce]")
{
  TestReduceUnseqOnSequencedExecutor();
}

void TestReduceUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReduce(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestReduceUnseqOnTestSyncExecutor", "[transform_reduce]")
{
  TestReduceUnseqOnTestSyncExecutor();
}

void TestReduceUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReduce(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestReduceUnseqWithAutoChunkSize", "[transform_reduce]")
{
  TestReduceUnseqWithAutoChunkSize();
}
