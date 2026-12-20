#include <thrust/functional.h>
#include <thrust/transform_reduce.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestTransformReduce(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  Vector v{1, -2, 3};

  CHECK(thrust::transform_reduce(exec, v.begin(), v.end(), thrust::negate<T>{}, T{0}, thrust::plus<T>{}) == -2);

  CHECK(thrust::transform_reduce(exec, v.begin(), v.end(), thrust::negate<T>{}, T{10}, thrust::plus<T>{}) == 8);
}

void TestTransformReducePar()
{
  TestTransformReduce(thrust::hpx::par);
}
TEST_CASE("TestTransformReducePar", "[transform_reduce]")
{
  TestTransformReducePar();
}

void TestTransformReduceParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransformReduce(thrust::hpx::par.on(exec));
}
TEST_CASE("TestTransformReduceParOnSequencedExecutor", "[transform_reduce]")
{
  TestTransformReduceParOnSequencedExecutor();
}

void TestTransformReduceParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransformReduce(thrust::hpx::par.on(exec));
}
TEST_CASE("TestTransformReduceParOnTestSyncExecutor", "[transform_reduce]")
{
  TestTransformReduceParOnTestSyncExecutor();
}

void TestTransformReduceParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransformReduce(thrust::hpx::par.with(acs));
}
TEST_CASE("TestTransformReduceParWithAutoChunkSize", "[transform_reduce]")
{
  TestTransformReduceParWithAutoChunkSize();
}

void TestTransformReduceParUnseq()
{
  TestTransformReduce(thrust::hpx::par_unseq);
}
TEST_CASE("TestTransformReduceParUnseq", "[transform_reduce]")
{
  TestTransformReduceParUnseq();
}

void TestTransformReduceParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransformReduce(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestTransformReduceParUnseqOnSequencedExecutor", "[transform_reduce]")
{
  TestTransformReduceParUnseqOnSequencedExecutor();
}

void TestTransformReduceParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransformReduce(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestTransformReduceParUnseqOnTestSyncExecutor", "[transform_reduce]")
{
  TestTransformReduceParUnseqOnTestSyncExecutor();
}

void TestTransformReduceParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransformReduce(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestTransformReduceParUnseqWithAutoChunkSize", "[transform_reduce]")
{
  TestTransformReduceParUnseqWithAutoChunkSize();
}

void TestTransformReduceSeq()
{
  TestTransformReduce(thrust::hpx::seq);
}
TEST_CASE("TestTransformReduceSeq", "[transform_reduce]")
{
  TestTransformReduceSeq();
}

void TestTransformReduceSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransformReduce(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestTransformReduceSeqOnSequencedExecutor", "[transform_reduce]")
{
  TestTransformReduceSeqOnSequencedExecutor();
}

void TestTransformReduceSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransformReduce(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestTransformReduceSeqOnTestSyncExecutor", "[transform_reduce]")
{
  TestTransformReduceSeqOnTestSyncExecutor();
}

void TestTransformReduceSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransformReduce(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestTransformReduceSeqWithAutoChunkSize", "[transform_reduce]")
{
  TestTransformReduceSeqWithAutoChunkSize();
}

void TestTransformReduceUnseq()
{
  TestTransformReduce(thrust::hpx::unseq);
}
TEST_CASE("TestTransformReduceUnseq", "[transform_reduce]")
{
  TestTransformReduceUnseq();
}

void TestTransformReduceUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransformReduce(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestTransformReduceUnseqOnSequencedExecutor", "[transform_reduce]")
{
  TestTransformReduceUnseqOnSequencedExecutor();
}

void TestTransformReduceUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransformReduce(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestTransformReduceUnseqOnTestSyncExecutor", "[transform_reduce]")
{
  TestTransformReduceUnseqOnTestSyncExecutor();
}

void TestTransformReduceUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransformReduce(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestTransformReduceUnseqWithAutoChunkSize", "[transform_reduce]")
{
  TestTransformReduceUnseqWithAutoChunkSize();
}
