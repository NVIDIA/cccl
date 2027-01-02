#include <thrust/transform.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestTransform(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  {
    Vector input{1, -2, 3};
    Vector output(3);
    Vector result{-1, 2, -3};

    typename Vector::iterator iter =
      thrust::transform(exec, input.begin(), input.end(), output.begin(), thrust::negate<T>());

    CHECK(std::size_t(iter - output.begin()) == input.size());
    CHECK(output == result);
  }
  {
    Vector input1{1, -2, 3};
    Vector input2{-4, 5, 6};
    Vector output(3);
    Vector result{5, -7, -3};

    typename Vector::iterator iter =
      thrust::transform(exec, input1.begin(), input1.end(), input2.begin(), output.begin(), thrust::minus<T>());

    CHECK(std::size_t(iter - output.begin()) == input1.size());
    CHECK(output == result);
  }
}

void TestTransformPar()
{
  TestTransform(thrust::hpx::par);
}
TEST_CASE("TestTransformPar", "[transform]")
{
  TestTransformPar();
}

void TestTransformParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransform(thrust::hpx::par.on(exec));
}
TEST_CASE("TestTransformParOnSequencedExecutor", "[transform]")
{
  TestTransformParOnSequencedExecutor();
}

void TestTransformParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransform(thrust::hpx::par.on(exec));
}
TEST_CASE("TestTransformParOnTestSyncExecutor", "[transform]")
{
  TestTransformParOnTestSyncExecutor();
}

void TestTransformParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransform(thrust::hpx::par.with(acs));
}
TEST_CASE("TestTransformParWithAutoChunkSize", "[transform]")
{
  TestTransformParWithAutoChunkSize();
}

void TestTransformParUnseq()
{
  TestTransform(thrust::hpx::par_unseq);
}
TEST_CASE("TestTransformParUnseq", "[transform]")
{
  TestTransformParUnseq();
}

void TestTransformParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransform(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestTransformParUnseqOnSequencedExecutor", "[transform]")
{
  TestTransformParUnseqOnSequencedExecutor();
}

void TestTransformParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransform(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestTransformParUnseqOnTestSyncExecutor", "[transform]")
{
  TestTransformParUnseqOnTestSyncExecutor();
}

void TestTransformParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransform(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestTransformParUnseqWithAutoChunkSize", "[transform]")
{
  TestTransformParUnseqWithAutoChunkSize();
}

void TestTransformSeq()
{
  TestTransform(thrust::hpx::seq);
}
TEST_CASE("TestTransformSeq", "[transform]")
{
  TestTransformSeq();
}

void TestTransformSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransform(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestTransformSeqOnSequencedExecutor", "[transform]")
{
  TestTransformSeqOnSequencedExecutor();
}

void TestTransformSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransform(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestTransformSeqOnTestSyncExecutor", "[transform]")
{
  TestTransformSeqOnTestSyncExecutor();
}

void TestTransformSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransform(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestTransformSeqWithAutoChunkSize", "[transform]")
{
  TestTransformSeqWithAutoChunkSize();
}

void TestTransformUnseq()
{
  TestTransform(thrust::hpx::unseq);
}
TEST_CASE("TestTransformUnseq", "[transform]")
{
  TestTransformUnseq();
}

void TestTransformUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTransform(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestTransformUnseqOnSequencedExecutor", "[transform]")
{
  TestTransformUnseqOnSequencedExecutor();
}

void TestTransformUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTransform(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestTransformUnseqOnTestSyncExecutor", "[transform]")
{
  TestTransformUnseqOnTestSyncExecutor();
}

void TestTransformUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTransform(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestTransformUnseqWithAutoChunkSize", "[transform]")
{
  TestTransformUnseqWithAutoChunkSize();
}
