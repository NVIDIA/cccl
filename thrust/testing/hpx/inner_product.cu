#include <thrust/inner_product.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestInnerProduct(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  const Vector v1{1, 2, 3};
  const Vector v2{4, 5, 6};

  // Test default operations (plus, multiplies)
  // (1*4 + 2*5 + 3*6) + 0 = 32
  {
    T result = thrust::inner_product(exec, v1.begin(), v1.end(), v2.begin(), (T) 0);
    CHECK(result == 32);
  }

  // Test with initial value
  // (1*4 + 2*5 + 3*6) + 10 = 42
  {
    T result = thrust::inner_product(exec, v1.begin(), v1.end(), v2.begin(), (T) 10);
    CHECK(result == 42);
  }

  // Test custom binary operations (plus, plus)
  // (1+4) + (2+5) + (3+6) + 10 = 5 + 7 + 9 + 10 = 31
  {
    T result =
      thrust::inner_product(exec, v1.begin(), v1.end(), v2.begin(), (T) 10, thrust::plus<T>(), thrust::plus<T>());
    CHECK(result == 31);
  }

  // Test empty range
  {
    const Vector empty1;
    const Vector empty2;
    T result = thrust::inner_product(exec, empty1.begin(), empty1.end(), empty2.begin(), (T) 10);
    CHECK(result == 10);
  }
}

void TestInnerProductPar()
{
  TestInnerProduct(thrust::hpx::par);
}
TEST_CASE("TestInnerProductPar", "[inner_product]")
{
  TestInnerProductPar();
}

void TestInnerProductParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestInnerProduct(thrust::hpx::par.on(exec));
}
TEST_CASE("TestInnerProductParOnSequencedExecutor", "[inner_product]")
{
  TestInnerProductParOnSequencedExecutor();
}

void TestInnerProductParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestInnerProduct(thrust::hpx::par.on(exec));
}
TEST_CASE("TestInnerProductParOnTestSyncExecutor", "[inner_product]")
{
  TestInnerProductParOnTestSyncExecutor();
}

void TestInnerProductParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestInnerProduct(thrust::hpx::par.with(acs));
}
TEST_CASE("TestInnerProductParWithAutoChunkSize", "[inner_product]")
{
  TestInnerProductParWithAutoChunkSize();
}

void TestInnerProductParUnseq()
{
  TestInnerProduct(thrust::hpx::par_unseq);
}
TEST_CASE("TestInnerProductParUnseq", "[inner_product]")
{
  TestInnerProductParUnseq();
}

void TestInnerProductParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestInnerProduct(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestInnerProductParUnseqOnSequencedExecutor", "[inner_product]")
{
  TestInnerProductParUnseqOnSequencedExecutor();
}

void TestInnerProductParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestInnerProduct(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestInnerProductParUnseqOnTestSyncExecutor", "[inner_product]")
{
  TestInnerProductParUnseqOnTestSyncExecutor();
}

void TestInnerProductParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestInnerProduct(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestInnerProductParUnseqWithAutoChunkSize", "[inner_product]")
{
  TestInnerProductParUnseqWithAutoChunkSize();
}

void TestInnerProductSeq()
{
  TestInnerProduct(thrust::hpx::seq);
}
TEST_CASE("TestInnerProductSeq", "[inner_product]")
{
  TestInnerProductSeq();
}

void TestInnerProductSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestInnerProduct(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestInnerProductSeqOnSequencedExecutor", "[inner_product]")
{
  TestInnerProductSeqOnSequencedExecutor();
}

void TestInnerProductSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestInnerProduct(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestInnerProductSeqOnTestSyncExecutor", "[inner_product]")
{
  TestInnerProductSeqOnTestSyncExecutor();
}

void TestInnerProductSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestInnerProduct(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestInnerProductSeqWithAutoChunkSize", "[inner_product]")
{
  TestInnerProductSeqWithAutoChunkSize();
}

void TestInnerProductUnseq()
{
  TestInnerProduct(thrust::hpx::unseq);
}
TEST_CASE("TestInnerProductUnseq", "[inner_product]")
{
  TestInnerProductUnseq();
}

void TestInnerProductUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestInnerProduct(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestInnerProductUnseqOnSequencedExecutor", "[inner_product]")
{
  TestInnerProductUnseqOnSequencedExecutor();
}

void TestInnerProductUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestInnerProduct(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestInnerProductUnseqOnTestSyncExecutor", "[inner_product]")
{
  TestInnerProductUnseqOnTestSyncExecutor();
}

void TestInnerProductUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestInnerProduct(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestInnerProductUnseqWithAutoChunkSize", "[inner_product]")
{
  TestInnerProductUnseqWithAutoChunkSize();
}
