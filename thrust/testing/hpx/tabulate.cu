#include <thrust/tabulate.h>

#include "test_executor.h"
#include <unittest/unittest.h>

struct square
{
  __host__ __device__ int operator()(int i) const
  {
    return i * i;
  }
};

template <typename ExecutionPolicy>
void TestTabulate(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: tabulate
  {
    Vector data(5, 0);
    thrust::tabulate(exec, data.begin(), data.end(), square{});
    CHECK(data[0] == 0);
    CHECK(data[1] == 1);
    CHECK(data[2] == 4);
    CHECK(data[3] == 9);
    CHECK(data[4] == 16);
  }

  // Test 2: empty
  {
    Vector empty;
    thrust::tabulate(exec, empty.begin(), empty.end(), square{});
    CHECK(empty.size() == 0);
  }
}

void TestTabulatePar()
{
  TestTabulate(thrust::hpx::par);
}
TEST_CASE("TestTabulatePar", "[tabulate]")
{
  TestTabulatePar();
}

void TestTabulateParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTabulate(thrust::hpx::par.on(exec));
}
TEST_CASE("TestTabulateParOnSequencedExecutor", "[tabulate]")
{
  TestTabulateParOnSequencedExecutor();
}

void TestTabulateParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTabulate(thrust::hpx::par.on(exec));
}
TEST_CASE("TestTabulateParOnTestSyncExecutor", "[tabulate]")
{
  TestTabulateParOnTestSyncExecutor();
}

void TestTabulateParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTabulate(thrust::hpx::par.with(acs));
}
TEST_CASE("TestTabulateParWithAutoChunkSize", "[tabulate]")
{
  TestTabulateParWithAutoChunkSize();
}

void TestTabulateParUnseq()
{
  TestTabulate(thrust::hpx::par_unseq);
}
TEST_CASE("TestTabulateParUnseq", "[tabulate]")
{
  TestTabulateParUnseq();
}

void TestTabulateParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTabulate(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestTabulateParUnseqOnSequencedExecutor", "[tabulate]")
{
  TestTabulateParUnseqOnSequencedExecutor();
}

void TestTabulateParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTabulate(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestTabulateParUnseqOnTestSyncExecutor", "[tabulate]")
{
  TestTabulateParUnseqOnTestSyncExecutor();
}

void TestTabulateParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTabulate(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestTabulateParUnseqWithAutoChunkSize", "[tabulate]")
{
  TestTabulateParUnseqWithAutoChunkSize();
}

void TestTabulateSeq()
{
  TestTabulate(thrust::hpx::seq);
}
TEST_CASE("TestTabulateSeq", "[tabulate]")
{
  TestTabulateSeq();
}

void TestTabulateSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTabulate(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestTabulateSeqOnSequencedExecutor", "[tabulate]")
{
  TestTabulateSeqOnSequencedExecutor();
}

void TestTabulateSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTabulate(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestTabulateSeqOnTestSyncExecutor", "[tabulate]")
{
  TestTabulateSeqOnTestSyncExecutor();
}

void TestTabulateSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTabulate(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestTabulateSeqWithAutoChunkSize", "[tabulate]")
{
  TestTabulateSeqWithAutoChunkSize();
}

void TestTabulateUnseq()
{
  TestTabulate(thrust::hpx::unseq);
}
TEST_CASE("TestTabulateUnseq", "[tabulate]")
{
  TestTabulateUnseq();
}

void TestTabulateUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestTabulate(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestTabulateUnseqOnSequencedExecutor", "[tabulate]")
{
  TestTabulateUnseqOnSequencedExecutor();
}

void TestTabulateUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestTabulate(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestTabulateUnseqOnTestSyncExecutor", "[tabulate]")
{
  TestTabulateUnseqOnTestSyncExecutor();
}

void TestTabulateUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestTabulate(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestTabulateUnseqWithAutoChunkSize", "[tabulate]")
{
  TestTabulateUnseqWithAutoChunkSize();
}
