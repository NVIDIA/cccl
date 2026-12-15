#include <thrust/generate.h>

#include "test_executor.h"
#include <unittest/unittest.h>

struct value_generator
{
  __host__ __device__ int operator()() const
  {
    return 42;
  }
};

template <typename ExecutionPolicy>
void TestGenerate(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: generate
  {
    Vector data(5, 0);
    thrust::generate(exec, data.begin(), data.end(), value_generator{});
    for (int i = 0; i < 5; ++i)
    {
      CHECK(data[i] == 42);
    }
  }

  // Test 2: generate_n
  {
    Vector data(5, 0);
    auto end = thrust::generate_n(exec, data.begin(), 3, value_generator{});
    CHECK(end - data.begin() == 3);
    CHECK(data[0] == 42);
    CHECK(data[1] == 42);
    CHECK(data[2] == 42);
    CHECK(data[3] == 0);
    CHECK(data[4] == 0);
  }

  // Test 3: empty range
  {
    Vector empty;
    thrust::generate(exec, empty.begin(), empty.end(), value_generator{});
    CHECK(empty.size() == 0);

    auto end = thrust::generate_n(exec, empty.begin(), 0, value_generator{});
    CHECK(end - empty.begin() == 0);
  }
}

void TestGeneratePar()
{
  TestGenerate(thrust::hpx::par);
}
TEST_CASE("TestGeneratePar", "[generate]")
{
  TestGeneratePar();
}

void TestGenerateParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestGenerate(thrust::hpx::par.on(exec));
}
TEST_CASE("TestGenerateParOnSequencedExecutor", "[generate]")
{
  TestGenerateParOnSequencedExecutor();
}

void TestGenerateParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestGenerate(thrust::hpx::par.on(exec));
}
TEST_CASE("TestGenerateParOnTestSyncExecutor", "[generate]")
{
  TestGenerateParOnTestSyncExecutor();
}

void TestGenerateParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestGenerate(thrust::hpx::par.with(acs));
}
TEST_CASE("TestGenerateParWithAutoChunkSize", "[generate]")
{
  TestGenerateParWithAutoChunkSize();
}

void TestGenerateParUnseq()
{
  TestGenerate(thrust::hpx::par_unseq);
}
TEST_CASE("TestGenerateParUnseq", "[generate]")
{
  TestGenerateParUnseq();
}

void TestGenerateParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestGenerate(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestGenerateParUnseqOnSequencedExecutor", "[generate]")
{
  TestGenerateParUnseqOnSequencedExecutor();
}

void TestGenerateParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestGenerate(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestGenerateParUnseqOnTestSyncExecutor", "[generate]")
{
  TestGenerateParUnseqOnTestSyncExecutor();
}

void TestGenerateParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestGenerate(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestGenerateParUnseqWithAutoChunkSize", "[generate]")
{
  TestGenerateParUnseqWithAutoChunkSize();
}

void TestGenerateSeq()
{
  TestGenerate(thrust::hpx::seq);
}
TEST_CASE("TestGenerateSeq", "[generate]")
{
  TestGenerateSeq();
}

void TestGenerateSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestGenerate(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestGenerateSeqOnSequencedExecutor", "[generate]")
{
  TestGenerateSeqOnSequencedExecutor();
}

void TestGenerateSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestGenerate(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestGenerateSeqOnTestSyncExecutor", "[generate]")
{
  TestGenerateSeqOnTestSyncExecutor();
}

void TestGenerateSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestGenerate(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestGenerateSeqWithAutoChunkSize", "[generate]")
{
  TestGenerateSeqWithAutoChunkSize();
}

void TestGenerateUnseq()
{
  TestGenerate(thrust::hpx::unseq);
}
TEST_CASE("TestGenerateUnseq", "[generate]")
{
  TestGenerateUnseq();
}

void TestGenerateUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestGenerate(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestGenerateUnseqOnSequencedExecutor", "[generate]")
{
  TestGenerateUnseqOnSequencedExecutor();
}

void TestGenerateUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestGenerate(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestGenerateUnseqOnTestSyncExecutor", "[generate]")
{
  TestGenerateUnseqOnTestSyncExecutor();
}

void TestGenerateUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestGenerate(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestGenerateUnseqWithAutoChunkSize", "[generate]")
{
  TestGenerateUnseqWithAutoChunkSize();
}
