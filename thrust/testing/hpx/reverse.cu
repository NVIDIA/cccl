#include <thrust/reverse.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestReverse(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: reverse in-place
  {
    Vector data{1, 2, 3, 4, 5};
    thrust::reverse(exec, data.begin(), data.end());
    CHECK(data[0] == 5);
    CHECK(data[1] == 4);
    CHECK(data[2] == 3);
    CHECK(data[3] == 2);
    CHECK(data[4] == 1);
  }

  // Test 2: reverse_copy
  {
    const Vector data{1, 2, 3, 4, 5};
    Vector out(5, 0);
    auto out_end = thrust::reverse_copy(exec, data.begin(), data.end(), out.begin());
    CHECK(out_end - out.begin() == 5);
    CHECK(out[0] == 5);
    CHECK(out[1] == 4);
    CHECK(out[2] == 3);
    CHECK(out[3] == 2);
    CHECK(out[4] == 1);
  }

  // Test 3: empty range
  {
    Vector empty;
    thrust::reverse(exec, empty.begin(), empty.end());
    CHECK(empty.size() == 0);

    Vector out;
    auto out_end = thrust::reverse_copy(exec, empty.begin(), empty.end(), out.begin());
    CHECK(out_end - out.begin() == 0);
  }
}

void TestReversePar()
{
  TestReverse(thrust::hpx::par);
}
TEST_CASE("TestReversePar", "[reverse]")
{
  TestReversePar();
}

void TestReverseParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReverse(thrust::hpx::par.on(exec));
}
TEST_CASE("TestReverseParOnSequencedExecutor", "[reverse]")
{
  TestReverseParOnSequencedExecutor();
}

void TestReverseParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReverse(thrust::hpx::par.on(exec));
}
TEST_CASE("TestReverseParOnTestSyncExecutor", "[reverse]")
{
  TestReverseParOnTestSyncExecutor();
}

void TestReverseParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReverse(thrust::hpx::par.with(acs));
}
TEST_CASE("TestReverseParWithAutoChunkSize", "[reverse]")
{
  TestReverseParWithAutoChunkSize();
}

void TestReverseParUnseq()
{
  TestReverse(thrust::hpx::par_unseq);
}
TEST_CASE("TestReverseParUnseq", "[reverse]")
{
  TestReverseParUnseq();
}

void TestReverseParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReverse(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestReverseParUnseqOnSequencedExecutor", "[reverse]")
{
  TestReverseParUnseqOnSequencedExecutor();
}

void TestReverseParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReverse(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestReverseParUnseqOnTestSyncExecutor", "[reverse]")
{
  TestReverseParUnseqOnTestSyncExecutor();
}

void TestReverseParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReverse(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestReverseParUnseqWithAutoChunkSize", "[reverse]")
{
  TestReverseParUnseqWithAutoChunkSize();
}

void TestReverseSeq()
{
  TestReverse(thrust::hpx::seq);
}
TEST_CASE("TestReverseSeq", "[reverse]")
{
  TestReverseSeq();
}

void TestReverseSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReverse(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestReverseSeqOnSequencedExecutor", "[reverse]")
{
  TestReverseSeqOnSequencedExecutor();
}

void TestReverseSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReverse(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestReverseSeqOnTestSyncExecutor", "[reverse]")
{
  TestReverseSeqOnTestSyncExecutor();
}

void TestReverseSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReverse(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestReverseSeqWithAutoChunkSize", "[reverse]")
{
  TestReverseSeqWithAutoChunkSize();
}

void TestReverseUnseq()
{
  TestReverse(thrust::hpx::unseq);
}
TEST_CASE("TestReverseUnseq", "[reverse]")
{
  TestReverseUnseq();
}

void TestReverseUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReverse(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestReverseUnseqOnSequencedExecutor", "[reverse]")
{
  TestReverseUnseqOnSequencedExecutor();
}

void TestReverseUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReverse(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestReverseUnseqOnTestSyncExecutor", "[reverse]")
{
  TestReverseUnseqOnTestSyncExecutor();
}

void TestReverseUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReverse(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestReverseUnseqWithAutoChunkSize", "[reverse]")
{
  TestReverseUnseqWithAutoChunkSize();
}
