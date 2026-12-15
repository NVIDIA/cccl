#include <thrust/replace.h>

#include "test_executor.h"
#include <unittest/unittest.h>

struct is_even
{
  __host__ __device__ bool operator()(int x) const
  {
    return (x % 2) == 0;
  }
};

template <typename ExecutionPolicy>
void TestReplace(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: replace
  {
    Vector data{1, 2, 3, 2, 5, 2};
    thrust::replace(exec, data.begin(), data.end(), 2, 99);
    CHECK(data[0] == 1);
    CHECK(data[1] == 99);
    CHECK(data[2] == 3);
    CHECK(data[3] == 99);
    CHECK(data[4] == 5);
    CHECK(data[5] == 99);
  }

  // Test 2: replace_if
  {
    Vector data{1, 2, 3, 4, 5, 6};
    thrust::replace_if(exec, data.begin(), data.end(), is_even{}, 0);
    CHECK(data[0] == 1);
    CHECK(data[1] == 0);
    CHECK(data[2] == 3);
    CHECK(data[3] == 0);
    CHECK(data[4] == 5);
    CHECK(data[5] == 0);
  }

  // Test 3: replace_copy
  {
    const Vector data{1, 2, 3, 2, 5, 2};
    Vector out(6, 0);
    auto out_end = thrust::replace_copy(exec, data.begin(), data.end(), out.begin(), 2, 99);
    CHECK(out_end - out.begin() == 6);
    CHECK(out[0] == 1);
    CHECK(out[1] == 99);
    CHECK(out[2] == 3);
    CHECK(out[3] == 99);
    CHECK(out[4] == 5);
    CHECK(out[5] == 99);
  }

  // Test 4: replace_copy_if
  {
    const Vector data{1, 2, 3, 4, 5, 6};
    Vector out(6, 0);
    auto out_end = thrust::replace_copy_if(exec, data.begin(), data.end(), out.begin(), is_even{}, 0);
    CHECK(out_end - out.begin() == 6);
    CHECK(out[0] == 1);
    CHECK(out[1] == 0);
    CHECK(out[2] == 3);
    CHECK(out[3] == 0);
    CHECK(out[4] == 5);
    CHECK(out[5] == 0);
  }

  // Test 5: empty range
  {
    Vector empty;
    thrust::replace(exec, empty.begin(), empty.end(), 1, 2);
    CHECK(empty.size() == 0);
  }
}

void TestReplacePar()
{
  TestReplace(thrust::hpx::par);
}
TEST_CASE("TestReplacePar", "[replace]")
{
  TestReplacePar();
}

void TestReplaceParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReplace(thrust::hpx::par.on(exec));
}
TEST_CASE("TestReplaceParOnSequencedExecutor", "[replace]")
{
  TestReplaceParOnSequencedExecutor();
}

void TestReplaceParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReplace(thrust::hpx::par.on(exec));
}
TEST_CASE("TestReplaceParOnTestSyncExecutor", "[replace]")
{
  TestReplaceParOnTestSyncExecutor();
}

void TestReplaceParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReplace(thrust::hpx::par.with(acs));
}
TEST_CASE("TestReplaceParWithAutoChunkSize", "[replace]")
{
  TestReplaceParWithAutoChunkSize();
}

void TestReplaceParUnseq()
{
  TestReplace(thrust::hpx::par_unseq);
}
TEST_CASE("TestReplaceParUnseq", "[replace]")
{
  TestReplaceParUnseq();
}

void TestReplaceParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReplace(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestReplaceParUnseqOnSequencedExecutor", "[replace]")
{
  TestReplaceParUnseqOnSequencedExecutor();
}

void TestReplaceParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReplace(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestReplaceParUnseqOnTestSyncExecutor", "[replace]")
{
  TestReplaceParUnseqOnTestSyncExecutor();
}

void TestReplaceParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReplace(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestReplaceParUnseqWithAutoChunkSize", "[replace]")
{
  TestReplaceParUnseqWithAutoChunkSize();
}

void TestReplaceSeq()
{
  TestReplace(thrust::hpx::seq);
}
TEST_CASE("TestReplaceSeq", "[replace]")
{
  TestReplaceSeq();
}

void TestReplaceSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReplace(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestReplaceSeqOnSequencedExecutor", "[replace]")
{
  TestReplaceSeqOnSequencedExecutor();
}

void TestReplaceSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReplace(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestReplaceSeqOnTestSyncExecutor", "[replace]")
{
  TestReplaceSeqOnTestSyncExecutor();
}

void TestReplaceSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReplace(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestReplaceSeqWithAutoChunkSize", "[replace]")
{
  TestReplaceSeqWithAutoChunkSize();
}

void TestReplaceUnseq()
{
  TestReplace(thrust::hpx::unseq);
}
TEST_CASE("TestReplaceUnseq", "[replace]")
{
  TestReplaceUnseq();
}

void TestReplaceUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestReplace(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestReplaceUnseqOnSequencedExecutor", "[replace]")
{
  TestReplaceUnseqOnSequencedExecutor();
}

void TestReplaceUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestReplace(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestReplaceUnseqOnTestSyncExecutor", "[replace]")
{
  TestReplaceUnseqOnTestSyncExecutor();
}

void TestReplaceUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestReplace(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestReplaceUnseqWithAutoChunkSize", "[replace]")
{
  TestReplaceUnseqWithAutoChunkSize();
}
