#include <thrust/merge.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestMerge(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: merge
  {
    const Vector a{0, 2, 4}, b{0, 3, 3, 4};
    const Vector ref{0, 0, 2, 3, 3, 4, 4};

    Vector result(7);
    const auto end = thrust::merge(exec, a.begin(), a.end(), b.begin(), b.end(), result.begin());

    CHECK((result.end() == end));
    CHECK(ref == result);
  }

  // Test 2: merge_by_key
  {
    const Vector a_key{0, 2, 4}, a_val{10, 20, 30};
    const Vector b_key{0, 3, 3, 4}, b_val{40, 50, 60, 70};

    Vector res_key(7);
    Vector res_val(7);

    auto res = thrust::merge_by_key(
      exec,
      a_key.begin(),
      a_key.end(),
      b_key.begin(),
      b_key.end(),
      a_val.begin(),
      b_val.begin(),
      res_key.begin(),
      res_val.begin());

    CHECK((res_key.end() == res.first));
    CHECK((res_val.end() == res.second));

    const Vector ref_key{0, 0, 2, 3, 3, 4, 4};
    const Vector ref_val{10, 40, 20, 50, 60, 30, 70};
    CHECK(res_key == ref_key);
    CHECK(res_val == ref_val);
  }
}

void TestMergePar()
{
  TestMerge(thrust::hpx::par);
}
TEST_CASE("TestMergePar", "[merge]")
{
  TestMergePar();
}

void TestMergeParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestMerge(thrust::hpx::par.on(exec));
}
TEST_CASE("TestMergeParOnSequencedExecutor", "[merge]")
{
  TestMergeParOnSequencedExecutor();
}

void TestMergeParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestMerge(thrust::hpx::par.on(exec));
}
TEST_CASE("TestMergeParOnTestSyncExecutor", "[merge]")
{
  TestMergeParOnTestSyncExecutor();
}

void TestMergeParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestMerge(thrust::hpx::par.with(acs));
}
TEST_CASE("TestMergeParWithAutoChunkSize", "[merge]")
{
  TestMergeParWithAutoChunkSize();
}

void TestMergeParUnseq()
{
  TestMerge(thrust::hpx::par_unseq);
}
TEST_CASE("TestMergeParUnseq", "[merge]")
{
  TestMergeParUnseq();
}

void TestMergeParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestMerge(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestMergeParUnseqOnSequencedExecutor", "[merge]")
{
  TestMergeParUnseqOnSequencedExecutor();
}

void TestMergeParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestMerge(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestMergeParUnseqOnTestSyncExecutor", "[merge]")
{
  TestMergeParUnseqOnTestSyncExecutor();
}

void TestMergeParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestMerge(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestMergeParUnseqWithAutoChunkSize", "[merge]")
{
  TestMergeParUnseqWithAutoChunkSize();
}

void TestMergeSeq()
{
  TestMerge(thrust::hpx::seq);
}
TEST_CASE("TestMergeSeq", "[merge]")
{
  TestMergeSeq();
}

void TestMergeSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestMerge(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestMergeSeqOnSequencedExecutor", "[merge]")
{
  TestMergeSeqOnSequencedExecutor();
}

void TestMergeSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestMerge(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestMergeSeqOnTestSyncExecutor", "[merge]")
{
  TestMergeSeqOnTestSyncExecutor();
}

void TestMergeSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestMerge(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestMergeSeqWithAutoChunkSize", "[merge]")
{
  TestMergeSeqWithAutoChunkSize();
}

void TestMergeUnseq()
{
  TestMerge(thrust::hpx::unseq);
}
TEST_CASE("TestMergeUnseq", "[merge]")
{
  TestMergeUnseq();
}

void TestMergeUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestMerge(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestMergeUnseqOnSequencedExecutor", "[merge]")
{
  TestMergeUnseqOnSequencedExecutor();
}

void TestMergeUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestMerge(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestMergeUnseqOnTestSyncExecutor", "[merge]")
{
  TestMergeUnseqOnTestSyncExecutor();
}

void TestMergeUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestMerge(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestMergeUnseqWithAutoChunkSize", "[merge]")
{
  TestMergeUnseqWithAutoChunkSize();
}
