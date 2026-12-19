#include <thrust/sort.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestSort(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  {
    Vector data{5, 2, 8, 1, 9, 3};
    Vector ref{1, 2, 3, 5, 8, 9};

    thrust::sort(exec, data.begin(), data.end());

    CHECK(data == ref);
  }
  {
    Vector data{5, 2, 8, 1, 9, 3};
    Vector ref{9, 8, 5, 3, 2, 1};

    thrust::sort(exec, data.begin(), data.end(), thrust::greater<T>());

    CHECK(data == ref);
  }
}

void TestSortPar()
{
  TestSort(thrust::hpx::par);
}
TEST_CASE("TestSortPar", "[sort]")
{
  TestSortPar();
}

void TestSortParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSort(thrust::hpx::par.on(exec));
}
TEST_CASE("TestSortParOnSequencedExecutor", "[sort]")
{
  TestSortParOnSequencedExecutor();
}

void TestSortParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSort(thrust::hpx::par.on(exec));
}
TEST_CASE("TestSortParOnTestSyncExecutor", "[sort]")
{
  TestSortParOnTestSyncExecutor();
}

void TestSortParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSort(thrust::hpx::par.with(acs));
}
TEST_CASE("TestSortParWithAutoChunkSize", "[sort]")
{
  TestSortParWithAutoChunkSize();
}

void TestSortParUnseq()
{
  TestSort(thrust::hpx::par_unseq);
}
TEST_CASE("TestSortParUnseq", "[sort]")
{
  TestSortParUnseq();
}

void TestSortParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSort(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestSortParUnseqOnSequencedExecutor", "[sort]")
{
  TestSortParUnseqOnSequencedExecutor();
}

void TestSortParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSort(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestSortParUnseqOnTestSyncExecutor", "[sort]")
{
  TestSortParUnseqOnTestSyncExecutor();
}

void TestSortParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSort(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestSortParUnseqWithAutoChunkSize", "[sort]")
{
  TestSortParUnseqWithAutoChunkSize();
}

void TestSortSeq()
{
  TestSort(thrust::hpx::seq);
}
TEST_CASE("TestSortSeq", "[sort]")
{
  TestSortSeq();
}

void TestSortSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSort(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestSortSeqOnSequencedExecutor", "[sort]")
{
  TestSortSeqOnSequencedExecutor();
}

void TestSortSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSort(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestSortSeqOnTestSyncExecutor", "[sort]")
{
  TestSortSeqOnTestSyncExecutor();
}

void TestSortSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSort(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestSortSeqWithAutoChunkSize", "[sort]")
{
  TestSortSeqWithAutoChunkSize();
}

void TestSortUnseq()
{
  TestSort(thrust::hpx::unseq);
}
TEST_CASE("TestSortUnseq", "[sort]")
{
  TestSortUnseq();
}

void TestSortUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestSort(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestSortUnseqOnSequencedExecutor", "[sort]")
{
  TestSortUnseqOnSequencedExecutor();
}

void TestSortUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestSort(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestSortUnseqOnTestSyncExecutor", "[sort]")
{
  TestSortUnseqOnTestSyncExecutor();
}

void TestSortUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestSort(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestSortUnseqWithAutoChunkSize", "[sort]")
{
  TestSortUnseqWithAutoChunkSize();
}
