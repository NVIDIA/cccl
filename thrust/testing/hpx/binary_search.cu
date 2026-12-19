#include <thrust/binary_search.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestBinarySearch(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  const Vector data{10, 20, 20, 30, 40};

  // Test 1: scalar lower_bound, upper_bound, binary_search, equal_range
  {
    auto lb = thrust::lower_bound(exec, data.begin(), data.end(), 20);
    CHECK(lb - data.begin() == 1);

    auto ub = thrust::upper_bound(exec, data.begin(), data.end(), 20);
    CHECK(ub - data.begin() == 3);

    bool found = thrust::binary_search(exec, data.begin(), data.end(), 20);
    CHECK(found == true);

    bool not_found = thrust::binary_search(exec, data.begin(), data.end(), 25);
    CHECK(not_found == false);

    auto range = thrust::equal_range(exec, data.begin(), data.end(), 20);
    CHECK(range.first - data.begin() == 1);
    CHECK(range.second - data.begin() == 3);
  }

  // Test 2: batched lower_bound, upper_bound, binary_search
  {
    const Vector queries{5, 20, 25, 45};
    Vector lb_out(4, 0);
    thrust::lower_bound(exec, data.begin(), data.end(), queries.begin(), queries.end(), lb_out.begin());
    CHECK(lb_out[0] == 0);
    CHECK(lb_out[1] == 1);
    CHECK(lb_out[2] == 3);
    CHECK(lb_out[3] == 5);

    Vector ub_out(4, 0);
    thrust::upper_bound(exec, data.begin(), data.end(), queries.begin(), queries.end(), ub_out.begin());
    CHECK(ub_out[0] == 0);
    CHECK(ub_out[1] == 3);
    CHECK(ub_out[2] == 3);
    CHECK(ub_out[3] == 5);

    Vector bs_out(4, 0);
    thrust::binary_search(exec, data.begin(), data.end(), queries.begin(), queries.end(), bs_out.begin());
    CHECK(bs_out[0] == 0);
    CHECK(bs_out[1] == 1);
    CHECK(bs_out[2] == 0);
    CHECK(bs_out[3] == 0);
  }

  // Test 3: empty range
  {
    const Vector empty;
    auto lb = thrust::lower_bound(exec, empty.begin(), empty.end(), 10);
    CHECK(lb - empty.begin() == 0);

    bool found = thrust::binary_search(exec, empty.begin(), empty.end(), 10);
    CHECK(found == false);
  }
}

void TestBinarySearchPar()
{
  TestBinarySearch(thrust::hpx::par);
}
TEST_CASE("TestBinarySearchPar", "[binary_search]")
{
  TestBinarySearchPar();
}

void TestBinarySearchParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestBinarySearch(thrust::hpx::par.on(exec));
}
TEST_CASE("TestBinarySearchParOnSequencedExecutor", "[binary_search]")
{
  TestBinarySearchParOnSequencedExecutor();
}

void TestBinarySearchParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestBinarySearch(thrust::hpx::par.on(exec));
}
TEST_CASE("TestBinarySearchParOnTestSyncExecutor", "[binary_search]")
{
  TestBinarySearchParOnTestSyncExecutor();
}

void TestBinarySearchParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestBinarySearch(thrust::hpx::par.with(acs));
}
TEST_CASE("TestBinarySearchParWithAutoChunkSize", "[binary_search]")
{
  TestBinarySearchParWithAutoChunkSize();
}

void TestBinarySearchParUnseq()
{
  TestBinarySearch(thrust::hpx::par_unseq);
}
TEST_CASE("TestBinarySearchParUnseq", "[binary_search]")
{
  TestBinarySearchParUnseq();
}

void TestBinarySearchParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestBinarySearch(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestBinarySearchParUnseqOnSequencedExecutor", "[binary_search]")
{
  TestBinarySearchParUnseqOnSequencedExecutor();
}

void TestBinarySearchParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestBinarySearch(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestBinarySearchParUnseqOnTestSyncExecutor", "[binary_search]")
{
  TestBinarySearchParUnseqOnTestSyncExecutor();
}

void TestBinarySearchParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestBinarySearch(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestBinarySearchParUnseqWithAutoChunkSize", "[binary_search]")
{
  TestBinarySearchParUnseqWithAutoChunkSize();
}

void TestBinarySearchSeq()
{
  TestBinarySearch(thrust::hpx::seq);
}
TEST_CASE("TestBinarySearchSeq", "[binary_search]")
{
  TestBinarySearchSeq();
}

void TestBinarySearchSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestBinarySearch(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestBinarySearchSeqOnSequencedExecutor", "[binary_search]")
{
  TestBinarySearchSeqOnSequencedExecutor();
}

void TestBinarySearchSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestBinarySearch(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestBinarySearchSeqOnTestSyncExecutor", "[binary_search]")
{
  TestBinarySearchSeqOnTestSyncExecutor();
}

void TestBinarySearchSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestBinarySearch(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestBinarySearchSeqWithAutoChunkSize", "[binary_search]")
{
  TestBinarySearchSeqWithAutoChunkSize();
}

void TestBinarySearchUnseq()
{
  TestBinarySearch(thrust::hpx::unseq);
}
TEST_CASE("TestBinarySearchUnseq", "[binary_search]")
{
  TestBinarySearchUnseq();
}

void TestBinarySearchUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestBinarySearch(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestBinarySearchUnseqOnSequencedExecutor", "[binary_search]")
{
  TestBinarySearchUnseqOnSequencedExecutor();
}

void TestBinarySearchUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestBinarySearch(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestBinarySearchUnseqOnTestSyncExecutor", "[binary_search]")
{
  TestBinarySearchUnseqOnTestSyncExecutor();
}

void TestBinarySearchUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestBinarySearch(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestBinarySearchUnseqWithAutoChunkSize", "[binary_search]")
{
  TestBinarySearchUnseqWithAutoChunkSize();
}
