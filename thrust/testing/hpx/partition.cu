#include <thrust/partition.h>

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
void TestPartition(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: partition
  {
    Vector data{1, 2, 3, 4, 5, 6};
    auto mid = thrust::partition(exec, data.begin(), data.end(), is_even{});
    CHECK(mid - data.begin() == 3);
    for (auto it = data.begin(); it != mid; ++it)
    {
      CHECK(is_even{}(*it) == true);
    }
    for (auto it = mid; it != data.end(); ++it)
    {
      CHECK(is_even{}(*it) == false);
    }
    CHECK(thrust::is_partitioned(exec, data.begin(), data.end(), is_even{}) == true);
    CHECK(thrust::partition_point(exec, data.begin(), data.end(), is_even{}) == mid);
  }

  // Test 2: stable_partition
  {
    Vector data{1, 2, 3, 4, 5, 6};
    auto mid = thrust::stable_partition(exec, data.begin(), data.end(), is_even{});
    CHECK(mid - data.begin() == 3);
    CHECK(data[0] == 2);
    CHECK(data[1] == 4);
    CHECK(data[2] == 6);
    CHECK(data[3] == 1);
    CHECK(data[4] == 3);
    CHECK(data[5] == 5);
  }

  // Test 3: partition_copy
  {
    const Vector data{1, 2, 3, 4, 5, 6};
    Vector true_out(3);
    Vector false_out(3);

    auto result =
      thrust::partition_copy(exec, data.begin(), data.end(), true_out.begin(), false_out.begin(), is_even{});
    CHECK(result.first - true_out.begin() == 3);
    CHECK(result.second - false_out.begin() == 3);
    CHECK(true_out[0] == 2);
    CHECK(true_out[1] == 4);
    CHECK(true_out[2] == 6);
    CHECK(false_out[0] == 1);
    CHECK(false_out[1] == 3);
    CHECK(false_out[2] == 5);
  }

  // Test 4: empty range
  {
    Vector empty;
    auto mid = thrust::partition(exec, empty.begin(), empty.end(), is_even{});
    CHECK(mid - empty.begin() == 0);
  }
}

void TestPartitionPar()
{
  TestPartition(thrust::hpx::par);
}
TEST_CASE("TestPartitionPar", "[partition]")
{
  TestPartitionPar();
}

void TestPartitionParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestPartition(thrust::hpx::par.on(exec));
}
TEST_CASE("TestPartitionParOnSequencedExecutor", "[partition]")
{
  TestPartitionParOnSequencedExecutor();
}

void TestPartitionParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestPartition(thrust::hpx::par.on(exec));
}
TEST_CASE("TestPartitionParOnTestSyncExecutor", "[partition]")
{
  TestPartitionParOnTestSyncExecutor();
}

void TestPartitionParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestPartition(thrust::hpx::par.with(acs));
}
TEST_CASE("TestPartitionParWithAutoChunkSize", "[partition]")
{
  TestPartitionParWithAutoChunkSize();
}

void TestPartitionParUnseq()
{
  TestPartition(thrust::hpx::par_unseq);
}
TEST_CASE("TestPartitionParUnseq", "[partition]")
{
  TestPartitionParUnseq();
}

void TestPartitionParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestPartition(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestPartitionParUnseqOnSequencedExecutor", "[partition]")
{
  TestPartitionParUnseqOnSequencedExecutor();
}

void TestPartitionParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestPartition(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestPartitionParUnseqOnTestSyncExecutor", "[partition]")
{
  TestPartitionParUnseqOnTestSyncExecutor();
}

void TestPartitionParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestPartition(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestPartitionParUnseqWithAutoChunkSize", "[partition]")
{
  TestPartitionParUnseqWithAutoChunkSize();
}

void TestPartitionSeq()
{
  TestPartition(thrust::hpx::seq);
}
TEST_CASE("TestPartitionSeq", "[partition]")
{
  TestPartitionSeq();
}

void TestPartitionSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestPartition(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestPartitionSeqOnSequencedExecutor", "[partition]")
{
  TestPartitionSeqOnSequencedExecutor();
}

void TestPartitionSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestPartition(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestPartitionSeqOnTestSyncExecutor", "[partition]")
{
  TestPartitionSeqOnTestSyncExecutor();
}

void TestPartitionSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestPartition(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestPartitionSeqWithAutoChunkSize", "[partition]")
{
  TestPartitionSeqWithAutoChunkSize();
}

void TestPartitionUnseq()
{
  TestPartition(thrust::hpx::unseq);
}
TEST_CASE("TestPartitionUnseq", "[partition]")
{
  TestPartitionUnseq();
}

void TestPartitionUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestPartition(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestPartitionUnseqOnSequencedExecutor", "[partition]")
{
  TestPartitionUnseqOnSequencedExecutor();
}

void TestPartitionUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestPartition(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestPartitionUnseqOnTestSyncExecutor", "[partition]")
{
  TestPartitionUnseqOnTestSyncExecutor();
}

void TestPartitionUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestPartition(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestPartitionUnseqWithAutoChunkSize", "[partition]")
{
  TestPartitionUnseqWithAutoChunkSize();
}
