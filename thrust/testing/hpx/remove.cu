#include <thrust/remove.h>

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
void TestRemove(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: remove
  {
    Vector data{1, 2, 3, 2, 5, 2};
    auto mid = thrust::remove(exec, data.begin(), data.end(), 2);
    CHECK(mid - data.begin() == 3);
    CHECK(data[0] == 1);
    CHECK(data[1] == 3);
    CHECK(data[2] == 5);
  }

  // Test 2: remove_if
  {
    Vector data{1, 2, 3, 4, 5, 6};
    auto mid = thrust::remove_if(exec, data.begin(), data.end(), is_even{});
    CHECK(mid - data.begin() == 3);
    CHECK(data[0] == 1);
    CHECK(data[1] == 3);
    CHECK(data[2] == 5);
  }

  // Test 3: remove_copy
  {
    const Vector data{1, 2, 3, 2, 5, 2};
    Vector out(3, 0);
    auto mid = thrust::remove_copy(exec, data.begin(), data.end(), out.begin(), 2);
    CHECK(mid - out.begin() == 3);
    CHECK(out[0] == 1);
    CHECK(out[1] == 3);
    CHECK(out[2] == 5);
  }

  // Test 4: remove_copy_if
  {
    const Vector data{1, 2, 3, 4, 5, 6};
    Vector out(3, 0);
    auto mid = thrust::remove_copy_if(exec, data.begin(), data.end(), out.begin(), is_even{});
    CHECK(mid - out.begin() == 3);
    CHECK(out[0] == 1);
    CHECK(out[1] == 3);
    CHECK(out[2] == 5);
  }

  // Test 5: empty range
  {
    Vector empty;
    auto mid = thrust::remove(exec, empty.begin(), empty.end(), 2);
    CHECK(mid - empty.begin() == 0);
  }
}

void TestRemovePar()
{
  TestRemove(thrust::hpx::par);
}
TEST_CASE("TestRemovePar", "[remove]")
{
  TestRemovePar();
}

void TestRemoveParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestRemove(thrust::hpx::par.on(exec));
}
TEST_CASE("TestRemoveParOnSequencedExecutor", "[remove]")
{
  TestRemoveParOnSequencedExecutor();
}

void TestRemoveParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestRemove(thrust::hpx::par.on(exec));
}
TEST_CASE("TestRemoveParOnTestSyncExecutor", "[remove]")
{
  TestRemoveParOnTestSyncExecutor();
}

void TestRemoveParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestRemove(thrust::hpx::par.with(acs));
}
TEST_CASE("TestRemoveParWithAutoChunkSize", "[remove]")
{
  TestRemoveParWithAutoChunkSize();
}

void TestRemoveParUnseq()
{
  TestRemove(thrust::hpx::par_unseq);
}
TEST_CASE("TestRemoveParUnseq", "[remove]")
{
  TestRemoveParUnseq();
}

void TestRemoveParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestRemove(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestRemoveParUnseqOnSequencedExecutor", "[remove]")
{
  TestRemoveParUnseqOnSequencedExecutor();
}

void TestRemoveParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestRemove(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestRemoveParUnseqOnTestSyncExecutor", "[remove]")
{
  TestRemoveParUnseqOnTestSyncExecutor();
}

void TestRemoveParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestRemove(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestRemoveParUnseqWithAutoChunkSize", "[remove]")
{
  TestRemoveParUnseqWithAutoChunkSize();
}

void TestRemoveSeq()
{
  TestRemove(thrust::hpx::seq);
}
TEST_CASE("TestRemoveSeq", "[remove]")
{
  TestRemoveSeq();
}

void TestRemoveSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestRemove(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestRemoveSeqOnSequencedExecutor", "[remove]")
{
  TestRemoveSeqOnSequencedExecutor();
}

void TestRemoveSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestRemove(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestRemoveSeqOnTestSyncExecutor", "[remove]")
{
  TestRemoveSeqOnTestSyncExecutor();
}

void TestRemoveSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestRemove(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestRemoveSeqWithAutoChunkSize", "[remove]")
{
  TestRemoveSeqWithAutoChunkSize();
}

void TestRemoveUnseq()
{
  TestRemove(thrust::hpx::unseq);
}
TEST_CASE("TestRemoveUnseq", "[remove]")
{
  TestRemoveUnseq();
}

void TestRemoveUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestRemove(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestRemoveUnseqOnSequencedExecutor", "[remove]")
{
  TestRemoveUnseqOnSequencedExecutor();
}

void TestRemoveUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestRemove(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestRemoveUnseqOnTestSyncExecutor", "[remove]")
{
  TestRemoveUnseqOnTestSyncExecutor();
}

void TestRemoveUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestRemove(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestRemoveUnseqWithAutoChunkSize", "[remove]")
{
  TestRemoveUnseqWithAutoChunkSize();
}
