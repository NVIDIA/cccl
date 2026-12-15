#include <thrust/uninitialized_copy.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestUninitializedCopy(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  const Vector src{0, 1, 2, 3, 4};

  // Test 1: uninitialized_copy
  {
    Vector dst(5, 0);
    auto end = thrust::uninitialized_copy(exec, src.begin(), src.end(), dst.begin());
    CHECK(end - dst.begin() == 5);
    CHECK(dst == src);
  }

  // Test 2: uninitialized_copy_n
  {
    Vector dst(5, 0);
    auto end = thrust::uninitialized_copy_n(exec, src.begin(), 3, dst.begin());
    CHECK(end - dst.begin() == 3);
    CHECK(dst[0] == 0);
    CHECK(dst[1] == 1);
    CHECK(dst[2] == 2);
  }

  // Test 3: empty
  {
    const Vector empty;
    Vector dst;
    auto end = thrust::uninitialized_copy(exec, empty.begin(), empty.end(), dst.begin());
    CHECK(end - dst.begin() == 0);
  }
}

void TestUninitializedCopyPar()
{
  TestUninitializedCopy(thrust::hpx::par);
}
TEST_CASE("TestUninitializedCopyPar", "[uninitialized_copy]")
{
  TestUninitializedCopyPar();
}

void TestUninitializedCopyParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUninitializedCopy(thrust::hpx::par.on(exec));
}
TEST_CASE("TestUninitializedCopyParOnSequencedExecutor", "[uninitialized_copy]")
{
  TestUninitializedCopyParOnSequencedExecutor();
}

void TestUninitializedCopyParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUninitializedCopy(thrust::hpx::par.on(exec));
}
TEST_CASE("TestUninitializedCopyParOnTestSyncExecutor", "[uninitialized_copy]")
{
  TestUninitializedCopyParOnTestSyncExecutor();
}

void TestUninitializedCopyParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUninitializedCopy(thrust::hpx::par.with(acs));
}
TEST_CASE("TestUninitializedCopyParWithAutoChunkSize", "[uninitialized_copy]")
{
  TestUninitializedCopyParWithAutoChunkSize();
}

void TestUninitializedCopyParUnseq()
{
  TestUninitializedCopy(thrust::hpx::par_unseq);
}
TEST_CASE("TestUninitializedCopyParUnseq", "[uninitialized_copy]")
{
  TestUninitializedCopyParUnseq();
}

void TestUninitializedCopyParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUninitializedCopy(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestUninitializedCopyParUnseqOnSequencedExecutor", "[uninitialized_copy]")
{
  TestUninitializedCopyParUnseqOnSequencedExecutor();
}

void TestUninitializedCopyParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUninitializedCopy(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestUninitializedCopyParUnseqOnTestSyncExecutor", "[uninitialized_copy]")
{
  TestUninitializedCopyParUnseqOnTestSyncExecutor();
}

void TestUninitializedCopyParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUninitializedCopy(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestUninitializedCopyParUnseqWithAutoChunkSize", "[uninitialized_copy]")
{
  TestUninitializedCopyParUnseqWithAutoChunkSize();
}

void TestUninitializedCopySeq()
{
  TestUninitializedCopy(thrust::hpx::seq);
}
TEST_CASE("TestUninitializedCopySeq", "[uninitialized_copy]")
{
  TestUninitializedCopySeq();
}

void TestUninitializedCopySeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUninitializedCopy(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestUninitializedCopySeqOnSequencedExecutor", "[uninitialized_copy]")
{
  TestUninitializedCopySeqOnSequencedExecutor();
}

void TestUninitializedCopySeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUninitializedCopy(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestUninitializedCopySeqOnTestSyncExecutor", "[uninitialized_copy]")
{
  TestUninitializedCopySeqOnTestSyncExecutor();
}

void TestUninitializedCopySeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUninitializedCopy(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestUninitializedCopySeqWithAutoChunkSize", "[uninitialized_copy]")
{
  TestUninitializedCopySeqWithAutoChunkSize();
}

void TestUninitializedCopyUnseq()
{
  TestUninitializedCopy(thrust::hpx::unseq);
}
TEST_CASE("TestUninitializedCopyUnseq", "[uninitialized_copy]")
{
  TestUninitializedCopyUnseq();
}

void TestUninitializedCopyUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUninitializedCopy(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestUninitializedCopyUnseqOnSequencedExecutor", "[uninitialized_copy]")
{
  TestUninitializedCopyUnseqOnSequencedExecutor();
}

void TestUninitializedCopyUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUninitializedCopy(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestUninitializedCopyUnseqOnTestSyncExecutor", "[uninitialized_copy]")
{
  TestUninitializedCopyUnseqOnTestSyncExecutor();
}

void TestUninitializedCopyUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUninitializedCopy(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestUninitializedCopyUnseqWithAutoChunkSize", "[uninitialized_copy]")
{
  TestUninitializedCopyUnseqWithAutoChunkSize();
}
