#include <thrust/functional.h>
#include <thrust/unique.h>

#include "test_executor.h"
#include <unittest/unittest.h>

template <typename ExecutionPolicy>
void TestUniqueByKey(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;

  // Test 1: unique_by_key in-place
  {
    Vector keys{11, 11, 21, 20, 21, 21, 21, 37, 37};
    Vector values{0, 1, 2, 3, 4, 5, 6, 7, 8};

    auto new_last = thrust::unique_by_key(exec, keys.begin(), keys.end(), values.begin());

    CHECK(new_last.first - keys.begin() == 5);
    CHECK(new_last.second - values.begin() == 5);
    keys.resize(5);
    values.resize(5);

    const Vector keys_ref{11, 21, 20, 21, 37};
    const Vector values_ref{0, 2, 3, 4, 7};
    CHECK(keys == keys_ref);
    CHECK(values == values_ref);
  }

  // Test 2: unique_by_key_copy
  {
    const Vector keys{11, 11, 21, 20, 21, 21, 21, 37, 37};
    const Vector values{0, 1, 2, 3, 4, 5, 6, 7, 8};

    Vector out_keys(9, 0);
    Vector out_values(9, 0);

    auto new_last =
      thrust::unique_by_key_copy(exec, keys.begin(), keys.end(), values.begin(), out_keys.begin(), out_values.begin());

    CHECK(new_last.first - out_keys.begin() == 5);
    CHECK(new_last.second - out_values.begin() == 5);
    out_keys.resize(5);
    out_values.resize(5);

    const Vector keys_ref{11, 21, 20, 21, 37};
    const Vector values_ref{0, 2, 3, 4, 7};
    CHECK(out_keys == keys_ref);
    CHECK(out_values == values_ref);
  }

  // Test 3: empty range
  {
    Vector empty_keys;
    Vector empty_values;

    auto new_last = thrust::unique_by_key(exec, empty_keys.begin(), empty_keys.end(), empty_values.begin());
    CHECK(new_last.first - empty_keys.begin() == 0);
    CHECK(new_last.second - empty_values.begin() == 0);
  }
}

void TestUniqueByKeyPar()
{
  TestUniqueByKey(thrust::hpx::par);
}
TEST_CASE("TestUniqueByKeyPar", "[unique_by_key]")
{
  TestUniqueByKeyPar();
}

void TestUniqueByKeyParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUniqueByKey(thrust::hpx::par.on(exec));
}
TEST_CASE("TestUniqueByKeyParOnSequencedExecutor", "[unique_by_key]")
{
  TestUniqueByKeyParOnSequencedExecutor();
}

void TestUniqueByKeyParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUniqueByKey(thrust::hpx::par.on(exec));
}
TEST_CASE("TestUniqueByKeyParOnTestSyncExecutor", "[unique_by_key]")
{
  TestUniqueByKeyParOnTestSyncExecutor();
}

void TestUniqueByKeyParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUniqueByKey(thrust::hpx::par.with(acs));
}
TEST_CASE("TestUniqueByKeyParWithAutoChunkSize", "[unique_by_key]")
{
  TestUniqueByKeyParWithAutoChunkSize();
}

void TestUniqueByKeyParUnseq()
{
  TestUniqueByKey(thrust::hpx::par_unseq);
}
TEST_CASE("TestUniqueByKeyParUnseq", "[unique_by_key]")
{
  TestUniqueByKeyParUnseq();
}

void TestUniqueByKeyParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUniqueByKey(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestUniqueByKeyParUnseqOnSequencedExecutor", "[unique_by_key]")
{
  TestUniqueByKeyParUnseqOnSequencedExecutor();
}

void TestUniqueByKeyParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUniqueByKey(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestUniqueByKeyParUnseqOnTestSyncExecutor", "[unique_by_key]")
{
  TestUniqueByKeyParUnseqOnTestSyncExecutor();
}

void TestUniqueByKeyParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUniqueByKey(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestUniqueByKeyParUnseqWithAutoChunkSize", "[unique_by_key]")
{
  TestUniqueByKeyParUnseqWithAutoChunkSize();
}

void TestUniqueByKeySeq()
{
  TestUniqueByKey(thrust::hpx::seq);
}
TEST_CASE("TestUniqueByKeySeq", "[unique_by_key]")
{
  TestUniqueByKeySeq();
}

void TestUniqueByKeySeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUniqueByKey(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestUniqueByKeySeqOnSequencedExecutor", "[unique_by_key]")
{
  TestUniqueByKeySeqOnSequencedExecutor();
}

void TestUniqueByKeySeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUniqueByKey(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestUniqueByKeySeqOnTestSyncExecutor", "[unique_by_key]")
{
  TestUniqueByKeySeqOnTestSyncExecutor();
}

void TestUniqueByKeySeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUniqueByKey(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestUniqueByKeySeqWithAutoChunkSize", "[unique_by_key]")
{
  TestUniqueByKeySeqWithAutoChunkSize();
}

void TestUniqueByKeyUnseq()
{
  TestUniqueByKey(thrust::hpx::unseq);
}
TEST_CASE("TestUniqueByKeyUnseq", "[unique_by_key]")
{
  TestUniqueByKeyUnseq();
}

void TestUniqueByKeyUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestUniqueByKey(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestUniqueByKeyUnseqOnSequencedExecutor", "[unique_by_key]")
{
  TestUniqueByKeyUnseqOnSequencedExecutor();
}

void TestUniqueByKeyUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestUniqueByKey(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestUniqueByKeyUnseqOnTestSyncExecutor", "[unique_by_key]")
{
  TestUniqueByKeyUnseqOnTestSyncExecutor();
}

void TestUniqueByKeyUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestUniqueByKey(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestUniqueByKeyUnseqWithAutoChunkSize", "[unique_by_key]")
{
  TestUniqueByKeyUnseqWithAutoChunkSize();
}
