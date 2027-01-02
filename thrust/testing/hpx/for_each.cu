#include <thrust/for_each.h>

#include "test_executor.h"
#include <unittest/unittest.h>

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_MSVC(4244 4267) // possible loss of data

template <typename T>
class mark_present_for_each
{
public:
  T* ptr;
  _CCCL_HOST_DEVICE void operator()(T x)
  {
    ptr[(int) x] = 1;
  }
};

template <typename ExecutionPolicy>
void TestForEach(ExecutionPolicy exec)
{
  using Vector = thrust::device_vector<int>;
  using T      = typename Vector::value_type;

  Vector input{3, 2, 3, 4, 6};
  Vector ref{0, 0, 1, 1, 1, 0, 1};

  mark_present_for_each<T> f;

  {
    Vector output(7, (T) 0);
    f.ptr = thrust::raw_pointer_cast(output.data());

    typename Vector::iterator result = thrust::for_each(exec, input.begin(), input.end(), f);

    CHECK(output == ref);
    CHECK((result == input.end()));
  }

  {
    Vector output(7, (T) 0);
    f.ptr = thrust::raw_pointer_cast(output.data());

    typename Vector::iterator result = thrust::for_each_n(exec, input.begin(), input.size(), f);

    CHECK(output == ref);
    CHECK((result == input.end()));
  }
}

void TestForEachPar()
{
  TestForEach(thrust::hpx::par);
}
TEST_CASE("TestForEachPar", "[for_each]")
{
  TestForEachPar();
}

void TestForEachParOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestForEach(thrust::hpx::par.on(exec));
}
TEST_CASE("TestForEachParOnSequencedExecutor", "[for_each]")
{
  TestForEachParOnSequencedExecutor();
}

void TestForEachParOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestForEach(thrust::hpx::par.on(exec));
}
TEST_CASE("TestForEachParOnTestSyncExecutor", "[for_each]")
{
  TestForEachParOnTestSyncExecutor();
}

void TestForEachParWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestForEach(thrust::hpx::par.with(acs));
}
TEST_CASE("TestForEachParWithAutoChunkSize", "[for_each]")
{
  TestForEachParWithAutoChunkSize();
}

void TestForEachParUnseq()
{
  TestForEach(thrust::hpx::par_unseq);
}
TEST_CASE("TestForEachParUnseq", "[for_each]")
{
  TestForEachParUnseq();
}

void TestForEachParUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestForEach(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestForEachParUnseqOnSequencedExecutor", "[for_each]")
{
  TestForEachParUnseqOnSequencedExecutor();
}

void TestForEachParUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestForEach(thrust::hpx::par_unseq.on(exec));
}
TEST_CASE("TestForEachParUnseqOnTestSyncExecutor", "[for_each]")
{
  TestForEachParUnseqOnTestSyncExecutor();
}

void TestForEachParUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestForEach(thrust::hpx::par_unseq.with(acs));
}
TEST_CASE("TestForEachParUnseqWithAutoChunkSize", "[for_each]")
{
  TestForEachParUnseqWithAutoChunkSize();
}

void TestForEachSeq()
{
  TestForEach(thrust::hpx::seq);
}
TEST_CASE("TestForEachSeq", "[for_each]")
{
  TestForEachSeq();
}

void TestForEachSeqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestForEach(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestForEachSeqOnSequencedExecutor", "[for_each]")
{
  TestForEachSeqOnSequencedExecutor();
}

void TestForEachSeqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestForEach(thrust::hpx::seq.on(exec));
}
TEST_CASE("TestForEachSeqOnTestSyncExecutor", "[for_each]")
{
  TestForEachSeqOnTestSyncExecutor();
}

void TestForEachSeqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestForEach(thrust::hpx::seq.with(acs));
}
TEST_CASE("TestForEachSeqWithAutoChunkSize", "[for_each]")
{
  TestForEachSeqWithAutoChunkSize();
}

void TestForEachUnseq()
{
  TestForEach(thrust::hpx::unseq);
}
TEST_CASE("TestForEachUnseq", "[for_each]")
{
  TestForEachUnseq();
}

void TestForEachUnseqOnSequencedExecutor()
{
  hpx::execution::sequenced_executor exec{};

  TestForEach(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestForEachUnseqOnSequencedExecutor", "[for_each]")
{
  TestForEachUnseqOnSequencedExecutor();
}

void TestForEachUnseqOnTestSyncExecutor()
{
  test_sync_executor exec{};

  TestForEach(thrust::hpx::unseq.on(exec));
}
TEST_CASE("TestForEachUnseqOnTestSyncExecutor", "[for_each]")
{
  TestForEachUnseqOnTestSyncExecutor();
}

void TestForEachUnseqWithAutoChunkSize()
{
  hpx::execution::experimental::auto_chunk_size acs{};

  TestForEach(thrust::hpx::unseq.with(acs));
}
TEST_CASE("TestForEachUnseqWithAutoChunkSize", "[for_each]")
{
  TestForEachUnseqWithAutoChunkSize();
}

_CCCL_DIAG_POP
