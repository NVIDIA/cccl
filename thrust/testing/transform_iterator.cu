#include <thrust/copy.h>
#include <thrust/device_reference.h>
#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/iterator_traversal_tags.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/logical.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>

#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/type_traits>

#include <cstddef>
#include <memory>
#include <vector>

#include <unittest/unittest.h>

// ensure that we properly support thrust::transform_iterator from cuda::std
TEST_CASE("TestTransformIteratorTraits", "[transform_iterator]")
{
  using func    = ::cuda::std::negate<int>;
  using base_it = thrust::host_vector<int>::iterator;

  using it     = thrust::transform_iterator<func, base_it>;
  using traits = cuda::std::iterator_traits<it>;

  static_assert(cuda::std::is_same_v<traits::difference_type, ptrdiff_t>);
  static_assert(cuda::std::is_same_v<traits::value_type, int>);
  static_assert(cuda::std::is_same_v<traits::pointer, void>); // NOLINT(cccl-simplify-type-traits)
  static_assert(cuda::std::is_same_v<traits::reference, int>);
  static_assert(cuda::std::is_same_v<traits::iterator_category, ::cuda::std::random_access_iterator_tag>);

  static_assert(cuda::std::is_same_v<thrust::iterator_traversal_t<it>, thrust::random_access_traversal_tag>);

  static_assert(cuda::std::__has_random_access_traversal<it>);

  static_assert(!cuda::std::output_iterator<it, int>);
  static_assert(cuda::std::input_iterator<it>);
  static_assert(cuda::std::forward_iterator<it>);
  static_assert(cuda::std::bidirectional_iterator<it>);
  static_assert(cuda::std::random_access_iterator<it>);
  static_assert(!cuda::std::contiguous_iterator<it>);
}

template <class Vector>
void test_transform_iterator()
{
  using T = typename Vector::value_type;

  using UnaryFunction = ::cuda::std::negate<T>;
  using Iterator      = typename Vector::iterator;

  Vector input(4);
  Vector output(4);

  // initialize input
  thrust::sequence(input.begin(), input.end(), 1);

  // construct transform_iterator
  const thrust::transform_iterator<UnaryFunction, Iterator> iter(input.begin(), UnaryFunction());

  thrust::copy(iter, iter + 4, output.begin());

  Vector ref{-1, -2, -3, -4};
  REQUIRE(output == ref);
}
DECLARE_VECTOR_UNITTEST(test_transform_iterator);

template <class Vector>
THRUST_DISABLE_BROKEN_GCC_VECTORIZER void test_make_transform_iterator()
{
  using T = typename Vector::value_type;

  using UnaryFunction = ::cuda::std::negate<T>;
  using Iterator      = typename Vector::iterator;

  Vector input(4);
  Vector output(4);

  // initialize input
  thrust::sequence(input.begin(), input.end(), 1);

  // construct transform_iterator
  const thrust::transform_iterator<UnaryFunction, Iterator> iter(input.begin(), UnaryFunction());

  thrust::copy(thrust::make_transform_iterator(input.begin(), UnaryFunction()),
               thrust::make_transform_iterator(input.end(), UnaryFunction()),
               output.begin());

  Vector ref{-1, -2, -3, -4};
  REQUIRE(output == ref);
}
DECLARE_VECTOR_UNITTEST(test_make_transform_iterator);

template <typename T>
struct TestTransformIteratorReduce
{
  void operator()(const size_t n)
  {
    thrust::host_vector<T> h_data   = unittest::random_samples<T>(n);
    thrust::device_vector<T> d_data = h_data;

    // run on host
    T h_result = thrust::reduce(thrust::make_transform_iterator(h_data.begin(), ::cuda::std::negate<T>()),
                                thrust::make_transform_iterator(h_data.end(), ::cuda::std::negate<T>()));

    // run on device
    T d_result = thrust::reduce(thrust::make_transform_iterator(d_data.begin(), ::cuda::std::negate<T>()),
                                thrust::make_transform_iterator(d_data.end(), ::cuda::std::negate<T>()));

    REQUIRE(h_result == d_result);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestTransformIteratorReduce, IntegralTypes);

struct ExtractValue
{
  int operator()(std::unique_ptr<int> const& n)
  {
    return *n;
  }
};

TEST_CASE("TestTransformIteratorNonCopyable", "[transform_iterator]")
{
  thrust::host_vector<std::unique_ptr<int>> hv(4);
  hv[0] = std::make_unique<int>(1);
  hv[1] = std::make_unique<int>(2);
  hv[2] = std::make_unique<int>(3);
  hv[3] = std::make_unique<int>(4);

  const auto transformed = thrust::make_transform_iterator(hv.begin(), ExtractValue{});
  REQUIRE(transformed[0] == 1);
  REQUIRE(transformed[1] == 2);
  REQUIRE(transformed[2] == 3);
  REQUIRE(transformed[3] == 4);
}

struct flip_value
{
  _CCCL_HOST_DEVICE bool operator()(bool b) const
  {
    return !b;
  }
};

struct pass_ref
{
  _CCCL_HOST_DEVICE const bool& operator()(const bool& b _CCCL_LIFETIMEBOUND) const
  {
    return b;
  }
};

// a user provided functor that forwards its argument
struct forward
{
  template <class Tp>
  constexpr Tp&& operator()(Tp&& t) const noexcept
  {
    return ::cuda::std::forward<Tp>(t);
  }
};

TEST_CASE("TestTransformIteratorReferenceAndValueType", "[transform_iterator]")
{
  using ::cuda::std::is_same_v;
  using ::cuda::std::negate;
  {
    thrust::host_vector<bool> v;

    auto it = v.begin(); // NOLINT(misc-const-correctness)
    static_assert(is_same_v<decltype(it)::reference, bool&>); // ordinary reference
    static_assert(is_same_v<decltype(it)::value_type, bool>);

    // NOLINTNEXTLINE(misc-const-correctness)
    [[maybe_unused]] auto it_tr_val = thrust::make_transform_iterator(it, flip_value{});
    static_assert(is_same_v<decltype(it_tr_val)::reference, bool>);
    static_assert(is_same_v<decltype(it_tr_val)::value_type, bool>);

    [[maybe_unused]] auto it_tr_ref = thrust::make_transform_iterator(it, pass_ref{}); // NOLINT(misc-const-correctness)
    static_assert(is_same_v<decltype(it_tr_ref)::reference, const bool&>);
    static_assert(is_same_v<decltype(it_tr_ref)::value_type, bool>);

    [[maybe_unused]] auto it_tr_fwd = thrust::make_transform_iterator(it, forward{}); // NOLINT(misc-const-correctness)
    static_assert(is_same_v<decltype(it_tr_fwd)::reference, bool&&>);
    static_assert(is_same_v<decltype(it_tr_fwd)::value_type, bool>);

    // NOLINTNEXTLINE(misc-const-correctness)
    [[maybe_unused]] auto it_tr_cid = thrust::make_transform_iterator(it, cuda::std::identity{});
    static_assert(is_same_v<decltype(it_tr_cid)::reference, bool>); // special handling by
                                                                    // transform_iterator_reference
    static_assert(is_same_v<decltype(it_tr_cid)::value_type, bool>);
  }

  {
    thrust::device_vector<bool> v;

    auto it = v.begin(); // NOLINT(misc-const-correctness)
    static_assert(is_same_v<decltype(it)::reference, thrust::device_reference<bool>>); // proxy reference
    static_assert(is_same_v<decltype(it)::value_type, bool>);

    // NOLINTNEXTLINE(misc-const-correctness)
    [[maybe_unused]] auto it_tr_val = thrust::make_transform_iterator(it, flip_value{});
    static_assert(is_same_v<decltype(it_tr_val)::reference, bool>);
    static_assert(is_same_v<decltype(it_tr_val)::value_type, bool>);

    [[maybe_unused]] auto it_tr_ref = thrust::make_transform_iterator(it, pass_ref{}); // NOLINT(misc-const-correctness)
    static_assert(is_same_v<decltype(it_tr_ref)::reference, const bool&>);
    static_assert(is_same_v<decltype(it_tr_ref)::value_type, bool>);

    [[maybe_unused]] auto it_tr_fwd = thrust::make_transform_iterator(it, forward{}); // NOLINT(misc-const-correctness)
    static_assert(is_same_v<decltype(it_tr_fwd)::reference, bool&&>); // wrapped reference is decayed
    static_assert(is_same_v<decltype(it_tr_fwd)::value_type, bool>);

    // NOLINTNEXTLINE(misc-const-correctness)
    [[maybe_unused]] auto it_tr_cid = thrust::make_transform_iterator(it, cuda::std::identity{});
    static_assert(is_same_v<decltype(it_tr_cid)::reference, bool>); // special handling by
                                                                    // transform_iterator_reference
    static_assert(is_same_v<decltype(it_tr_cid)::value_type, bool>);
  }

  {
    std::vector<bool> v;

    auto it = v.begin(); // NOLINT(misc-const-correctness)
    static_assert(is_same_v<decltype(it)::reference, std::vector<bool>::reference>); // proxy reference
    static_assert(is_same_v<decltype(it)::value_type, bool>);

    // NOLINTNEXTLINE(misc-const-correctness)
    [[maybe_unused]] auto it_tr_val = thrust::make_transform_iterator(it, flip_value{});
    static_assert(is_same_v<decltype(it_tr_val)::reference, bool>);
    static_assert(is_same_v<decltype(it_tr_val)::value_type, bool>);

    [[maybe_unused]] auto it_tr_ref = thrust::make_transform_iterator(it, pass_ref{}); // NOLINT(misc-const-correctness)
    static_assert(is_same_v<decltype(it_tr_ref)::reference, const bool&>);
    static_assert(is_same_v<decltype(it_tr_ref)::value_type, bool>);

    [[maybe_unused]] auto it_tr_fwd = thrust::make_transform_iterator(it, forward{}); // NOLINT(misc-const-correctness)
    static_assert(is_same_v<decltype(it_tr_fwd)::reference, bool&&>); // proxy reference is decayed
    static_assert(is_same_v<decltype(it_tr_fwd)::value_type, bool>);

    // NOLINTNEXTLINE(misc-const-correctness)
    [[maybe_unused]] auto it_tr_cid = thrust::make_transform_iterator(it, cuda::std::identity{});
    static_assert(is_same_v<decltype(it_tr_cid)::reference, bool>); // special handling by
                                                                    // transform_iterator_reference
    static_assert(is_same_v<decltype(it_tr_cid)::value_type, bool>);
  }
}

TEST_CASE("TestTransformIteratorIdentity", "[transform_iterator]")
{
  thrust::device_vector<int> v(3, 42);

  REQUIRE(*thrust::make_transform_iterator(v.begin(), cuda::std::identity{}) == 42);
  using namespace thrust::placeholders;
  REQUIRE(*thrust::make_transform_iterator(v.begin(), _1) == 42);
}
