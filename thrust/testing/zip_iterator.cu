#include <thrust/copy.h>
#include <thrust/device_reference.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/find.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/detail/tuple_of_iterator_references.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/iterator_traversal_tags.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>

#include <cuda/iterator>
#include <cuda/std/functional>
#include <cuda/std/iterator>
#include <cuda/std/tuple>
#include <cuda/std/type_traits>

#include <cstddef>
#include <list>

#include <unittest/unittest.h>

// ensure that we properly support thrust::zip_iterator from cuda::std
TEST_CASE("TestZipIteratorTraits", "[zip_iterator]")
{
  using base_it = thrust::host_vector<int>::iterator;

  {
    using it        = thrust::zip_iterator<cuda::std::tuple<base_it, base_it>>;
    using traits    = cuda::std::iterator_traits<it>;
    using reference = thrust::detail::tuple_of_iterator_references<int&, int&>;

    static_assert(cuda::std::is_same_v<traits::difference_type, ptrdiff_t>);
    static_assert(cuda::std::is_same_v<traits::value_type, cuda::std::tuple<int, int>>);
    static_assert(cuda::std::is_same_v<traits::pointer, void>); // NOLINT(cccl-simplify-type-traits)

    static_assert(cuda::std::is_same_v<traits::reference, reference>);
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

  { // working with proxy iterator cuda::discard_iterator
    using it         = thrust::zip_iterator<cuda::std::tuple<base_it, cuda::discard_iterator>>;
    using traits     = cuda::std::iterator_traits<it>;
    using value_type = cuda::std::tuple<int, cuda::discard_iterator::__discard_proxy>;
    using reference  = thrust::detail::tuple_of_iterator_references<int&, cuda::discard_iterator::__discard_proxy>;

    static_assert(cuda::std::is_same_v<traits::iterator_category, cuda::std::random_access_iterator_tag>);
    static_assert(cuda::std::is_same_v<traits::difference_type, cuda::std::ptrdiff_t>);
    static_assert(cuda::std::is_same_v<traits::value_type, value_type>);
    static_assert(cuda::std::is_same_v<traits::reference, reference>);

    static_assert(!cuda::std::output_iterator<it, int>);
    static_assert(cuda::std::input_iterator<it>);
    static_assert(cuda::std::forward_iterator<it>);
    static_assert(cuda::std::bidirectional_iterator<it>);
    static_assert(cuda::std::random_access_iterator<it>);
    static_assert(!cuda::std::contiguous_iterator<it>);
  }

  { // working with proxy iterator cuda::tabulate_output_iterator
    using it =
      thrust::zip_iterator<cuda::std::tuple<base_it, cuda::tabulate_output_iterator<cuda::std::plus<>, short>>>;
    using traits     = cuda::std::iterator_traits<it>;
    using value_type = cuda::std::tuple<int, cuda::__tabulate_proxy<cuda::std::plus<>, short>>;
    using reference =
      thrust::detail::tuple_of_iterator_references<int&, cuda::__tabulate_proxy<cuda::std::plus<>, short>>;

    static_assert(cuda::std::is_same_v<traits::iterator_category, cuda::std::random_access_iterator_tag>);
    static_assert(cuda::std::is_same_v<traits::difference_type, cuda::std::ptrdiff_t>);
    static_assert(cuda::std::is_same_v<traits::value_type, value_type>);
    static_assert(cuda::std::is_same_v<traits::reference, reference>);

    static_assert(!cuda::std::output_iterator<it, int>);
    static_assert(cuda::std::input_iterator<it>);
    static_assert(cuda::std::forward_iterator<it>);
    static_assert(cuda::std::bidirectional_iterator<it>);
    static_assert(cuda::std::random_access_iterator<it>);
    static_assert(!cuda::std::contiguous_iterator<it>);
  }

  { // working with proxy iterator cuda::transform_output_iterator
    using it =
      thrust::zip_iterator<cuda::std::tuple<base_it, cuda::transform_output_iterator<cuda::std::plus<>, short*>>>;
    using traits     = cuda::std::iterator_traits<it>;
    using value_type = cuda::std::tuple<int, cuda::__transform_output_proxy<cuda::std::plus<>, short*>>;
    using reference =
      thrust::detail::tuple_of_iterator_references<int&, cuda::__transform_output_proxy<cuda::std::plus<>, short*>>;

    static_assert(cuda::std::is_same_v<traits::iterator_category, cuda::std::random_access_iterator_tag>);
    static_assert(cuda::std::is_same_v<traits::difference_type, cuda::std::ptrdiff_t>);
    static_assert(cuda::std::is_same_v<traits::value_type, value_type>);
    static_assert(cuda::std::is_same_v<traits::reference, reference>);

    static_assert(!cuda::std::output_iterator<it, int>);
    static_assert(cuda::std::input_iterator<it>);
    static_assert(cuda::std::forward_iterator<it>);
    static_assert(cuda::std::bidirectional_iterator<it>);
    static_assert(cuda::std::random_access_iterator<it>);
    static_assert(!cuda::std::contiguous_iterator<it>);
  }

  { // working with proxy iterator cuda::transform_input_output_iterator
    using it = thrust::zip_iterator<
      cuda::std::tuple<base_it, cuda::transform_input_output_iterator<cuda::std::negate<>, cuda::std::plus<>, short*>>>;
    using traits     = cuda::std::iterator_traits<it>;
    using value_type = cuda::std::tuple<int, int>;
    using reference  = thrust::detail::tuple_of_iterator_references<
      int&,
      cuda::__transform_input_output_proxy<cuda::std::negate<>, cuda::std::plus<>, short*>>;

    static_assert(cuda::std::is_same_v<traits::iterator_category, cuda::std::random_access_iterator_tag>);
    static_assert(cuda::std::is_same_v<traits::difference_type, cuda::std::ptrdiff_t>);
    static_assert(cuda::std::is_same_v<traits::value_type, value_type>);
    static_assert(cuda::std::is_same_v<traits::reference, reference>);

    static_assert(!cuda::std::output_iterator<it, int>);
    static_assert(cuda::std::input_iterator<it>);
    static_assert(cuda::std::forward_iterator<it>);
    static_assert(cuda::std::bidirectional_iterator<it>);
    static_assert(cuda::std::random_access_iterator<it>);
    static_assert(!cuda::std::contiguous_iterator<it>);
  }
}

template <typename T>
struct TestZipIteratorConstructionFromIterators
{
  template <typename Vector>
  void test()
  {
    Vector v0(4);
    Vector v1(4);
    Vector v2(4);

    // initialize input
    thrust::sequence(v0.begin(), v0.end());
    thrust::sequence(v1.begin(), v1.end());
    thrust::sequence(v2.begin(), v2.end());

    using IteratorTuple = cuda::std::tuple<typename Vector::iterator, typename Vector::iterator>;
    using ZipIterator   = thrust::zip_iterator<IteratorTuple>;

    // test construction
    const thrust::zip_iterator iter0(v0.begin(), v1.begin());
    REQUIRE(iter0 == ZipIterator{cuda::std::make_tuple(v0.begin(), v1.begin())});
  }

  void operator()()
  {
    test<thrust::host_vector<T>>();
    test<thrust::device_vector<T>>();
  }
};
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestZipIteratorConstructionFromIterators, unittest::type_list<int>);

template <typename T>
struct TestZipIteratorManipulation
{
  template <typename Vector>
  void test()
  {
    Vector v0(4);
    Vector v1(4);
    Vector v2(4);

    // initialize input
    thrust::sequence(v0.begin(), v0.end());
    thrust::sequence(v1.begin(), v1.end());
    thrust::sequence(v2.begin(), v2.end());

    using IteratorTuple = cuda::std::tuple<typename Vector::iterator, typename Vector::iterator>;
    IteratorTuple t     = cuda::std::make_tuple(v0.begin(), v1.begin());
    using ZipIterator   = thrust::zip_iterator<IteratorTuple>;

    // test construction from tuple
    const ZipIterator iter0 = thrust::make_zip_iterator(t);
    REQUIRE(iter0 == ZipIterator{t});
    REQUIRE((v0.begin() == cuda::std::get<0>(iter0.get_iterator_tuple())));
    REQUIRE((v1.begin() == cuda::std::get<1>(iter0.get_iterator_tuple())));
    static_assert(cuda::std::is_same_v<decltype(thrust::zip_iterator{t}), ZipIterator>); // CTAD

    // test construction from pack
    const ZipIterator iter0_pack = thrust::make_zip_iterator(v0.begin(), v1.begin());
    REQUIRE((iter0_pack == ZipIterator{v0.begin(), v1.begin()}));
    REQUIRE((v0.begin() == cuda::std::get<0>(iter0_pack.get_iterator_tuple())));
    REQUIRE((v1.begin() == cuda::std::get<1>(iter0_pack.get_iterator_tuple())));
    static_assert(cuda::std::is_same_v<decltype(thrust::zip_iterator{v0.begin(), v1.begin()}), ZipIterator>); // CTAD

    // test dereference
    REQUIRE(*v0.begin() == cuda::std::get<0>(*iter0));
    REQUIRE(*v1.begin() == cuda::std::get<1>(*iter0));

    // test equality
    const ZipIterator iter1 = iter0;
    const ZipIterator iter2 = thrust::make_zip_iterator(v0.begin(), v2.begin());
    const ZipIterator iter3 = thrust::make_zip_iterator(v1.begin(), v2.begin());
    REQUIRE(iter0 == iter1);
    REQUIRE(iter0 == iter2);
    REQUIRE_FALSE(iter0 == iter3);

    // test inequality
    REQUIRE_FALSE(iter0 != iter1);
    REQUIRE_FALSE(iter0 != iter2);
    REQUIRE(iter0 != iter3);

    // test advance
    ZipIterator iter4 = iter0 + 1;
    REQUIRE((v0.begin() + 1 == cuda::std::get<0>(iter4.get_iterator_tuple())));
    REQUIRE((v1.begin() + 1 == cuda::std::get<1>(iter4.get_iterator_tuple())));

    // test pre-increment
    ++iter4;
    REQUIRE((v0.begin() + 2 == cuda::std::get<0>(iter4.get_iterator_tuple())));
    REQUIRE((v1.begin() + 2 == cuda::std::get<1>(iter4.get_iterator_tuple())));

    // test post-increment
    iter4++;
    REQUIRE((v0.begin() + 3 == cuda::std::get<0>(iter4.get_iterator_tuple())));
    REQUIRE((v1.begin() + 3 == cuda::std::get<1>(iter4.get_iterator_tuple())));

    // test pre-decrement
    --iter4;
    REQUIRE((v0.begin() + 2 == cuda::std::get<0>(iter4.get_iterator_tuple())));
    REQUIRE((v1.begin() + 2 == cuda::std::get<1>(iter4.get_iterator_tuple())));

    // test post-decrement
    iter4--;
    REQUIRE((v0.begin() + 1 == cuda::std::get<0>(iter4.get_iterator_tuple())));
    REQUIRE((v1.begin() + 1 == cuda::std::get<1>(iter4.get_iterator_tuple())));

    // test difference
    REQUIRE(1 == iter4 - iter0);
    REQUIRE(-1 == iter0 - iter4);
  }

  void operator()()
  {
    test<thrust::host_vector<T>>();
    test<thrust::device_vector<T>>();
  }
};
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestZipIteratorManipulation, unittest::type_list<int>);
static_assert(cuda::std::is_trivially_copy_constructible_v<thrust::zip_iterator<cuda::std::tuple<int*, int*>>>);

template <typename T>
struct TestZipIteratorReference
{
  void operator()()
  {
    // test host types
    using Iterator1      = typename thrust::host_vector<T>::iterator;
    using Iterator2      = typename thrust::host_vector<T>::const_iterator;
    using IteratorTuple1 = cuda::std::tuple<Iterator1, Iterator2>;
    using ZipIterator1   = thrust::zip_iterator<IteratorTuple1>;

    using zip_iterator_reference_type1 = thrust::detail::it_reference_t<ZipIterator1>;

    thrust::host_vector<T> h_variable(1);

    using reference_type1 = cuda::std::tuple<T&, const T&>;

    reference_type1 ref1(*h_variable.begin(), *h_variable.cbegin());
    zip_iterator_reference_type1 test1(*h_variable.begin(), *h_variable.cbegin());

    REQUIRE((ref1 == test1));
    REQUIRE(cuda::std::get<0>(ref1) == cuda::std::get<0>(test1));
    REQUIRE(cuda::std::get<1>(ref1) == cuda::std::get<1>(test1));

    // test device types
    using Iterator3      = typename thrust::device_vector<T>::iterator;
    using Iterator4      = typename thrust::device_vector<T>::const_iterator;
    using IteratorTuple2 = cuda::std::tuple<Iterator3, Iterator4>;
    using ZipIterator2   = thrust::zip_iterator<IteratorTuple2>;

    using zip_iterator_reference_type2 = thrust::detail::it_reference_t<ZipIterator2>;

    thrust::device_vector<T> d_variable(1);

    using reference_type2 = cuda::std::tuple<thrust::device_reference<T>, thrust::device_reference<const T>>;

    reference_type2 ref2(*d_variable.begin(), *d_variable.cbegin());
    zip_iterator_reference_type2 test2(*d_variable.begin(), *d_variable.cbegin());

    REQUIRE((ref2 == test2));
    REQUIRE(cuda::std::get<0>(ref2) == cuda::std::get<0>(test2));
    REQUIRE(cuda::std::get<1>(ref2) == cuda::std::get<1>(test2));
  } // end operator()()
};
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestZipIteratorReference, NumericTypes);

template <typename Vector>
void test_zip_iterator_copy()
{
  using T = typename Vector::value_type;

  Vector input0(4);
  Vector input1(4);
  Vector output0(4);
  Vector output1(4);

  // initialize input
  thrust::sequence(input0.begin(), input0.end(), T{0});
  thrust::sequence(input1.begin(), input1.end(), T{13});

  thrust::copy(thrust::make_zip_iterator(input0.begin(), input1.begin()),
               thrust::make_zip_iterator(input0.end(), input1.end()),
               thrust::make_zip_iterator(output0.begin(), output1.begin()));

  REQUIRE(input0 == output0);
  REQUIRE(input1 == output1);
}
DECLARE_VECTOR_UNITTEST(test_zip_iterator_copy);

struct SumTwoTuple
{
  template <typename Tuple>
  _CCCL_HOST_DEVICE cuda::std::remove_reference_t<cuda::std::tuple_element_t<0, Tuple>> operator()(Tuple x) const
  {
    return cuda::std::get<0>(x) + cuda::std::get<1>(x);
  }
}; // end SumTwoTuple

struct SumThreeTuple
{
  template <typename Tuple>
  _CCCL_HOST_DEVICE cuda::std::remove_reference_t<cuda::std::tuple_element_t<0, Tuple>> operator()(Tuple x) const
  {
    return cuda::std::get<0>(x) + cuda::std::get<1>(x) + cuda::std::get<2>(x);
  }
}; // end SumThreeTuple

template <typename T>
struct TestZipIteratorTransform
{
  void operator()(const size_t n)
  {
    thrust::host_vector<T> h_data0 = unittest::random_samples<T>(n);
    thrust::host_vector<T> h_data1 = unittest::random_samples<T>(n);
    thrust::host_vector<T> h_data2 = unittest::random_samples<T>(n);

    thrust::device_vector<T> d_data0 = h_data0;
    thrust::device_vector<T> d_data1 = h_data1;
    thrust::device_vector<T> d_data2 = h_data2;

    thrust::host_vector<T> h_result(n);
    thrust::device_vector<T> d_result(n);

    // Tuples with 2 elements
    thrust::transform(thrust::make_zip_iterator(h_data0.begin(), h_data1.begin()),
                      thrust::make_zip_iterator(h_data0.end(), h_data1.end()),
                      h_result.begin(),
                      SumTwoTuple());
    thrust::transform(thrust::make_zip_iterator(d_data0.begin(), d_data1.begin()),
                      thrust::make_zip_iterator(d_data0.end(), d_data1.end()),
                      d_result.begin(),
                      SumTwoTuple());
    REQUIRE(h_result == d_result);

    // Tuples with 3 elements
    thrust::transform(thrust::make_zip_iterator(h_data0.begin(), h_data1.begin(), h_data2.begin()),
                      thrust::make_zip_iterator(h_data0.end(), h_data1.end(), h_data2.end()),
                      h_result.begin(),
                      SumThreeTuple());
    thrust::transform(thrust::make_zip_iterator(d_data0.begin(), d_data1.begin(), d_data2.begin()),
                      thrust::make_zip_iterator(d_data0.end(), d_data1.end(), d_data2.end()),
                      d_result.begin(),
                      SumThreeTuple());
    REQUIRE(h_result == d_result);
  }
};
DECLARE_GENERIC_SIZED_UNITTEST_WITH_TYPES(TestZipIteratorTransform, ThirtyTwoBitTypes);

TEST_CASE("TestZipIteratorCopyAoSToSoA", "[zip_iterator]")
{
  const size_t n = 1;

  using structure                  = cuda::std::tuple<int, int>;
  using host_array_of_structures   = thrust::host_vector<structure>;
  using device_array_of_structures = thrust::device_vector<structure>;

  using host_structure_of_arrays =
    thrust::zip_iterator<cuda::std::tuple<thrust::host_vector<int>::iterator, thrust::host_vector<int>::iterator>>;

  using device_structure_of_arrays =
    thrust::zip_iterator<cuda::std::tuple<thrust::device_vector<int>::iterator, thrust::device_vector<int>::iterator>>;

  host_array_of_structures h_aos(n, cuda::std::make_tuple(7, 13));
  device_array_of_structures d_aos(n, cuda::std::make_tuple(7, 13));

  // host to host
  thrust::host_vector<int> h_field0(n);
  thrust::host_vector<int> h_field1(n);
  const host_structure_of_arrays h_soa = thrust::make_zip_iterator(h_field0.begin(), h_field1.begin());

  thrust::copy(h_aos.begin(), h_aos.end(), h_soa);
  REQUIRE((cuda::std::make_tuple(7, 13) == h_soa[0]));

  // host to device
  thrust::device_vector<int> d_field0(n);
  thrust::device_vector<int> d_field1(n);
  const device_structure_of_arrays d_soa = thrust::make_zip_iterator(d_field0.begin(), d_field1.begin());

  thrust::copy(h_aos.begin(), h_aos.end(), d_soa);
  REQUIRE((cuda::std::make_tuple(7, 13) == d_soa[0]));

  // device to device
  thrust::fill(d_field0.begin(), d_field0.end(), 0);
  thrust::fill(d_field1.begin(), d_field1.end(), 0);

  thrust::copy(d_aos.begin(), d_aos.end(), d_soa);
  REQUIRE((cuda::std::make_tuple(7, 13) == d_soa[0]));

  // device to host
  thrust::fill(h_field0.begin(), h_field0.end(), 0);
  thrust::fill(h_field1.begin(), h_field1.end(), 0);

  thrust::copy(d_aos.begin(), d_aos.end(), h_soa);
  REQUIRE((cuda::std::make_tuple(7, 13) == h_soa[0]));
}

TEST_CASE("TestZipIteratorCopySoAToAoS", "[zip_iterator]")
{
  const size_t n = 1;

  using structure                  = cuda::std::tuple<int, int>;
  using host_array_of_structures   = thrust::host_vector<structure>;
  using device_array_of_structures = thrust::device_vector<structure>;

  using host_structure_of_arrays =
    thrust::zip_iterator<cuda::std::tuple<thrust::host_vector<int>::iterator, thrust::host_vector<int>::iterator>>;

  using device_structure_of_arrays =
    thrust::zip_iterator<cuda::std::tuple<thrust::device_vector<int>::iterator, thrust::device_vector<int>::iterator>>;

  thrust::host_vector<int> h_field0(n, 7);
  thrust::host_vector<int> h_field1(n, 13);
  thrust::device_vector<int> d_field0(n, 7);
  thrust::device_vector<int> d_field1(n, 13);

  const host_structure_of_arrays h_soa   = thrust::make_zip_iterator(h_field0.begin(), h_field1.begin());
  const device_structure_of_arrays d_soa = thrust::make_zip_iterator(d_field0.begin(), d_field1.begin());

  host_array_of_structures h_aos(n);
  device_array_of_structures d_aos(n);

  // host to host
  thrust::fill(h_aos.begin(), h_aos.end(), cuda::std::make_tuple(0, 0));

  thrust::copy(h_soa, h_soa + n, h_aos.begin());
  REQUIRE((7 == cuda::std::get<0>(h_soa[0])));
  REQUIRE((13 == cuda::std::get<1>(h_soa[0])));

  // host to device
  thrust::fill(d_aos.begin(), d_aos.end(), cuda::std::make_tuple(0, 0));

  thrust::copy(h_soa, h_soa + n, d_aos.begin());
  REQUIRE((7 == cuda::std::get<0>(d_soa[0])));
  REQUIRE((13 == cuda::std::get<1>(d_soa[0])));

  // device to device
  thrust::fill(d_aos.begin(), d_aos.end(), cuda::std::make_tuple(0, 0));

  thrust::copy(d_soa, d_soa + n, d_aos.begin());
  REQUIRE((7 == cuda::std::get<0>(d_soa[0])));
  REQUIRE((13 == cuda::std::get<1>(d_soa[0])));

  // device to host
  thrust::fill(h_aos.begin(), h_aos.end(), cuda::std::make_tuple(0, 0));

  thrust::copy(d_soa, d_soa + n, h_aos.begin());
  REQUIRE((7 == cuda::std::get<0>(h_soa[0])));
  REQUIRE((13 == cuda::std::get<1>(h_soa[0])));
}

template <typename T>
void test_zip_iterator_dereference_to_value_type(const T& t)
{
  thrust::device_vector<T> data(1, t);

  // verify that storing the result of dereferencing a zip_iterator and then subsequently converting to its value type
  // is handled correctly

  auto a = thrust::make_zip_iterator(data.begin());
  static_assert(cuda::std::is_same_v<cuda::std::tuple<T>, cuda::std::iter_value_t<decltype(a)>>);

  auto b = a[0];
  static_assert(
    cuda::std::is_same_v<thrust::detail::tuple_of_iterator_references<thrust::device_reference<T>>, decltype(b)>);

  // verify that the stored tuple_of_iterator_references<device_reference<T>> can be cast to tuple<T>
  auto c = cuda::std::tuple<T>(b);
  static_assert(cuda::std::is_same_v<cuda::std::tuple<T>, decltype(c)>);

  REQUIRE((c == cuda::std::make_tuple(t)));
}

TEST_CASE("TestZipIteratorDereferenceToValue", "[zip_iterator]")
{
  test_zip_iterator_dereference_to_value_type(1);
  test_zip_iterator_dereference_to_value_type(cuda::std::make_tuple(1));
  test_zip_iterator_dereference_to_value_type(cuda::std::make_tuple(1, cuda::std::make_tuple(1)));
  test_zip_iterator_dereference_to_value_type(cuda::std::make_tuple(1, cuda::std::make_tuple(1, 1)));
  test_zip_iterator_dereference_to_value_type(
    cuda::std::make_tuple(cuda::std::make_tuple(1), cuda::std::make_tuple(1, 1)));
}

TEST_CASE("TestZipIteratorNestedCopy", "[zip_iterator]")
{
  using T = int;

  {
    thrust::device_vector<T> a(10, 1);
    thrust::device_vector<cuda::std::tuple<cuda::std::tuple<T>>> b(a.size());

    thrust::copy_n(thrust::make_zip_iterator(thrust::make_zip_iterator(a.begin())), a.size(), b.begin());

    const decltype(b) b_expected(b.size(), cuda::std::make_tuple(cuda::std::make_tuple(1)));

    REQUIRE((b == b_expected));
  }

  {
    thrust::device_vector<T> a(10, 1);
    thrust::device_vector<cuda::std::tuple<cuda::std::tuple<T, T>, cuda::std::tuple<T, T>>> b(a.size());

    thrust::copy_n(thrust::make_zip_iterator(thrust::make_zip_iterator(a.begin(), a.begin()),
                                             thrust::make_zip_iterator(a.begin(), a.begin())),
                   a.size(),
                   b.begin());

    const decltype(b) b_expected(
      b.size(), cuda::std::make_tuple(cuda::std::make_tuple(1, 1), cuda::std::make_tuple(1, 1)));

    REQUIRE((b == b_expected));
  }

  {
    thrust::device_vector<cuda::std::tuple<T, T>> a(10, cuda::std::make_tuple(1, 1));
    thrust::device_vector<
      cuda::std::tuple<cuda::std::tuple<T, T>, cuda::std::tuple<T, T>, cuda::std::tuple<T, T>, cuda::std::tuple<T, T>>>
      b(a.size());

    thrust::copy_n(thrust::make_zip_iterator(a.begin(), a.begin(), a.begin(), a.begin()), a.size(), b.begin());

    const decltype(b) b_expected(
      b.size(),
      cuda::std::make_tuple(cuda::std::make_tuple(1, 1),
                            cuda::std::make_tuple(1, 1),
                            cuda::std::make_tuple(1, 1),
                            cuda::std::make_tuple(1, 1)));

    REQUIRE((b == b_expected));
  }
}

// See https://github.com/NVIDIA/cccl/issues/9773
TEST_CASE("TestZipIteratorComparison", "[zip_iterator]")
{
  using T = int;

  thrust::device_vector<T> a{5, 4, 3, 2, 1, 0};
  thrust::device_vector<T> b{1, 2, 3, 4, 5, 6};

  {
    static_assert(
      cuda::std::is_convertible_v<thrust::detail::tuple_of_iterator_references<int&, int&>, cuda::std::tuple<int, int>>);
    auto iter = thrust::make_zip_iterator(a.data(), b.data());
    auto pos  = thrust::find(iter, iter + 6, cuda::std::tuple{4, 2});
    REQUIRE((pos == iter + 1));
  }

  {
    auto iter = thrust::make_zip_iterator(a.begin(), b.begin());
    auto pos  = thrust::find(iter, iter + 6, cuda::std::tuple{4, 2});
    REQUIRE((pos == iter + 1));
  }
}

// the end of a std::list cannot be advanced to its begin, so the distance has to be measured from begin to end
TEST_CASE("TestZipIteratorDistanceBidirectional", "[zip_iterator]")
{
  const std::list<int> keys{1, 2, 3};
  const thrust::host_vector<int> values{4, 5, 6};

  const auto first = thrust::make_zip_iterator(keys.begin(), values.begin());
  const auto last  = thrust::make_zip_iterator(keys.end(), values.end());

  REQUIRE(cuda::std::distance(first, last) == 3);
  REQUIRE(last - first == 3);
  REQUIRE(cuda::std::distance(first, first) == 0);
}
