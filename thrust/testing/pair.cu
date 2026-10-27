#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/pair.h>
#include <thrust/swap.h>
#include <thrust/tuple.h>

#include <type_traits>
#include <utility>

#include <unittest/unittest.h>

template <typename T>
struct TestPairManipulation
{
  void operator()()
  {
    using P = thrust::pair<T, T>;

    // test null constructor
    P p1;
    REQUIRE(T(0) == p1.first);
    REQUIRE(T(0) == p1.second);

    // test individual value manipulation
    p1.first  = T(1);
    p1.second = T(2);
    REQUIRE(T(1) == p1.first);
    REQUIRE(T(2) == p1.second);

    // test copy constructor
    P p2(p1); // NOLINT(misc-const-correctness)
    REQUIRE(p1.first == p2.first);
    REQUIRE(p1.second == p2.second);

    // test copy from std::pair constructor
    std::pair<T, T> sp(p1.first, p1.second);
    REQUIRE(p1.first == sp.first);
    REQUIRE(p1.second == sp.second);

    // test initialization
    const P p3 = p2; // NOLINT(performance-unnecessary-copy-initialization)
    REQUIRE(p2.first == p3.first);
    REQUIRE(p2.second == p3.second);

    // test initialization from std::pair
    P p4 = sp;
    REQUIRE(sp.first == p4.first);
    REQUIRE(sp.second == p4.second);

    // test copy from pair
    p4.first  = T(2);
    p4.second = T(3);

    P p5;
    p5 = p4;
    REQUIRE(p4.first == p5.first);
    REQUIRE(p4.second == p5.second);

    // test copy from std::pair
    sp.first  = T(4);
    sp.second = T(5);

    P p6;
    p6 = sp;
    REQUIRE(sp.first == p6.first);
    REQUIRE(sp.second == p6.second);

    // test initialization from make_pair
    P p7 = thrust::make_pair(T(6), T(7));
    REQUIRE(T(6) == p7.first);
    REQUIRE(T(7) == p7.second);

    // test copy from make_pair
    p7 = thrust::make_pair(T(8), T(9));
    REQUIRE(T(8) == p7.first);
    REQUIRE(T(9) == p7.second);
  }
};
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestPairManipulation, NumericTypes);

template <typename T>
struct TestPairComparison
{
  void operator()()
  {
    using P = thrust::pair<T, T>;

    P x;
    P y;

    // test operator ==
    x.first = x.second = y.first = y.second = T(0);
    REQUIRE(x == y);
    REQUIRE(y == x);

    x.first = y.first = y.second = T(0);
    x.second                     = T(1);
    REQUIRE_FALSE(x == y);
    REQUIRE_FALSE(y == x);

    // test operator<
    x.first  = T(0);
    x.second = T(0);
    y.first  = T(0);
    y.second = T(0);
    REQUIRE_FALSE(x < y);
    REQUIRE_FALSE(y < x);

    x.first  = T(0);
    x.second = T(1);
    y.first  = T(2);
    y.second = T(3);
    REQUIRE(x < y);
    REQUIRE_FALSE(y < x);

    x.first  = T(0);
    x.second = T(0);
    y.first  = T(0);
    y.second = T(1);
    REQUIRE(x < y);
    REQUIRE_FALSE(y < x);

    x.first  = T(0);
    x.second = T(1);
    y.first  = T(0);
    y.second = T(2);
    REQUIRE(x < y);
    REQUIRE_FALSE(y < x);

    // test operator!=
    x.first = y.first = y.second = T(0);
    x.second                     = T(1);
    REQUIRE(x != y);
    REQUIRE(y != x);

    x.first = x.second = y.first = y.second = T(0);
    REQUIRE_FALSE(x != y);
    REQUIRE_FALSE(y != x);

    // test operator>
    x.first  = T(0);
    x.second = T(0);
    y.first  = T(0);
    y.second = T(0);
    REQUIRE_FALSE(x > y);
    REQUIRE_FALSE(y > x);

    x.first  = T(2);
    x.second = T(3);
    y.first  = T(0);
    y.second = T(1);
    REQUIRE(x > y);
    REQUIRE_FALSE(y > x);

    x.first  = T(0);
    x.second = T(1);
    y.first  = T(0);
    y.second = T(0);
    REQUIRE(x > y);
    REQUIRE_FALSE(y > x);

    x.first  = T(0);
    x.second = T(2);
    y.first  = T(0);
    y.second = T(1);
    REQUIRE(x > y);
    REQUIRE_FALSE(y > x);

    // test operator <=
    x.first = x.second = y.first = y.second = T(0);
    REQUIRE(x <= y);
    REQUIRE(y <= x);

    x.first = y.first = y.second = T(0);
    x.second                     = T(1);
    REQUIRE_FALSE(x <= y);

    x.first  = T(0);
    x.second = T(1);
    y.first  = T(2);
    y.second = T(3);
    REQUIRE(x <= y);
    REQUIRE_FALSE(y <= x);

    x.first  = T(0);
    x.second = T(0);
    y.first  = T(0);
    y.second = T(1);
    REQUIRE(x <= y);
    REQUIRE_FALSE(y <= x);

    x.first  = T(0);
    x.second = T(1);
    y.first  = T(0);
    y.second = T(2);
    REQUIRE(x <= y);
    REQUIRE_FALSE(y <= x);

    // test operator >=
    x.first = x.second = y.first = y.second = T(0);
    REQUIRE(x >= y);
    REQUIRE(y >= x);

    x.first = x.second = y.first = T(0);
    y.second                     = T(1);
    REQUIRE_FALSE(x >= y);

    x.first  = T(2);
    x.second = T(3);
    y.first  = T(0);
    y.second = T(1);
    REQUIRE(x >= y);
    REQUIRE_FALSE(y >= x);

    x.first  = T(0);
    x.second = T(1);
    y.first  = T(0);
    y.second = T(0);
    REQUIRE(x >= y);
    REQUIRE_FALSE(y >= x);

    x.first  = T(0);
    x.second = T(2);
    y.first  = T(0);
    y.second = T(1);
    REQUIRE(x >= y);
    REQUIRE_FALSE(y >= x);
  }
};
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestPairComparison, NumericTypes);

template <typename T>
struct TestPairGet
{
  void operator()()
  {
    thrust::host_vector<T> data = unittest::random_integers<T>(2);

    thrust::pair<T, T> p(data[0], data[1]);

    REQUIRE(data[0] == cuda::std::get<0>(p));
    REQUIRE(data[1] == cuda::std::get<1>(p));
  }
};
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestPairGet, BuiltinNumericTypes);

using PairConstVolatileTypes =
  unittest::type_list<thrust::pair<int, float>, thrust::pair<int, float> const, thrust::pair<int, float> const volatile>;

template <typename Pair>
struct TestPairTupleSize
{
  void operator()()
  {
    // NOLINTNEXTLINE(cccl-modernize-type-traits): Test the class trait API.
    REQUIRE(2 == static_cast<int>(thrust::tuple_size<Pair>::value));
  }
};
DECLARE_GENERIC_UNITTEST_WITH_TYPES(TestPairTupleSize, PairConstVolatileTypes);

TEST_CASE("TestPairTupleElement", "[pair]")
{
  // NOLINTNEXTLINE(cccl-modernize-type-traits): Test the nested type API.
  using type0 = thrust::tuple_element<0, thrust::pair<int, float>>::type;
  // NOLINTNEXTLINE(cccl-modernize-type-traits): Test the nested type API.
  using type1 = thrust::tuple_element<1, thrust::pair<int, float>>::type;
  static_assert(std::is_same_v<int, type0>);
  static_assert(std::is_same_v<float, type1>);

  // NOLINTNEXTLINE(cccl-modernize-type-traits): Test the nested type API.
  using c_type0 = thrust::tuple_element<0, thrust::pair<int, float> const>::type;
  // NOLINTNEXTLINE(cccl-modernize-type-traits): Test the nested type API.
  using c_type1 = thrust::tuple_element<1, thrust::pair<int, float> const>::type;
  static_assert(std::is_same_v<int const, c_type0>);
  static_assert(std::is_same_v<float const, c_type1>);

  // NOLINTNEXTLINE(cccl-modernize-type-traits): Test the nested type API.
  using v_type0 = thrust::tuple_element<0, thrust::pair<int, float> volatile>::type;
  // NOLINTNEXTLINE(cccl-modernize-type-traits): Test the nested type API.
  using v_type1 = thrust::tuple_element<1, thrust::pair<int, float> volatile>::type;
  static_assert(std::is_same_v<int volatile, v_type0>);
  static_assert(std::is_same_v<float volatile, v_type1>);

  // NOLINTNEXTLINE(cccl-modernize-type-traits): Test the nested type API.
  using cv_type0 = thrust::tuple_element<0, thrust::pair<int, float> const volatile>::type;
  // NOLINTNEXTLINE(cccl-modernize-type-traits): Test the nested type API.
  using cv_type1 = thrust::tuple_element<1, thrust::pair<int, float> const volatile>::type;
  static_assert(std::is_same_v<int const volatile, cv_type0>);
  static_assert(std::is_same_v<float const volatile, cv_type1>);
}

TEST_CASE("TestPairSwap", "[pair]")
{
  const int x = 7;
  const int y = 13;

  const int z = 42;
  const int w = 0;

  thrust::pair<int, int> a(x, y);
  thrust::pair<int, int> b(z, w);

  using ::cuda::std::swap;
  swap(a, b);

  REQUIRE(z == a.first);
  REQUIRE(w == a.second);
  REQUIRE(x == b.first);
  REQUIRE(y == b.second);

  using swappable_pair = thrust::pair<user_swappable, user_swappable>;

  thrust::host_vector<swappable_pair> h_v1(1);
  thrust::host_vector<swappable_pair> h_v2(1);
  thrust::device_vector<swappable_pair> d_v1(1);
  thrust::device_vector<swappable_pair> d_v2(1);

  thrust::swap_ranges(h_v1.begin(), h_v1.end(), h_v2.begin());
  thrust::swap_ranges(d_v1.begin(), d_v1.end(), d_v2.begin());

  const swappable_pair ref(user_swappable(true), user_swappable(true));

  REQUIRE(ref == h_v1[0]);
  REQUIRE(ref == h_v1[0]);
  REQUIRE(ref == (swappable_pair) d_v1[0]);
  REQUIRE(ref == (swappable_pair) d_v1[0]);
}

TEST_CASE("TestPairStructuredBindings", "[pair]")
{
  const int a = 42;
  const int b = 1337;
  thrust::pair<int, int> p(a, b); // NOLINT(misc-const-correctness)

  auto [a2, b2] = p;
  REQUIRE(a == a2);
  REQUIRE(b == b2);
}

TEST_CASE("TestPairCTAD", "[pair]")
{
  const int a = 42;
  const int b = 1337;
  thrust::pair p(a, b); // NOLINT(misc-const-correctness)

  auto [a2, b2] = p;
  REQUIRE(a == a2);
  REQUIRE(b == b2);
}
