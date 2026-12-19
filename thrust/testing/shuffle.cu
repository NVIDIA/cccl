#include <thrust/detail/config.h>

#include <thrust/copy.h>
#include <thrust/detail/random_bijection.h>
#include <thrust/detail/temporary_array.h>
#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/gather.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/shuffle_iterator.h>
#include <thrust/random.h>
#include <thrust/scatter.h>
#include <thrust/sequence.h>
#include <thrust/shuffle.h>
#include <thrust/sort.h>
#include <thrust/transform.h>

#include <cuda/std/algorithm>
#include <cuda/std/cmath>
#include <cuda/std/numbers>
#include <cuda/std/random>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <vector>

#include <unittest/unittest.h>

struct iterator_shuffle_copy
{
  template <typename Iterator, typename ResultIterator>
  void operator()(Iterator first, Iterator last, ResultIterator result, thrust::default_random_engine& g)
  {
    auto shuffle_iter = thrust::make_shuffle_iterator(static_cast<uint64_t>(last - first), g);
    thrust::gather(shuffle_iter, shuffle_iter + (last - first), first, result);
  }
};

struct iterator_shuffle
{
  template <typename Iterator>
  void operator()(Iterator first, Iterator last, thrust::default_random_engine& g)
  {
    using thrust::system::detail::generic::select_system;
    using InputType = typename thrust::detail::it_value_t<Iterator>;
    using System    = typename thrust::iterator_system<Iterator>::type;
    System system;
    auto policy = select_system(system);
    thrust::detail::temporary_array<InputType, System> temp(policy, first, last);
    iterator_shuffle_copy{}(temp.begin(), temp.end(), first, g);
  }
};

struct thrust_shuffle
{
  template <typename Iterator>
  void operator()(Iterator first, Iterator last, thrust::default_random_engine& g)
  {
    thrust::shuffle(first, last, g);
  }
};

struct thrust_shuffle_copy
{
  template <typename Iterator>
  void operator()(Iterator first, Iterator last, Iterator result, thrust::default_random_engine& g)
  {
    thrust::shuffle_copy(first, last, result, g);
  }
};

template <class ShuffleFunc, typename Vector>
void test_shuffle_simple_base()
{
  Vector data{0, 1, 2, 3, 4};
  Vector shuffled(data.begin(), data.end());
  thrust::default_random_engine g(2);
  ShuffleFunc{}(shuffled.begin(), shuffled.end(), g);
  thrust::sort(shuffled.begin(), shuffled.end());
  // Check all of our data is present
  // This only tests for strange conditions like duplicated elements
  REQUIRE(shuffled == data);
}
template <typename Vector>
void test_shuffle_simple()
{
  test_shuffle_simple_base<thrust_shuffle, Vector>();
}
template <typename Vector>
void test_shuffle_simple_iterator()
{
  test_shuffle_simple_base<iterator_shuffle, Vector>();
}
DECLARE_VECTOR_UNITTEST(test_shuffle_simple);
DECLARE_VECTOR_UNITTEST(test_shuffle_simple_iterator);

template <typename ShuffleFunc, typename ShuffleCopyFunc, typename Vector>
void test_shuffle_copy_simple_base()
{
  Vector data{0, 1, 2, 3, 4};
  Vector shuffled(5);
  thrust::default_random_engine g(2);
  ShuffleCopyFunc{}(data.begin(), data.end(), shuffled.begin(), g);
  g.seed(2);
  ShuffleFunc{}(data.begin(), data.end(), g);
  REQUIRE(shuffled == data);
}
template <typename Vector>
void test_shuffle_copy_simple()
{
  test_shuffle_copy_simple_base<thrust_shuffle, thrust_shuffle_copy, Vector>();
}
template <typename Vector>
void test_shuffle_copy_simple_iterator()
{
  test_shuffle_copy_simple_base<iterator_shuffle, iterator_shuffle_copy, Vector>();
}
DECLARE_VECTOR_UNITTEST(test_shuffle_copy_simple);
DECLARE_VECTOR_UNITTEST(test_shuffle_copy_simple_iterator);

template <typename Vector>
void test_shuffle_cuda_std_philox()
{
  Vector data{0, 1, 2, 3, 4};
  Vector shuffled(data.begin(), data.end());
  cuda::std::philox4x32 g(2);
  thrust::shuffle(shuffled.begin(), shuffled.end(), g);
  thrust::sort(shuffled.begin(), shuffled.end());

  REQUIRE(shuffled == data);
}
DECLARE_VECTOR_UNITTEST(test_shuffle_cuda_std_philox);

template <typename Vector>
void test_shuffle_copy_cuda_std_philox()
{
  Vector data{0, 1, 2, 3, 4};
  Vector shuffled(5);
  Vector in_place(data.begin(), data.end());
  cuda::std::philox4x32 g(2);

  thrust::shuffle_copy(data.begin(), data.end(), shuffled.begin(), g);
  g.seed(2);
  thrust::shuffle(in_place.begin(), in_place.end(), g);

  REQUIRE(shuffled == in_place);
}
DECLARE_VECTOR_UNITTEST(test_shuffle_copy_cuda_std_philox);

template <typename ShuffleFunc, typename T>
void test_host_device_identical_base(size_t m)
{
  thrust::host_vector<T> host_result(m);
  thrust::device_vector<T> device_result(m);
  thrust::sequence(host_result.begin(), host_result.end(), T{});
  thrust::sequence(device_result.begin(), device_result.end(), T{});

  thrust::default_random_engine host_g(183);
  thrust::default_random_engine device_g(183);

  ShuffleFunc{}(host_result.begin(), host_result.end(), host_g);
  ShuffleFunc{}(device_result.begin(), device_result.end(), device_g);

  REQUIRE(device_result == host_result);
}
template <typename T>
void test_host_device_identical(size_t m)
{
  test_host_device_identical_base<thrust_shuffle, T>(m);
}
template <typename T>
void test_host_device_identical_iterator(size_t m)
{
  test_host_device_identical_base<iterator_shuffle, T>(m);
}
DECLARE_VARIABLE_UNITTEST(test_host_device_identical);
DECLARE_VARIABLE_UNITTEST(test_host_device_identical_iterator);

template <typename BijectionFunc, typename T>
void test_function_is_bijection_base(size_t m)
{
  thrust::default_random_engine device_g(0xD5);
  BijectionFunc device_f(m, device_g);

  const size_t total_length = device_f.size();
  if (static_cast<double>(total_length) >= static_cast<double>(std::numeric_limits<T>::max()) || m == 0)
  {
    return;
  }
  REQUIRE(total_length <= (std::max) (m * 2, size_t(256))); // Check the rounded up size is at most double the input

  auto device_result_it = thrust::make_transform_iterator(thrust::make_counting_iterator(T(0)), device_f);

  thrust::device_vector<T> unpermuted(total_length, T(0));

  // Run a scatter, this should copy each value to the index matching is value, the result should be in ascending order
  thrust::scatter(device_result_it,
                  device_result_it + static_cast<T>(total_length), // total_length is guaranteed to fit T
                  device_result_it,
                  unpermuted.begin());

  // Check every index is in the result, if any are missing then the function was not a bijection over [0,m)
  REQUIRE(thrust::equal(unpermuted.begin(), unpermuted.end(), thrust::make_counting_iterator(T(0))));
}
template <typename T>
void test_function_is_bijection(size_t m)
{
  test_function_is_bijection_base<thrust::detail::feistel_bijection, T>(m);
}
template <typename T>
void test_function_is_bijection_quadratic(size_t m)
{
  test_function_is_bijection_base<thrust::detail::quadratic_bijection, T>(m);
  test_function_is_bijection_base<thrust::detail::quadratic_bijection_small, T>(m);
  test_function_is_bijection_base<thrust::detail::random_bijection<uint64_t, thrust::detail::quadratic_bijection>, T>(
    m);
  test_function_is_bijection_base<thrust::detail::random_bijection<uint64_t, thrust::detail::quadratic_bijection_small>,
                                  T>(m);
}
template <typename T>
void test_function_is_bijection_iterator(size_t m)
{
  test_function_is_bijection_base<thrust::detail::random_bijection<uint64_t>, T>(m);
}
DECLARE_INTEGRAL_VARIABLE_UNITTEST(test_function_is_bijection);
DECLARE_INTEGRAL_VARIABLE_UNITTEST(test_function_is_bijection_quadratic);
DECLARE_INTEGRAL_VARIABLE_UNITTEST(test_function_is_bijection_iterator);

TEST_CASE("TestFeistelBijectionLength", "[shuffle]")
{
  thrust::default_random_engine g(0xD5);

  uint64_t m = 345;
  thrust::detail::feistel_bijection f(m, g);
  REQUIRE(f.size() == uint64_t(512));

  m = 256;
  f = thrust::detail::feistel_bijection(m, g);
  REQUIRE(f.size() == uint64_t(256));

  m = 1;
  f = thrust::detail::feistel_bijection(m, g);
  REQUIRE(f.size() == uint64_t(256));
}

// The bijection should produce odd and even permutations with equal probability
template <class BijectionFunc, typename T>
void test_bijection_has_uniform_parity_base(size_t m)
{
  const size_t num_samples = 200;
  thrust::default_random_engine g(0xD5);

  const size_t total_length = BijectionFunc(m, g).size();
  if (static_cast<double>(total_length) >= static_cast<double>(std::numeric_limits<T>::max()) || total_length < 2)
  {
    return;
  }

  thrust::device_vector<T> device_perm(total_length);
  thrust::host_vector<T> perm(total_length);
  thrust::host_vector<bool> visited(total_length);
  size_t num_odd = 0;
  for (size_t sample = 0; sample < num_samples; ++sample)
  {
    const BijectionFunc f(m, g);
    thrust::transform(thrust::make_counting_iterator(T(0)),
                      thrust::make_counting_iterator(static_cast<T>(total_length)),
                      device_perm.begin(),
                      f);
    perm = device_perm;

    // A permutation of n elements with c cycles has parity (n - c) mod 2
    thrust::fill(visited.begin(), visited.end(), false);
    size_t num_cycles = 0;
    for (size_t i = 0; i < total_length; ++i)
    {
      if (visited[i])
      {
        continue;
      }
      ++num_cycles;
      for (size_t j = i; !visited[j]; j = static_cast<size_t>(perm[j]))
      {
        visited[j] = true;
      }
    }
    num_odd += (total_length - num_cycles) % 2;
  }

  // Two-sided binomial z-test against p = 0.5, conservative to account for the many sizes tested
  const double mu    = num_samples / 2.0;
  const double sigma = cuda::std::sqrt(num_samples / 4.0);
  const double z     = cuda::std::abs(static_cast<double>(num_odd) - mu) / sigma;
  REQUIRE(z < 4.0);
}

template <typename T>
void test_bijection_has_uniform_parity(size_t m)
{
  test_bijection_has_uniform_parity_base<thrust::detail::feistel_bijection, T>(m);
  test_bijection_has_uniform_parity_base<thrust::detail::quadratic_bijection, T>(m);
  test_bijection_has_uniform_parity_base<thrust::detail::quadratic_bijection_small, T>(m);
}
template <typename T>
void test_bijection_has_uniform_parity_walked(size_t m)
{
  test_bijection_has_uniform_parity_base<thrust::detail::random_bijection<uint64_t>, T>(m);
  test_bijection_has_uniform_parity_base<thrust::detail::random_bijection<uint64_t, thrust::detail::quadratic_bijection>,
                                         T>(m);
  test_bijection_has_uniform_parity_base<
    thrust::detail::random_bijection<uint64_t, thrust::detail::quadratic_bijection_small>,
    T>(m);
}
DECLARE_INTEGRAL_VARIABLE_UNITTEST(test_bijection_has_uniform_parity);
DECLARE_INTEGRAL_VARIABLE_UNITTEST(test_bijection_has_uniform_parity_walked);

struct zero_shuffle_rng
{
  using result_type = std::uint32_t;
  _CCCL_HOST_DEVICE_API result_type operator()()
  {
    return 0;
  }
  _CCCL_HOST_DEVICE_API static constexpr result_type min()
  {
    return 0;
  }
  _CCCL_HOST_DEVICE_API static constexpr result_type max()
  {
    return 0xffffffffu;
  }
};

TEST_CASE("TestFeistelBijectionFullWidth", "[shuffle]")
{
  zero_shuffle_rng g;
  constexpr std::uint64_t half_domain = std::uint64_t{1} << 63;
  REQUIRE(thrust::detail::feistel_bijection(half_domain, g).size() == half_domain);
  const thrust::detail::feistel_bijection f(half_domain + 1, g);
  // Zero denotes the cardinality 2^64, which does not fit in uint64_t.
  REQUIRE(f.size() == 0);
  REQUIRE(thrust::detail::feistel_bijection((std::numeric_limits<std::uint64_t>::max)(), g).size() == 0);
  std::uint64_t inputs[] = {0, 1, 0xffffffff, 0x100000000, 0x8000000000000000, 0xffffffffffffffff};
  // Independent reference values for 24 balanced 32+32-bit Feistel rounds with zero keys.
  std::uint64_t expected_values[] = {
    0, 0x6f3cec1d76d7bbfb, 0xfb3c73cb4cd83b86, 0x6f8840e619c60aa7, 0x9a79f72b15b2e0b0, 0xfc2abe4796e72f97};
  for (int i = 0; i < 6; ++i)
  {
    REQUIRE(f(inputs[i]) == expected_values[i]);
  }
  thrust::device_vector<std::uint64_t> input(inputs, inputs + 6);
  thrust::device_vector<std::uint64_t> actual(6);
  thrust::host_vector<std::uint64_t> expected(expected_values, expected_values + 6);
  thrust::transform(input.begin(), input.end(), actual.begin(), f);
  REQUIRE(actual == expected);
}

template <class Bijection>
void test_quadratic_bijection_length()
{
  thrust::default_random_engine g(0xD5);

  Bijection f(345, g);
  REQUIRE(f.size() == uint64_t(512));
  f = Bijection(256, g);
  REQUIRE(f.size() == uint64_t(256));
  f = Bijection(1, g);
  REQUIRE(f.size() == uint64_t(256));
  f = Bijection((uint64_t{1} << 32) + 1, g);
  REQUIRE(f.size() == uint64_t{1} << 33);
}

TEST_CASE("TestQuadraticBijectionLength", "[shuffle]")
{
  test_quadratic_bijection_length<thrust::detail::quadratic_bijection>();
  test_quadratic_bijection_length<thrust::detail::quadratic_bijection_small>();
}

TEST_CASE("TestQuadraticBijectionSmallSeed", "[shuffle]")
{
  const thrust::detail::quadratic_bijection_small a(1000, uint64_t{42});
  const thrust::detail::quadratic_bijection_small b(1000, uint64_t{42});
  const thrust::detail::quadratic_bijection_small c(1000, uint64_t{43});
  bool differs = false;
  for (uint64_t i = 0; i < a.size(); ++i)
  {
    REQUIRE(a(i) == b(i));
    differs |= a(i) != c(i);
  }
  REQUIRE(differs);

  const thrust::shuffle_iterator<uint64_t,
                                 thrust::detail::random_bijection<uint64_t, thrust::detail::quadratic_bijection_small>>
    it(1000, uint64_t{42});
  const thrust::shuffle_iterator<uint64_t,
                                 thrust::detail::random_bijection<uint64_t, thrust::detail::quadratic_bijection_small>>
    it2(1000, uint64_t{42});
  REQUIRE(thrust::equal(thrust::device, it, it + 1000, it2));
}

// The extremes of the range map to distinct in-range outputs
template <class IndexType, class Bijection>
void test_bijection_extremes(std::initializer_list<IndexType> sizes)
{
  thrust::default_random_engine g(0xD5);
  for (const IndexType n : sizes)
  {
    const thrust::detail::random_bijection<IndexType, Bijection> f(n, g);
    const uint64_t m = static_cast<uint64_t>(n);
    std::vector<IndexType> in;
    for (const uint64_t v : {uint64_t{0}, uint64_t{1}, uint64_t{2}, m / 2 - 1, m / 2, m - 3, m - 2, m - 1})
    {
      in.push_back(static_cast<IndexType>(v));
    }
    const thrust::device_vector<IndexType> d_in(in.begin(), in.end());
    thrust::device_vector<IndexType> d_out(in.size());
    thrust::transform(d_in.begin(), d_in.end(), d_out.begin(), f);
    const thrust::host_vector<IndexType> out = d_out;
    for (size_t i = 0; i < in.size(); ++i)
    {
      // Negative outputs fail as well, since they convert to large unsigned values.
      REQUIRE(static_cast<uint64_t>(out[i]) < m);
      REQUIRE(out[i] == f(in[i]));
      for (size_t j = 0; j < i; ++j)
      {
        REQUIRE(out[i] != out[j]);
      }
    }
  }
}

// The 64 bit paths, up to the largest size
template <class Bijection>
void test_bijection_wide()
{
  test_bijection_extremes<uint64_t, Bijection>({(uint64_t{1} << 32) + 1, (uint64_t{1} << 63) + 1, ~uint64_t{0}});
}

TEST_CASE("TestBijectionWide", "[shuffle]")
{
  test_bijection_wide<thrust::detail::feistel_bijection>();
  test_bijection_wide<thrust::detail::quadratic_bijection>();
  test_bijection_wide<thrust::detail::quadratic_bijection_small>();
}

// Signed index types, including int8_t whose range is smaller than the minimum bijection domain of 2^8
template <class Bijection>
void test_bijection_signed()
{
  test_bijection_extremes<int8_t, Bijection>({100, std::numeric_limits<int8_t>::max()});
  test_bijection_extremes<int32_t, Bijection>({1000, std::numeric_limits<int32_t>::max()});
  test_bijection_extremes<int64_t, Bijection>({(int64_t{1} << 32) + 1, std::numeric_limits<int64_t>::max()});
}

TEST_CASE("TestBijectionSigned", "[shuffle]")
{
  test_bijection_signed<thrust::detail::feistel_bijection>();
  test_bijection_signed<thrust::detail::quadratic_bijection>();
  test_bijection_signed<thrust::detail::quadratic_bijection_small>();
}

TEST_CASE("TestShuffleIteratorSignedByte", "[shuffle]")
{
  thrust::default_random_engine g;
  const thrust::shuffle_iterator<signed char> it(10, g);
  bool seen[10] = {};
  for (int i = 0; i < 10; ++i)
  {
    const int value = it[i];
    REQUIRE(value >= 0);
    REQUIRE(value < 10);
    REQUIRE(!seen[value]);
    seen[value] = true;
  }
  thrust::device_vector<signed char> actual(10);
  thrust::copy(it, it + 10, actual.begin());
  thrust::host_vector<signed char> expected(it, it + 10);
  REQUIRE(actual == expected);
}

TEST_CASE("TestShuffleIteratorConstructibleFromBijection", "[shuffle]")
{
  thrust::default_random_engine g(0xD5);

  const thrust::detail::feistel_bijection f(32, g);
  const thrust::shuffle_iterator<uint64_t, thrust::detail::feistel_bijection> it(f);

  g.seed(0xD5);
  const thrust::detail::random_bijection<uint64_t> f2(f.size(), g);
  const thrust::shuffle_iterator<uint64_t, thrust::detail::random_bijection<uint64_t>> it2(f2);

  g.seed(0xD5);
  const thrust::shuffle_iterator<uint64_t> it3(f.size(), g);

  REQUIRE(thrust::equal(thrust::device, it, it + f.size(), it2));
  REQUIRE(thrust::equal(thrust::device, it, it + f.size(), it3));
}

TEST_CASE("TestShuffleAndPermutationIterator", "[shuffle]")
{
  thrust::default_random_engine g(0xD5);

  auto it = thrust::make_shuffle_iterator(32, g);

  thrust::device_vector<uint64_t> data(32);
  thrust::sequence(data.begin(), data.end(), 0);

  auto permute_it = thrust::make_permutation_iterator(data.begin(), it);

  thrust::device_vector<uint64_t> premute_vec(32);
  thrust::gather(it, it + 32, data.begin(), premute_vec.begin());

  REQUIRE(thrust::equal(permute_it, permute_it + 32, premute_vec.begin()));
}

TEST_CASE("TestShuffleIteratorStateless", "[shuffle]")
{
  thrust::default_random_engine g(0xD5);

  auto it = thrust::make_shuffle_iterator(32, g);

  REQUIRE(*it == *it);
  REQUIRE(*(it + 1) == *(it + 1));
  ++it;
  REQUIRE(*(it - 1) == *(it - 1));
}

double inverse_erf(double x)
{
  double tt1;
  double tt2;
  double lnx;
  double sgn;
  sgn = (x < 0) ? -1.0 : 1.0;

  x   = (1 - x) * (1 + x);
  lnx = cuda::std::log(x);

  tt1 = (2 / (cuda::std::__numbers<double>::__pi() * 0.147)) + (0.5 * lnx);
  tt2 = 1 / 0.147 * lnx;

  return (sgn * cuda::std::sqrt(-tt1 + cuda::std::sqrt((tt1 * tt1) - tt2)));
}

// Individual input keys should be permuted to output locations with uniform
// probability. Perform chi-squared test with confidence 95%.
template <typename ShuffleFunc, typename Vector>
void test_shuffle_key_position_base()
{
  using T               = typename Vector::value_type;
  const int num_samples = 1000;
  const int n           = 20;
  thrust::default_random_engine g(0xD5);
  thrust::host_vector<double> expected_value(n);
  thrust::host_vector<T> sequence(n);
  thrust::sequence(sequence.begin(), sequence.end(), T(0));
  for (size_t i = 0; i < num_samples; ++i)
  {
    Vector shuffled(sequence.begin(), sequence.end());
    ShuffleFunc{}(shuffled.begin(), shuffled.end(), g);
    thrust::host_vector<T> tmp(shuffled.begin(), shuffled.end());
    for (size_t j = 0; j < n; ++j)
    {
      expected_value[j] += static_cast<double>(tmp[j]);
    }
  }

  const double mu    = (n - 1) / 2.0;
  const double sigma = cuda::std::sqrt(((n * n) - 1) / 12.0);
  double zmax        = 0.0;
  for (size_t i = 0; i < n; ++i)
  {
    const double mean = expected_value[i] / double(num_samples);
    const double z    = cuda::std::abs(mean - mu) / (sigma / cuda::std::sqrt(double(num_samples)));
    zmax              = cuda::std::max(zmax, cuda::std::abs(z));
  }

  const double alpha = 0.05;
  const double zcrit = inverse_erf(1.0 - (alpha / (2.0 * n))) * cuda::std::sqrt(2.0);
  REQUIRE(zmax < zcrit);
}
template <typename Vector>
void test_shuffle_key_position()
{
  test_shuffle_key_position_base<thrust_shuffle, Vector>();
}
template <typename Vector>
void test_shuffle_key_position_iterator()
{
  test_shuffle_key_position_base<iterator_shuffle, Vector>();
}
DECLARE_INTEGRAL_VECTOR_UNITTEST(test_shuffle_key_position);
DECLARE_INTEGRAL_VECTOR_UNITTEST(test_shuffle_key_position_iterator);

struct vector_compare
{
  template <typename VectorT>
  bool operator()(const VectorT& a, const VectorT& b) const
  {
    for (auto i = 0ull; i < a.size(); i++)
    {
      if (a[i] < b[i])
      {
        return true;
      }
      if (a[i] > b[i])
      {
        return false;
      }
    }
    return false;
  }
};

// Brute force check permutations are uniformly distributed on small input
// Uses a chi-squared test indicating 99% confidence the output is uniformly
// random
template <typename ShuffleFunc, typename Vector>
void test_shuffle_uniform_permutation_base()
{
  using T = typename Vector::value_type;

  const size_t m                  = 5;
  const size_t num_samples        = 2000;
  const size_t total_permutations = 1 * 2 * 3 * 4 * 5;
  std::map<thrust::host_vector<T>, size_t, vector_compare> permutation_counts;
  Vector sequence(m);
  thrust::sequence(sequence.begin(), sequence.end(), T(0));
  thrust::default_random_engine g(0xD5);
  for (auto i = 0ull; i < num_samples; i++)
  {
    ShuffleFunc{}(sequence.begin(), sequence.end(), g);
    const thrust::host_vector<T> tmp(sequence.begin(), sequence.end());
    permutation_counts[tmp]++;
  }

  REQUIRE(permutation_counts.size() == total_permutations);

  double chi_squared          = 0.0;
  const double expected_count = static_cast<double>(num_samples) / static_cast<double>(total_permutations);
  for (const auto& kv : permutation_counts)
  {
    chi_squared += std::pow(expected_count - kv.second, 2) / expected_count;
  }
  // 119 degrees of freedom, 95% confidence
  const double critical_value = 145.461;
  REQUIRE(chi_squared < critical_value);
}
template <typename Vector>
void test_shuffle_uniform_permutation()
{
  test_shuffle_uniform_permutation_base<thrust_shuffle, Vector>();
}
template <typename Vector>
void test_shuffle_uniform_permutation_iterator()
{
  test_shuffle_uniform_permutation_base<iterator_shuffle, Vector>();
}
DECLARE_VECTOR_UNITTEST(test_shuffle_uniform_permutation);
DECLARE_VECTOR_UNITTEST(test_shuffle_uniform_permutation_iterator);
