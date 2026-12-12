#include <thrust/device_vector.h>
#include <thrust/generate.h>
#include <thrust/host_vector.h>
#include <thrust/random.h>
#include <thrust/random/detail/urng_traits.h>

#include <cuda/std/random>

#include <cstdint>
#include <sstream>

#include <unittest/unittest.h>

template <typename Engine>
struct ValidateEngine
{
  _CCCL_HOST_DEVICE ValidateEngine(const typename Engine::result_type value_10000)
      : m_value_10000(value_10000)
  {}

  _CCCL_HOST_DEVICE bool operator()() const
  {
    Engine e;
    e.discard(9999);

    // get the 10Kth result
    return e() == m_value_10000;
  }

  const typename Engine::result_type m_value_10000;
}; // end ValidateEngine

template <typename Engine, bool TrivialMin = (Engine::min == 0)>
struct ValidateEngineMin
{
  _CCCL_HOST_DEVICE bool operator()() const
  {
    Engine e;

    bool result = true;

    for (int i = 0; i < 10000; ++i)
    {
      result &= (e() >= Engine::min);
    }

    return result;
  }
}; // end ValidateEngineMin

template <typename Engine>
struct ValidateEngineMin<Engine, true>
{
  _CCCL_HOST_DEVICE bool operator()() const
  {
    return true;
  }
};

template <typename Engine>
struct ValidateEngineMax
{
  _CCCL_HOST_DEVICE bool operator()() const
  {
    Engine e;

    bool result = true;

    for (int i = 0; i < 10000; ++i)
    {
      result &= (e() <= Engine::max);
    }

    return result;
  }
}; // end ValidateEngineMax

template <typename Engine>
struct ValidateEngineEqual
{
  _CCCL_HOST_DEVICE bool operator()() const
  {
    bool result = true;

    // test from default constructor
    Engine e0;
    Engine e1;
    result &= (e0 == e1);

    // advance engines
    e0.discard(10000);
    e1.discard(10000);
    result &= (e0 == e1);

    // test from identical seeds
    Engine e2(13);
    Engine e3(13);
    result &= (e2 == e3);

    // test different seeds aren't equal
    Engine e4(7);
    Engine e5(13);
    result &= !(e4 == e5);

    // test reseeding engine to the same seed causes equality
    e4.seed(13);
    result &= (e4 == e5);

    return result;
  }
};

template <typename Engine>
struct ValidateEngineUnequal
{
  _CCCL_HOST_DEVICE bool operator()() const
  {
    bool result = true;

    // test from default constructor
    Engine e0;
    Engine e1;
    result &= !(e0 != e1);

    // advance engines
    e0.discard(1000);
    e1.discard(1000);
    result &= !(e0 != e1);

    // test from identical seeds
    Engine e2(13);
    Engine e3(13);
    result &= !(e2 != e3);

    // test different seeds aren't equal
    Engine e4(7);
    Engine e5(13);
    result &= (e4 != e5);

    // test reseeding engine to the same seed causes equality
    e4.seed(13);
    result &= !(e4 != e5);

    // test different discards causes inequality
    Engine e6(13);
    Engine e7(13);
    e6.discard(500);
    e7.discard(1000);
    result &= (e6 != e7);

    return result;
  }
};

template <typename Distribution, typename Engine>
struct ValidateDistributionMin
{
  using random_engine = Engine;

  _CCCL_HOST_DEVICE ValidateDistributionMin(const Distribution& dd)
      : d(dd)
  {}

  _CCCL_HOST_DEVICE bool operator()()
  {
    Engine e;

    bool result = true;

    for (int i = 0; i < 10000; ++i)
    {
      result &= (d(e) >= d.min());
    }

    return result;
  }

  Distribution d;
};

template <typename Distribution, typename Engine>
struct ValidateDistributionMax
{
  using random_engine = Engine;

  _CCCL_HOST_DEVICE ValidateDistributionMax(const Distribution& dd)
      : d(dd)
  {}

  _CCCL_HOST_DEVICE bool operator()()
  {
    Engine e;

    bool result = true;

    for (int i = 0; i < 10000; ++i)
    {
      result &= (d(e) <= d.max());
    }

    return result;
  }

  Distribution d;
};

template <typename Distribution>
struct ValidateDistributionEqual
{
  _CCCL_HOST_DEVICE bool operator()() const
  {
    return d0 == d1;
  }

  Distribution d0, d1;
};

template <typename Distribution>
struct ValidateDistributionUnqual
{
  _CCCL_HOST_DEVICE bool operator()() const
  {
    return d0 != d1;
  }

  Distribution d0, d1;
};

template <typename Engine, std::uint64_t Value10000>
void test_engine_validation()
{
  // test host
  thrust::host_vector<bool> h(1);
  thrust::generate(h.begin(), h.end(), ValidateEngine<Engine>(Value10000));

  REQUIRE(h[0]);

  // test device
  thrust::device_vector<bool> d(1);
  thrust::generate(d.begin(), d.end(), ValidateEngine<Engine>(Value10000));

  REQUIRE(d[0]);
}

template <typename Engine>
void test_engine_max()
{
  // test host
  thrust::host_vector<bool> h(1);
  thrust::generate(h.begin(), h.end(), ValidateEngineMax<Engine>());

  REQUIRE(h[0]);

  // test device
  thrust::device_vector<bool> d(1);
  thrust::generate(d.begin(), d.end(), ValidateEngineMax<Engine>());

  REQUIRE(d[0]);
}

template <typename Engine>
void test_engine_min()
{
  // test host
  thrust::host_vector<bool> h(1);
  thrust::generate(h.begin(), h.end(), ValidateEngineMin<Engine>());

  REQUIRE(h[0]);

  // test device
  thrust::device_vector<bool> d(1);
  thrust::generate(d.begin(), d.end(), ValidateEngineMin<Engine>());

  REQUIRE(d[0]);
}

template <typename Engine>
void test_engine_save_restore()
{
  // create a default engine
  Engine e0;

  // run it for a while
  e0.discard(10000);

  // save it
  std::stringstream ss;
  ss << e0;

  // run it a while longer
  e0.discard(10000);

  // restore old state
  Engine e1;
  ss >> e1;

  // run e1 a while longer
  e1.discard(10000);

  // both should return the same result

  REQUIRE(e0() == e1());
}

template <typename Engine>
void test_engine_equal()
{
  const ValidateEngineEqual<Engine> f;

  // test host
  thrust::host_vector<bool> h(1);
  thrust::generate(h.begin(), h.end(), f);

  REQUIRE(h[0]);

  // test device
  thrust::device_vector<bool> d(1);
  thrust::generate(d.begin(), d.end(), f);

  REQUIRE(d[0]);
}

template <typename Engine>
void test_engine_unequal()
{
  const ValidateEngineUnequal<Engine> f;

  // test host
  thrust::host_vector<bool> h(1);
  thrust::generate(h.begin(), h.end(), f);

  REQUIRE(h[0]);

  // test device
  thrust::device_vector<bool> d(1);
  thrust::generate(d.begin(), d.end(), f);

  REQUIRE(d[0]);
}

TEST_CASE("TestRanlux24BaseValidation", "[random]")
{
  using Engine = thrust::random::ranlux24_base;

  test_engine_validation<Engine, 7937952u>();
}

TEST_CASE("TestRanlux24BaseMin", "[random]")
{
  using Engine = thrust::random::ranlux24_base;

  test_engine_min<Engine>();
}

TEST_CASE("TestRanlux24BaseMax", "[random]")
{
  using Engine = thrust::random::ranlux24_base;

  test_engine_max<Engine>();
}

TEST_CASE("TestRanlux24BaseSaveRestore", "[random]")
{
  using Engine = thrust::random::ranlux24_base;

  test_engine_save_restore<Engine>();
}

TEST_CASE("TestRanlux24BaseEqual", "[random]")
{
  using Engine = thrust::random::ranlux24_base;

  test_engine_equal<Engine>();
}

TEST_CASE("TestRanlux24BaseUnequal", "[random]")
{
  using Engine = thrust::random::ranlux24_base;

  test_engine_unequal<Engine>();
}

TEST_CASE("TestRanlux48BaseValidation", "[random]")
{
  using Engine = thrust::random::ranlux48_base;

  test_engine_validation<Engine, 192113843633948ull>();
}

TEST_CASE("TestRanlux48BaseMin", "[random]")
{
  using Engine = thrust::random::ranlux48_base;

  test_engine_min<Engine>();
}

TEST_CASE("TestRanlux48BaseMax", "[random]")
{
  using Engine = thrust::random::ranlux48_base;

  test_engine_max<Engine>();
}

TEST_CASE("TestRanlux48BaseSaveRestore", "[random]")
{
  using Engine = thrust::random::ranlux48_base;

  test_engine_save_restore<Engine>();
}

TEST_CASE("TestRanlux48BaseEqual", "[random]")
{
  using Engine = thrust::random::ranlux48_base;

  test_engine_equal<Engine>();
}

TEST_CASE("TestRanlux48BaseUnequal", "[random]")
{
  using Engine = thrust::random::ranlux48_base;

  test_engine_unequal<Engine>();
}

TEST_CASE("TestMinstdRandValidation", "[random]")
{
  using Engine = thrust::random::minstd_rand;

  test_engine_validation<Engine, 399268537u>();
}

TEST_CASE("TestMinstdRandMin", "[random]")
{
  using Engine = thrust::random::minstd_rand;

  test_engine_min<Engine>();
}

TEST_CASE("TestMinstdRandMax", "[random]")
{
  using Engine = thrust::random::minstd_rand;

  test_engine_max<Engine>();
}

TEST_CASE("TestMinstdRandSaveRestore", "[random]")
{
  using Engine = thrust::random::minstd_rand;

  test_engine_save_restore<Engine>();
}

TEST_CASE("TestMinstdRandEqual", "[random]")
{
  using Engine = thrust::random::minstd_rand;

  test_engine_equal<Engine>();
}

TEST_CASE("TestMinstdRandUnequal", "[random]")
{
  using Engine = thrust::random::minstd_rand;

  test_engine_unequal<Engine>();
}

TEST_CASE("TestMinstdRand0Validation", "[random]")
{
  using Engine = thrust::random::minstd_rand0;

  test_engine_validation<Engine, 1043618065u>();
}

TEST_CASE("TestMinstdRand0Min", "[random]")
{
  using Engine = thrust::random::minstd_rand0;

  test_engine_min<Engine>();
}

TEST_CASE("TestMinstdRand0Max", "[random]")
{
  using Engine = thrust::random::minstd_rand0;

  test_engine_max<Engine>();
}

TEST_CASE("TestMinstdRand0SaveRestore", "[random]")
{
  using Engine = thrust::random::minstd_rand0;

  test_engine_save_restore<Engine>();
}

TEST_CASE("TestMinstdRand0Equal", "[random]")
{
  using Engine = thrust::random::minstd_rand0;

  test_engine_equal<Engine>();
}

TEST_CASE("TestMinstdRand0Unequal", "[random]")
{
  using Engine = thrust::random::minstd_rand0;

  test_engine_unequal<Engine>();
}

TEST_CASE("TestTaus88Validation", "[random]")
{
  using Engine = thrust::random::taus88;

  test_engine_validation<Engine, 3535848941ull>();
}

TEST_CASE("TestTaus88Min", "[random]")
{
  using Engine = thrust::random::taus88;

  test_engine_min<Engine>();
}

TEST_CASE("TestTaus88Max", "[random]")
{
  using Engine = thrust::random::taus88;

  test_engine_max<Engine>();
}

TEST_CASE("TestTaus88SaveRestore", "[random]")
{
  using Engine = thrust::random::taus88;

  test_engine_save_restore<Engine>();
}

TEST_CASE("TestTaus88Equal", "[random]")
{
  using Engine = thrust::random::taus88;

  test_engine_equal<Engine>();
}

TEST_CASE("TestTaus88Unequal", "[random]")
{
  using Engine = thrust::random::taus88;

  test_engine_unequal<Engine>();
}

TEST_CASE("TestRanlux24Validation", "[random]")
{
  using Engine = thrust::random::ranlux24;

  test_engine_validation<Engine, 9901578>();
}

TEST_CASE("TestRanlux24Min", "[random]")
{
  using Engine = thrust::random::ranlux24;

  test_engine_min<Engine>();
}

TEST_CASE("TestRanlux24Max", "[random]")
{
  using Engine = thrust::random::ranlux24;

  test_engine_max<Engine>();
}

TEST_CASE("TestRanlux24SaveRestore", "[random]")
{
  using Engine = thrust::random::ranlux24;

  test_engine_save_restore<Engine>();
}

TEST_CASE("TestRanlux24Equal", "[random]")
{
  using Engine = thrust::random::ranlux24;

  test_engine_equal<Engine>();
}

TEST_CASE("TestRanlux24Unequal", "[random]")
{
  using Engine = thrust::random::ranlux24;

  test_engine_unequal<Engine>();
}

TEST_CASE("TestRanlux48Validation", "[random]")
{
  using Engine = thrust::random::ranlux48;

  test_engine_validation<Engine, 88229545517833ull>();
}

TEST_CASE("TestRanlux48Min", "[random]")
{
  using Engine = thrust::random::ranlux48;

  test_engine_min<Engine>();
}

TEST_CASE("TestRanlux48Max", "[random]")
{
  using Engine = thrust::random::ranlux48;

  test_engine_max<Engine>();
}

TEST_CASE("TestRanlux48SaveRestore", "[random]")
{
  using Engine = thrust::random::ranlux48;

  test_engine_save_restore<Engine>();
}

TEST_CASE("TestRanlux48Equal", "[random]")
{
  using Engine = thrust::random::ranlux48;

  test_engine_equal<Engine>();
}

TEST_CASE("TestRanlux48Unequal", "[random]")
{
  using Engine = thrust::random::ranlux48;

  test_engine_unequal<Engine>();
}

_CCCL_DIAG_PUSH
_CCCL_DIAG_SUPPRESS_MSVC(4305) // truncation warning
template <typename Distribution, typename Validator>
void validate_distribution_characteristic()
{
  using Engine = typename Validator::random_engine;

  // test default-constructed Distribution

  // test host
  thrust::host_vector<bool> h(1);
  thrust::generate(h.begin(), h.end(), Validator(Distribution()));

  REQUIRE(h[0]);

  // test device
  thrust::device_vector<bool> d(1);
  thrust::generate(d.begin(), d.end(), Validator(Distribution()));

  REQUIRE(d[0]);

  // test distribution & engine with comparable ranges
  // only do this if they have the same result_type
  if constexpr (::cuda::std::is_same_v<typename Distribution::result_type, typename Engine::result_type>)
  {
    using engine_traits = thrust::random::detail::urng_traits<Engine>;

    // test Distribution with same range as engine

    // test host
    thrust::generate(h.begin(), h.end(), Validator(Distribution((engine_traits::min) (), (engine_traits::max) ())));

    REQUIRE(h[0]);

    // test device
    thrust::generate(d.begin(), d.end(), Validator(Distribution((engine_traits::min) (), (engine_traits::max) ())));

    REQUIRE(d[0]);

    // test Distribution with smaller range than engine

    // test host
    const typename Distribution::result_type engine_range = (engine_traits::max) () - (engine_traits::min) ();
    const typename Distribution::result_type smaller_min  = engine_range / 3;
    const typename Distribution::result_type smaller_max  = engine_range - smaller_min;

    thrust::generate(h.begin(), h.end(), Validator(Distribution(smaller_min, smaller_max)));

    REQUIRE(h[0]);

    // test device
    thrust::generate(d.begin(), d.end(), Validator(Distribution(smaller_min, smaller_max)));

    REQUIRE(d[0]);
  }

  // test Distribution with a very small range

  // test host
  thrust::generate(h.begin(), h.end(), Validator(Distribution(1, 6)));

  REQUIRE(h[0]);

  // test device
  thrust::generate(d.begin(), d.end(), Validator(Distribution(1, 6)));

  REQUIRE(d[0]);
}
_CCCL_DIAG_POP

template <typename Distribution>
void test_distribution_save_restore()
{
  // create a default distribution
  Distribution d0(7, 13);

  // save it
  std::stringstream ss;
  ss << d0;

  // restore old state
  Distribution d1;
  ss >> d1;

  REQUIRE(d0 == d1);
}

TEST_CASE("TestUniformIntDistributionMin", "[random]")
{
  using int_dist  = thrust::random::uniform_int_distribution<int>;
  using uint_dist = thrust::random::uniform_int_distribution<unsigned int>;

  validate_distribution_characteristic<int_dist, ValidateDistributionMin<int_dist, thrust::minstd_rand>>();
  validate_distribution_characteristic<uint_dist, ValidateDistributionMin<uint_dist, thrust::minstd_rand>>();
}

TEST_CASE("TestUniformIntDistributionMax", "[random]")
{
  using int_dist  = thrust::random::uniform_int_distribution<int>;
  using uint_dist = thrust::random::uniform_int_distribution<unsigned int>;

  validate_distribution_characteristic<int_dist, ValidateDistributionMax<int_dist, thrust::minstd_rand>>();
  validate_distribution_characteristic<uint_dist, ValidateDistributionMax<uint_dist, thrust::minstd_rand>>();
}

TEST_CASE("TestUniformIntDistributionSaveRestore", "[random]")
{
  using int_dist  = thrust::random::uniform_int_distribution<int>;
  using uint_dist = thrust::random::uniform_int_distribution<unsigned int>;

  test_distribution_save_restore<int_dist>();
  test_distribution_save_restore<uint_dist>();
}

// A generator that returns 0, 1, 2, ..., so that one sweep visits each of its outputs exactly once
struct counting_engine
{
  using result_type = std::uint32_t;

  _CCCL_HOST_DEVICE static constexpr result_type min()
  {
    return 0;
  }

  _CCCL_HOST_DEVICE static constexpr result_type max()
  {
    return 10006; // 10007 outputs
  }

  _CCCL_HOST_DEVICE result_type operator()()
  {
    return m_next++;
  }

  result_type m_next = 0;
};

template <typename IntType>
struct ValidateUniformIntDistributionSweep
{
  IntType m_a;
  IntType m_b;

  _CCCL_HOST_DEVICE bool operator()() const
  {
    constexpr int max_num_values = 16;
    const int num_values         = static_cast<int>(m_b - m_a) + 1;
    if (num_values > max_num_values)
    {
      return false;
    }

    int counts[max_num_values] = {};
    counting_engine e;
    thrust::random::uniform_int_distribution<IntType> dist(m_a, m_b);

    for (std::uint32_t i = 0; i <= (counting_engine::max) (); ++i)
    {
      const IntType x = dist(e);
      if (x < m_a || x > m_b)
      {
        return false;
      }
      ++counts[static_cast<int>(x - m_a)];
    }

    // a sweep over all outputs must return every value in [a, b] equally often, up to rounding at the bin edges
    int fewest = counts[0];
    int most   = counts[0];
    for (int i = 1; i < num_values; ++i)
    {
      fewest = counts[i] < fewest ? counts[i] : fewest;
      most   = counts[i] > most ? counts[i] : most;
    }
    return fewest > 0 && most - fewest <= 1;
  }
};

template <typename IntType>
void validate_uniform_int_distribution_sweep(IntType a, IntType b)
{
  // test host
  thrust::host_vector<bool> h(1);
  thrust::generate(h.begin(), h.end(), ValidateUniformIntDistributionSweep<IntType>{a, b});

  REQUIRE(h[0]);

  // test device
  thrust::device_vector<bool> d(1);
  thrust::generate(d.begin(), d.end(), ValidateUniformIntDistributionSweep<IntType>{a, b});

  REQUIRE(d[0]);
}

TEST_CASE("TestUniformIntDistributionNegativeRange", "[random]")
{
  validate_uniform_int_distribution_sweep<int>(-5, 5);
  validate_uniform_int_distribution_sweep<int>(-3, -1);
  validate_uniform_int_distribution_sweep<int>(-7, -7);
  validate_uniform_int_distribution_sweep<long long>(-2, 2);
  validate_uniform_int_distribution_sweep<int>(0, 4);
  validate_uniform_int_distribution_sweep<unsigned int>(3, 9);
}

TEST_CASE("TestUniformRealDistributionMin", "[random]")
{
  using float_dist  = thrust::random::uniform_real_distribution<float>;
  using double_dist = thrust::random::uniform_real_distribution<double>;

  validate_distribution_characteristic<float_dist, ValidateDistributionMin<float_dist, thrust::minstd_rand>>();
  validate_distribution_characteristic<double_dist, ValidateDistributionMin<double_dist, thrust::minstd_rand>>();
}

TEST_CASE("TestUniformRealDistributionMax", "[random]")
{
  using float_dist  = thrust::random::uniform_real_distribution<float>;
  using double_dist = thrust::random::uniform_real_distribution<double>;

  validate_distribution_characteristic<float_dist, ValidateDistributionMax<float_dist, thrust::minstd_rand>>();
  validate_distribution_characteristic<double_dist, ValidateDistributionMax<double_dist, thrust::minstd_rand>>();
}

TEST_CASE("TestUniformRealDistributionSaveRestore", "[random]")
{
  using float_dist  = thrust::random::uniform_real_distribution<float>;
  using double_dist = thrust::random::uniform_real_distribution<double>;

  test_distribution_save_restore<float_dist>();
  test_distribution_save_restore<double_dist>();
}

TEST_CASE("TestNormalDistributionMin", "[random]")
{
  using float_dist  = thrust::random::normal_distribution<float>;
  using double_dist = thrust::random::normal_distribution<double>;

  validate_distribution_characteristic<float_dist, ValidateDistributionMin<float_dist, thrust::minstd_rand>>();
  validate_distribution_characteristic<double_dist, ValidateDistributionMin<double_dist, thrust::minstd_rand>>();
}

TEST_CASE("TestNormalDistributionMax", "[random]")
{
  using float_dist  = thrust::random::normal_distribution<float>;
  using double_dist = thrust::random::normal_distribution<double>;

  validate_distribution_characteristic<float_dist, ValidateDistributionMax<float_dist, thrust::minstd_rand>>();
  validate_distribution_characteristic<double_dist, ValidateDistributionMax<double_dist, thrust::minstd_rand>>();
}

TEST_CASE("TestNormalDistributionSaveRestore", "[random]")
{
  using float_dist  = thrust::random::normal_distribution<float>;
  using double_dist = thrust::random::normal_distribution<double>;

  test_distribution_save_restore<float_dist>();
  test_distribution_save_restore<double_dist>();
}

template <typename Distribution, typename Engine>
void validate_distribution_with_engine()
{
  validate_distribution_characteristic<Distribution, ValidateDistributionMin<Distribution, Engine>>();
  validate_distribution_characteristic<Distribution, ValidateDistributionMax<Distribution, Engine>>();
}

TEST_CASE("TestDistributionsWithCudaStdPhilox", "[random]")
{
  using engine      = cuda::std::philox4x32;
  using uint_dist   = thrust::random::uniform_int_distribution<engine::result_type>;
  using float_dist  = thrust::random::uniform_real_distribution<float>;
  using double_dist = thrust::random::normal_distribution<double>;

  validate_distribution_with_engine<uint_dist, engine>();
  validate_distribution_with_engine<float_dist, engine>();
  validate_distribution_with_engine<double_dist, engine>();
}
