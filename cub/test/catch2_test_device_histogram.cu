// SPDX-FileCopyrightText: Copyright (c) 2011, Duane Merrill. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2011-2022, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: BSD-3

// FIXME(bgruber): I found no way to suppress the deprecations for the _lid_1 build
#if TEST_LAUNCH == 1
#  define CCCL_IGNORE_DEPRECATED_API
#endif

#include <cub/detail/numeric_traits.cuh>
#include <cub/device/device_histogram.cuh>

#include <thrust/gather.h> // IWYU pragma: keep
#include <thrust/memory.h>

#include <cuda/iterator>
#include <cuda/std/algorithm>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/type_traits>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple> // IWYU pragma: keep

#include "catch2_test_launch_helper.h"
#include "cub_test_macros.h"
#include <c2h/catch2_allocation_failure.h> // IWYU pragma: keep
#include <c2h/catch2_test_helper.h>
#include <c2h/extended_types.h>
#include <c2h/vector.h>

// %PARAM% TEST_LAUNCH lid 0:1:2

DECLARE_LAUNCH_WRAPPER(cub::DeviceHistogram::HistogramEven, histogram_even);
DECLARE_LAUNCH_WRAPPER(cub::DeviceHistogram::HistogramRange, histogram_range);

_CCCL_SUPPRESS_DEPRECATED_PUSH
_CCCL_SUPPRESS_DEPRECATED_NVRTC_DIAG
DECLARE_TMPL_LAUNCH_WRAPPER(cub::DeviceHistogram::MultiHistogramEven,
                            multi_histogram_even,
                            ESCAPE_LIST(int Channels, int ActiveChannels),
                            ESCAPE_LIST(Channels, ActiveChannels));

DECLARE_TMPL_LAUNCH_WRAPPER(cub::DeviceHistogram::MultiHistogramRange,
                            multi_histogram_range,
                            ESCAPE_LIST(int Channels, int ActiveChannels),
                            ESCAPE_LIST(Channels, ActiveChannels));
_CCCL_SUPPRESS_DEPRECATED_POP

namespace cs = cuda::std;
using cs::array;
using cs::size_t;

template <typename T>
auto unwrap(T* p) -> T*
{
  return p;
}

#if TEST_HALF_T()
auto unwrap(half_t* p) -> __half*
{
  return reinterpret_cast<__half*>(p);
}

auto unwrap(const half_t* p) -> const __half*
{
  return reinterpret_cast<const __half*>(p);
}
#endif // TEST_HALF_T()

#if TEST_BF_T()
auto unwrap(bfloat16_t* p) -> __nv_bfloat16*
{
  return reinterpret_cast<__nv_bfloat16*>(p);
}

auto unwrap(const bfloat16_t* p) -> const __nv_bfloat16*
{
  return reinterpret_cast<const __nv_bfloat16*>(p);
}
#endif // TEST_BF_T()

template <typename T, size_t N>
auto unwrap(array<T, N> a)
{
  return a;
}

#if TEST_HALF_T()
template <size_t N>
#  if _CCCL_COMPILER(GCC)
__attribute__((optimize("no-tree-vectorize")))
#  endif
auto unwrap(array<half_t, N> a)
{
  const __half* const p = unwrap(a.data()); // cast to avoid ambiguous conversion from half_t -> __half
  array<__half, N> r{};
  for (size_t i = 0; i < N; i++)
  {
    r[i] = p[i];
  }
  return r;
}
#endif // TEST_HALF_T()

#if TEST_BF_T()
template <size_t N>
#  if _CCCL_COMPILER(GCC)
__attribute__((optimize("no-tree-vectorize")))
#  endif
auto unwrap(array<bfloat16_t, N> a)
{
  // cast to avoid ambiguous conversion from bfloat16_t -> __nv_bfloat16
  const __nv_bfloat16* const p = unwrap(a.data());
  array<__nv_bfloat16, N> r{};
  for (size_t i = 0; i < N; i++)
  {
    r[i] = p[i];
  }
  return r;
}
#endif // TEST_BF_T()

template <typename T>
using caller_vector = c2h::
#if TEST_LAUNCH == 1
  device_vector<T>;
#else
  host_vector<T>;
#endif

template <typename T, size_t N>
auto to_caller_vector_of_ptrs(array<c2h::device_vector<T>, N>& in) -> caller_vector<decltype(unwrap(cs::declval<T*>()))>
{
  c2h::host_vector<decltype(unwrap(cs::declval<T*>()))> r(N);
  for (size_t i = 0; i < N; i++)
  {
    r[i] = unwrap(thrust::raw_pointer_cast(in[i].data()));
  }
  return r;
}

template <typename T, size_t N>
auto to_array_of_ptrs(array<c2h::device_vector<T>, N>& in)
{
  array<decltype(unwrap(cs::declval<T*>())), N> r{};
  for (size_t i = 0; i < N; i++)
  {
    r[i] = unwrap(thrust::raw_pointer_cast(in[i].data()));
  }
  return r;
}

template <typename T, size_t N>
auto to_array_of_const_ptrs(array<c2h::device_vector<T>, N>& in)
{
  array<decltype(unwrap(cs::declval<const T*>())), N> r{};
  for (size_t i = 0; i < N; i++)
  {
    r[i] = unwrap(thrust::raw_pointer_cast(in[i].data()));
  }
  return r;
}

template <int Channels, typename CounterT, size_t ActiveChannels, typename SampleT, typename TransformOp, typename OffsetT>
auto compute_reference_result(
  const c2h::host_vector<SampleT>& h_samples,
  const TransformOp& sample_to_bin_index,
  const array<int, ActiveChannels>& num_levels,
  OffsetT width,
  OffsetT height,
  OffsetT row_pitch) -> array<c2h::host_vector<CounterT>, ActiveChannels>
{
  auto h_histogram = array<c2h::host_vector<CounterT>, ActiveChannels>{};
  for (size_t c = 0; c < ActiveChannels; ++c)
  {
    h_histogram[c].resize(num_levels[c] - 1);
  }
  for (OffsetT row = 0; row < height; ++row)
  {
    for (OffsetT item = 0; item < width; ++item)
    {
      for (size_t c = 0; c < ActiveChannels; ++c)
      {
        // TODO(bgruber): use an mdspan to access h_samples
        const auto offset = row * (row_pitch / sizeof(SampleT)) + item * Channels + c;
        const int bin     = sample_to_bin_index(static_cast<int>(c), h_samples[offset]);
        if (bin >= 0 && bin < static_cast<int>(h_histogram[c].size())) // if bin is valid
        {
          ++h_histogram[c][bin];
        }
      }
    }
  }
  return h_histogram;
}

// Computes the [lower_level, upper_level] sample range for a channel with `num_bins` bins, laid out inside
// [0:max_level]. The range gets narrower the fewer bins a channel uses. Example:
//    max_level = 256
//   num_levels = { 257, 129,  65 }
//  lower_level = {   0,  64,  96 }
//  upper_level = { 256, 192, 160 }
//
// The bounds are derived by shrinking [0:max_level] by the bins the channel does not use, instead of growing
// `num_bins * min_bin_width` around the center. The latter rounds up beyond max_level and thus yields infinity when
// max_level is the maximum of a floating point LevelT, see NVIDIA/cccl#1793.
template <typename LevelT>
auto compute_bin_range(int num_bins, LevelT max_level, int max_level_count) -> array<LevelT, 2>
{
  const auto min_bin_width = max_level / (max_level_count - 1);
  REQUIRE(min_bin_width > 0);

  const int unused_bins       = (max_level_count - 1) - num_bins;
  const int unused_bins_below = unused_bins / 2;
  const int unused_bins_above = unused_bins - unused_bins_below;

  const auto lower_level = static_cast<LevelT>(unused_bins_below * min_bin_width);
  const auto upper_level = static_cast<LevelT>(max_level - unused_bins_above * min_bin_width);
  // `lower_level < upper_level` alone does not catch an overflow to +/-infinity, which is how #1793 went unnoticed
  if constexpr (!cs::is_unsigned_v<LevelT>)
  {
    REQUIRE(lower_level >= LevelT{});
  }
  REQUIRE(upper_level <= max_level);
  REQUIRE(lower_level < upper_level);
  return {lower_level, upper_level};
}

template <size_t ActiveChannels, typename LevelT>
auto setup_bin_levels_for_even(const array<int, ActiveChannels>& num_levels, LevelT max_level, int max_level_count)
  -> array<array<LevelT, ActiveChannels>, 2>
{
  array<array<LevelT, ActiveChannels>, 2> levels{};
  auto& lower_level = levels[0];
  auto& upper_level = levels[1];

  // TODO(bgruber): eventually, we could just pick a random lower/upper bound for each channel

  for (size_t c = 0; c < ActiveChannels; ++c)
  {
    CAPTURE(c, num_levels[c]);
    const auto [lower, upper] = compute_bin_range(num_levels[c] - 1, max_level, max_level_count);
    lower_level[c]            = lower;
    upper_level[c]            = upper;
  }
  return levels;
}

template <size_t ActiveChannels, typename LevelT>
auto setup_bin_levels_for_range(const array<int, ActiveChannels>& num_levels, LevelT max_level, int max_level_count)
  -> array<c2h::host_vector<LevelT>, ActiveChannels>
{
  // TODO(bgruber): eventually, we could just pick random levels for each channel

  const auto min_bin_width = max_level / (max_level_count - 1);

  array<c2h::host_vector<LevelT>, ActiveChannels> levels;
  for (size_t c = 0; c < ActiveChannels; ++c)
  {
    CAPTURE(c, num_levels[c]);
    levels[c].resize(num_levels[c]);
    const int num_bins        = num_levels[c] - 1;
    const auto [lower, upper] = compute_bin_range(num_bins, max_level, max_level_count);
    for (int l = 0; l < num_levels[c]; ++l)
    {
      // The last level is taken from the range instead of being computed, because `lower + num_bins * min_bin_width`
      // rounds up beyond max_level and thus yields infinity when max_level is the maximum of a floating point LevelT,
      // see NVIDIA/cccl#1793.
      levels[c][l] = (l == num_bins) ? upper : static_cast<LevelT>(lower + l * min_bin_width);
      if (l > 0)
      {
        REQUIRE(levels[c][l - 1] < levels[c][l]);
      }
    }
  }
  return levels;
}

template <size_t ActiveChannels>
auto generate_level_counts_to_test(int max_level_count) -> array<int, ActiveChannels>
{
  // TODO(bgruber): eventually, just pick a random number of levels per channel

  // first channel tests maximum number of levels, later channels less and less
  array<int, ActiveChannels> r{max_level_count};
  for (size_t c = 1; c < ActiveChannels; ++c)
  {
    r[c] = r[c - 1] / 2 + 1;
  }
  return r;
}

struct bit_and_anything
{
  template <typename T>
  __host__ __device__ auto operator()(const T& a, const T& b) const -> T
  {
    using U = typename cub::Traits<T>::UnsignedBits;
    return cuda::std::bit_cast<T>(static_cast<U>(cuda::std::bit_cast<U>(a) & cuda::std::bit_cast<U>(b)));
  }
};

template <typename SampleT, int Channels, size_t ActiveChannels, typename CounterT, typename LevelT, typename OffsetT>
void test_even_and_range(LevelT max_level, int max_level_count, OffsetT width, OffsetT height, int entropy_reduction = 0)
{
  const auto padding_bytes = static_cast<OffsetT>(GENERATE(size_t{0}, 13 * sizeof(SampleT)));
  CAPTURE(
    c2h::type_name<SampleT>(),
    c2h::type_name<CounterT>(),
    c2h::type_name<LevelT>(),
    c2h::type_name<OffsetT>(),
    Channels,
    ActiveChannels,
    CoutCast(max_level),
    max_level_count,
    width,
    height,
    padding_bytes,
    entropy_reduction);

  // Prepare input image (samples)
  const OffsetT row_pitch = width * Channels * sizeof(SampleT) + padding_bytes;
  const auto num_levels   = generate_level_counts_to_test<ActiveChannels>(max_level_count);

  const OffsetT total_samples = height * (row_pitch / sizeof(SampleT));
  c2h::device_vector<SampleT> d_samples;
  d_samples.resize(total_samples);

  if (entropy_reduction >= 0)
  {
    c2h::gen(C2H_SEED(1), d_samples, SampleT{0}, static_cast<SampleT>(max_level));
    if (entropy_reduction > 0)
    {
      c2h::device_vector<SampleT> tmp(d_samples.size());
      for (int i = 0; i < entropy_reduction; ++i)
      {
        c2h::gen(C2H_SEED(1), tmp);
        thrust::transform(
          c2h::device_policy, d_samples.cbegin(), d_samples.cend(), tmp.cbegin(), d_samples.begin(), bit_and_anything{});
      }
    }
  }

  auto h_samples = c2h::host_vector<SampleT>(d_samples);

  // Allocate output histogram
  auto d_histogram = array<c2h::device_vector<CounterT>, ActiveChannels>();
  for (size_t c = 0; c < ActiveChannels; ++c)
  {
    d_histogram[c].resize(num_levels[c] - 1);
  }

  SECTION("HistogramEven")
  {
    // Setup levels
    const auto levels       = setup_bin_levels_for_even(num_levels, max_level, max_level_count);
    const auto& lower_level = levels[0]; // TODO(bgruber): use structured bindings in C++20 (lambda capture below)
    const auto& upper_level = levels[1];
    CAPTURE(lower_level, upper_level);

    // Compute reference result
    [[maybe_unused]] auto fp_scales = array<LevelT, ActiveChannels>{}; // only used when LevelT is floating point
    for (size_t c = 0; c < ActiveChannels; ++c)
    {
      if constexpr (!cs::is_integral_v<LevelT>)
      {
        fp_scales[c] = static_cast<LevelT>(num_levels[c] - 1) / static_cast<LevelT>(upper_level[c] - lower_level[c]);
      }
    }

    auto sample_to_bin_index = [&](int channel, SampleT sample) {
      using common_t             = cs::common_type_t<LevelT, SampleT>;
      const auto n               = num_levels[channel];
      const auto max             = static_cast<common_t>(upper_level[channel]);
      const auto min             = static_cast<common_t>(lower_level[channel]);
      const auto promoted_sample = static_cast<common_t>(sample);
      if (promoted_sample < min || promoted_sample >= max)
      {
        return n; // out of range
      }
      if constexpr (cs::is_integral_v<LevelT>)
      {
        // Accurate bin computation following the arithmetic we guarantee in the HistoEven docs
        return static_cast<int>(static_cast<uint64_t>(promoted_sample - min) * static_cast<uint64_t>(n - 1)
                                / static_cast<uint64_t>(max - min));
      }
      else
      {
        return static_cast<int>((sample - min) * fp_scales[channel]);
      }
      _CCCL_UNREACHABLE();
    };
    auto h_histogram = compute_reference_result<Channels, CounterT>(
      h_samples, sample_to_bin_index, num_levels, width, height, row_pitch);

    // Compute result and verify
    {
      const auto* sample_ptr = unwrap(thrust::raw_pointer_cast(d_samples.data()));
      if constexpr (ActiveChannels == 1 && Channels == 1)
      {
        if (true) // NOLINT(readability-simplify-boolean-expr)
        {
          // call new API entry-point
          histogram_even(
            sample_ptr,
            to_array_of_ptrs(d_histogram)[0],
            num_levels[0],
            unwrap(lower_level)[0],
            unwrap(upper_level)[0],
            width,
            height,
            row_pitch);
        }
        else
        {
          // compile old API entry-point
          histogram_even(
            sample_ptr,
            unwrap(thrust::raw_pointer_cast(d_histogram[0].data())),
            num_levels[0],
            unwrap(lower_level.data())[0],
            unwrap(upper_level.data())[0],
            width,
            height,
            row_pitch);
        }
      }
      else
      {
        if (true) // NOLINT(readability-simplify-boolean-expr)
        {
          // new API entry-point
          multi_histogram_even<Channels, ActiveChannels>(
            sample_ptr,
            to_array_of_ptrs(d_histogram),
            num_levels,
            unwrap(lower_level),
            unwrap(upper_level),
            width,
            height,
            row_pitch);
        }
        else
        {
          // call new API entry-point
          auto d_histogram_ptrs    = to_caller_vector_of_ptrs(d_histogram);
          const auto d_num_levels  = caller_vector<int>(num_levels.begin(), num_levels.end());
          const auto d_lower_level = caller_vector<LevelT>(lower_level.begin(), lower_level.end());
          const auto d_upper_level = caller_vector<LevelT>(upper_level.begin(), upper_level.end());
          multi_histogram_even<Channels, ActiveChannels>(
            sample_ptr,
            unwrap(thrust::raw_pointer_cast(d_histogram_ptrs.data())),
            thrust::raw_pointer_cast(d_num_levels.data()),
            unwrap(thrust::raw_pointer_cast(d_lower_level.data())),
            unwrap(thrust::raw_pointer_cast(d_upper_level.data())),
            width,
            height,
            row_pitch);
        }
      }
    }
    for (size_t c = 0; c < ActiveChannels; ++c)
    {
      CHECK(h_histogram[c] == d_histogram[c]);
    }
  }

  SECTION("HistogramRange")
  {
    // Setup levels
    const auto h_levels = setup_bin_levels_for_range(num_levels, max_level, max_level_count);
    CAPTURE(h_levels);

    // Compute reference result
    const auto sample_to_bin_index = [&](int channel, SampleT sample) {
      const auto* l  = h_levels[channel].data();
      const auto n   = static_cast<int>(h_levels[channel].size());
      const auto* ub = std::upper_bound(l, l + n, static_cast<LevelT>(sample));
      return ub == l /* sample smaller than first bin */ ? n : static_cast<int>(std::distance(l, ub) - 1);
    };
    auto h_histogram = compute_reference_result<Channels, CounterT>(
      h_samples, sample_to_bin_index, num_levels, width, height, row_pitch);

    // Compute result and verify
    {
      const auto* sample_ptr = unwrap(thrust::raw_pointer_cast(d_samples.data()));
      auto d_levels          = array<c2h::device_vector<LevelT>, ActiveChannels>{};
      std::copy(h_levels.begin(), h_levels.end(), d_levels.begin());
      if constexpr (ActiveChannels == 1 && Channels == 1)
      {
        if (true) // NOLINT(readability-simplify-boolean-expr)
        {
          // call new API entry-point
          histogram_range(
            sample_ptr,
            to_array_of_ptrs(d_histogram)[0],
            num_levels[0],
            to_array_of_const_ptrs(d_levels)[0],
            width,
            height,
            row_pitch);
        }
        else
        {
          // compile old API entry-point
          histogram_range(
            sample_ptr,
            unwrap(thrust::raw_pointer_cast(d_histogram[0].data())),
            num_levels[0],
            unwrap(thrust::raw_pointer_cast(d_levels[0].data())),
            width,
            height,
            row_pitch);
        }
      }
      else
      {
        if (true) // NOLINT(readability-simplify-boolean-expr)
        {
          // call new API entry-point
          auto d_histogram_ptrs = to_array_of_ptrs(d_histogram);
          auto level_ptrs       = to_array_of_const_ptrs(d_levels);
          multi_histogram_range<Channels, ActiveChannels>(
            sample_ptr, d_histogram_ptrs, num_levels, level_ptrs, width, height, row_pitch);
        }
        else
        {
          // compile old API entry-point
          auto d_histogram_ptrs   = to_caller_vector_of_ptrs(d_histogram);
          const auto d_num_levels = caller_vector<int>(num_levels.begin(), num_levels.end());
          const auto level_ptrs   = to_caller_vector_of_ptrs(d_levels);
          multi_histogram_range<Channels, ActiveChannels>(
            sample_ptr,
            unwrap(thrust::raw_pointer_cast(d_histogram_ptrs.data())),
            thrust::raw_pointer_cast(d_num_levels.data()),
            unwrap(thrust::raw_pointer_cast(level_ptrs.data())),
            width,
            height,
            row_pitch);
        }
      }
    }
    for (size_t c = 0; c < ActiveChannels; ++c)
    {
      CHECK(h_histogram[c] == d_histogram[c]);
    }
  }
}

using types = c2h::type_list<
  std::int8_t,
  char,
  std::uint8_t,
  std::int16_t,
  std::uint16_t,
  std::int32_t,
  std::uint32_t,
  std::int64_t,
  std::uint64_t,
#if TEST_HALF_T()
  half_t,
#endif // TEST_HALF_T()
#if TEST_BF_T()
  bfloat16_t,
#endif // TEST_BF_T()
  float,
  double>;

CUB_TEST("DeviceHistogram::Histogram* basic use", "[histogram][device]", CUB_SMALL, types)
{
  using sample_t = c2h::get<0, TestType>;
  using level_t  = cs::conditional_t<cuda::is_floating_point_v<sample_t>, sample_t, int>;
  // Max for int8/uint8 is 2^8, for half_t is 2^10, for bfloat16_t is 2^7 (only integers up to 2^8 are exactly
  // representable). Beyond, we would need a different level generation
#if TEST_BF_T()
  constexpr int max = sizeof(sample_t) == 1 || cuda::std::is_same_v<sample_t, bfloat16_t> ? 126 : 1024;
#else // ^^^ TEST_BF_T() ^^^ / vvv !TEST_BF_T() vvv
  constexpr int max = sizeof(sample_t) == 1 ? 126 : 1024;
#endif // !TEST_BF_T()
  const auto max_level       = level_t{max};
  const auto max_level_count = max + 1;
  test_even_and_range<sample_t, 4, 3, int>(max_level, max_level_count, 1920, 1080);
}

#if TEST_BF_T()
// bfloat16_t is excluded because the reference computes bins with bfloat16_t arithmetic (rounding after every
// operation), which does not match the float arithmetic of the device implementation when the bin scale is not
// exactly representable, as is the case for the huge level ranges of this test
using large_level_types = c2h::remove<types, bfloat16_t>;
#else // ^^^ TEST_BF_T() ^^^ / vvv !TEST_BF_T() vvv
using large_level_types = types;
#endif // !TEST_BF_T()

// This test covers int32 and int64 arithmetic for bin computation
CUB_TEST("DeviceHistogram::Histogram* large levels", "[histogram][device]", CUB_SMALL, large_level_types)
{
  using sample_t             = c2h::get<0, TestType>;
  using level_t              = sample_t;
  const auto max_level_count = 128;
  auto max_level             = cuda::std::numeric_limits<level_t>::max();
  if constexpr (sizeof(sample_t) > sizeof(int))
  {
    max_level /= static_cast<level_t>(max_level_count - 1); // cf. overflow detection in ScaleTransform::MayOverflow
  }
  test_even_and_range<sample_t, 4, 3, int>(max_level, max_level_count, 1920, 1080);
}

CUB_TEST("DeviceHistogram::Histogram* odd image sizes", "[histogram][device]", CUB_SMALL)
{
  using sample_t                = int;
  using level_t                 = int;
  constexpr sample_t max_level  = 256;
  constexpr int max_level_count = 256 + 1;

  using P      = cs::pair<int, int>;
  const auto p = GENERATE(P{1920, 0}, P{0, 0}, P{0, 1080}, P{1, 1}, P{15, 1}, P{1, 15}, P{10000, 1}, P{1, 10000});
  test_even_and_range<sample_t, 4, 3, int, level_t, int>(max_level, max_level_count, p.first, p.second);
}

CUB_TEST("DeviceHistogram::Histogram* entropy", "[histogram][device]", CUB_SMALL)
{
  const int entropy_reduction = GENERATE(-1, 3, 5); // entropy_reduction = -1 -> all samples == 0
  test_even_and_range<int, 4, 3, int>(256, 256 + 1, 1920, 1080, entropy_reduction);
}

template <int Channels, int ActiveChannels>
struct ChannelConfig
{
  static constexpr auto channels        = Channels;
  static constexpr auto active_channels = ActiveChannels;
};

CUB_TEST_LIST("DeviceHistogram::Histogram* channel configs",
              "[histogram][device]",
              CUB_SMALL,
              ChannelConfig<1, 1>,
              ChannelConfig<3, 3>,
              ChannelConfig<4, 3>,
              ChannelConfig<4, 4>)
{
  test_even_and_range<int, TestType::channels, TestType::active_channels, int, int, int>(256, 256 + 1, 128, 32);
}

// Testing only HistogramEven is fine, because HistogramRange shares the loading logic and the different binning
// implementations are not affected by the iterator.
CUB_TEST("DeviceHistogram::HistogramEven sample iterator", "[histogram_even][device]", CUB_SMALL)
{
  using sample_t                 = int;
  const auto width               = 100;
  const auto padding             = 13; // in elements
  const auto height              = 30;
  constexpr auto channels        = 4;
  constexpr auto active_channels = 3;
  const auto row_pitch           = (width + padding) * channels * static_cast<int>(sizeof(sample_t));
  const auto total_values        = (width + padding) * channels * height;

  const auto num_levels  = array<int, active_channels>{11, 3, 2};
  const auto lower_level = array<int, active_channels>{0, -10, cs::numeric_limits<int>::lowest()};
  const auto upper_level = array<int, active_channels>{total_values, 10, cs::numeric_limits<int>::max()};

  auto sample_iterator = cuda::counting_iterator<sample_t>(0);

  // Channel #0: 0, 4,  8, 12
  // Channel #1: 1, 5,  9, 13
  // Channel #2: 2, 6, 10, 14
  // unused:     3, 7, 11, 15

  auto d_histogram = array<c2h::device_vector<int>, active_channels>();
  for (int c = 0; c < active_channels; ++c)
  {
    d_histogram[c].resize(num_levels[c] - 1);
  }

  multi_histogram_even<channels, active_channels>(
    sample_iterator, to_array_of_ptrs(d_histogram), num_levels, lower_level, upper_level, width, height, row_pitch);

  CHECK(d_histogram[0] == c2h::host_vector<int>(10, (width * height) / 10));
  CHECK(d_histogram[1] == c2h::host_vector<int>{0, 3});
  CHECK(d_histogram[2] == c2h::host_vector<int>{width * height});
}

// Regression: https://github.com/NVIDIA/cub/issues/479
CUB_TEST("DeviceHistogram::Histogram* regression NVIDIA/cub#479", "[histogram][device]", CUB_SMALL)
{
  test_even_and_range<float, 4, 3, int>(12, 7, 1920, 1080);
}

CUB_TEST("DeviceHistogram::Histogram* down-conversion size_t to int", "[histogram][device]", CUB_SMALL)
{
  if constexpr (sizeof(size_t) != sizeof(int))
  {
    using offset_t = cs::make_signed_t<size_t>;
    test_even_and_range<unsigned char, 4, 3, int>(256, 256 + 1, offset_t{1920}, offset_t{1080});
  }
}

CUB_TEST("DeviceHistogram::HistogramRange levels/samples aliasing", "[histogram_range][device]", CUB_SMALL)
{
  constexpr int num_levels = 7;
  constexpr int h_samples[]{
    0,  2,  4,  6,  8,  10, 12, // levels
    1, // bin 0
    3,  3, // bin 1
    5,  5,  5, // bin 2
    7,  7,  7,  7, // bin 3
    9,  9,  9,  9,  9, // bin 4
    11, 11, 11, 11, 11, 11 // bin 5
  };

  auto d_histogram = c2h::device_vector<int>(num_levels - 1);
  auto d_samples   = c2h::device_vector<int>(cs::begin(h_samples), cs::end(h_samples));
  histogram_range(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    thrust::raw_pointer_cast(d_samples.data()), // Alias levels with samples (fancy way to `d_histogram[bin]++`).
    static_cast<int>(d_samples.size()));

  auto h_histogram = c2h::host_vector<int>(d_histogram);
  for (int bin = 0; bin < num_levels - 1; bin++)
  {
    // Each bin should contain `bin + 1` samples, plus one extra, since samples also contain levels.
    CHECK(h_histogram[bin] == bin + 2);
  }
}

// Limit this large-memory reproducer to the host launch path.
#if TEST_LAUNCH == 0
CUB_TEST("DeviceHistogram::MultiHistogramEven large privatized offsets", "[histogram_even][device]", CUB_LARGE)
try
{
  using sample_t  = int64_t;
  using counter_t = int;

  constexpr int num_bins    = 14234160;
  constexpr int num_samples = 822702;
  constexpr int num_levels  = num_bins + 1;

  auto sample_iterator = cuda::counting_iterator<sample_t>{0};
  array<counter_t*, 1> d_histogram_array{};
  const array<int, 1> num_levels_array  = {num_levels};
  const array<int, 1> lower_level_array = {0};
  const array<int, 1> upper_level_array = {num_bins};

  c2h::device_vector<counter_t> d_histogram(num_bins);
  d_histogram_array[0] = thrust::raw_pointer_cast(d_histogram.data());

  multi_histogram_even<1, 1>(
    sample_iterator, d_histogram_array, num_levels_array, lower_level_array, upper_level_array, num_samples);

  c2h::device_vector<int> d_bin_indices{num_samples - 1, num_samples};
  c2h::device_vector<counter_t> d_selected_bins(2);
  thrust::gather(
    c2h::device_policy, d_bin_indices.begin(), d_bin_indices.end(), d_histogram.begin(), d_selected_bins.begin());
  CHECK(d_selected_bins == c2h::host_vector<counter_t>{1, 0});
}
catch (...)
{
  c2h::skip_if_allocation_failure();
}

// Our bin computation for HistogramEven is guaranteed only for when (max_level - min_level) * num_bins does not
// overflow using uint64_t arithmetic. In case of overflow, we expect cudaErrorInvalidValue to be returned.
CUB_TEST_LIST("DeviceHistogram::HistogramEven bin computation does not overflow",
              "[histogram_even][device]",
              CUB_SMALL,
              uint8_t,
              uint16_t,
              uint32_t,
              uint64_t)
{
  using sample_t                 = TestType;
  using counter_t                = uint32_t;
  constexpr sample_t lower_level = 0;
  constexpr sample_t upper_level = cs::numeric_limits<sample_t>::max();
  constexpr auto num_samples     = 1000;
  auto d_samples                 = cuda::counting_iterator<sample_t>{0UL};
  auto d_histo_out               = c2h::device_vector<counter_t>(1024);
  const auto num_bins            = GENERATE(1, 2);

  // Verify we always initializes temp_storage_bytes
  constexpr size_t canary_bytes = 3;
  size_t temp_storage_bytes     = canary_bytes;
  const auto error1             = cub::DeviceHistogram::HistogramEven(
    nullptr,
    temp_storage_bytes,
    d_samples,
    raw_pointer_cast(d_histo_out.data()),
    num_bins + 1,
    lower_level,
    upper_level,
    num_samples);
  // CHECK(error1 == ???); // TODO(bgruber): add a new check? what is expected? It's neither 0 or 1.
  std::ignore = error1;
  CHECK(temp_storage_bytes != canary_bytes);

  auto temp_storage = c2h::device_vector<char>(temp_storage_bytes);
  const auto error2 = cub::DeviceHistogram::HistogramEven(
    raw_pointer_cast(temp_storage.data()),
    temp_storage_bytes,
    d_samples,
    raw_pointer_cast(d_histo_out.data()),
    num_bins + 1,
    lower_level,
    upper_level,
    num_samples);

  // Since test #1 is just a single bin, we expect it to succeed
  // Since we promote up to 64-bit integer arithmetic we expect tests to not overflow for types of
  // up to 4 bytes. For 64-bit and wider types, we do not perform further promotion to even wider
  // types, hence we expect cudaErrorInvalidValue to be returned to indicate of a potential overflow
  // Ensure we do not return an error on querying temporary storage requirements
  CHECK(error2 == (num_bins == 1 || sizeof(sample_t) <= 4UL ? cudaSuccess : cudaErrorInvalidValue));
}

// When the number of bins exceeds what LevelT can represent, the bin computation will overflow
// during the cast to CommonT. We expect cudaErrorInvalidValue to be returned.
CUB_TEST_LIST(
  "DeviceHistogram::HistogramEven num_bins exceeds LevelT range", "[histogram_even][device]", CUB_SMALL, int8_t, int16_t)
{
  using level_t   = TestType;
  using sample_t  = level_t; // Common case: LevelT == SampleT
  using counter_t = uint32_t;

  // Set up levels within a valid range for the type
  constexpr level_t lower_level = 0;
  constexpr level_t upper_level = 100; // Arbitrary valid range
  constexpr auto num_samples    = 1000;

  auto d_samples   = cuda::counting_iterator<sample_t>{0};
  auto d_histo_out = c2h::device_vector<counter_t>(4096);

  // Test with num_bins that exceeds what LevelT can represent
  // int8_t max = 127, so 128 bins will overflow
  // int16_t max = 32767, so 32768 bins will overflow
  const int num_bins_overflow = static_cast<int>(cs::numeric_limits<level_t>::max()) + 1;
  const int num_levels        = num_bins_overflow + 1;

  // Verify temp_storage_bytes is always initialized even on error
  constexpr size_t canary_bytes = 3;
  size_t temp_storage_bytes     = canary_bytes;

  const auto error1 = cub::DeviceHistogram::HistogramEven(
    nullptr,
    temp_storage_bytes,
    d_samples,
    raw_pointer_cast(d_histo_out.data()),
    num_levels,
    lower_level,
    upper_level,
    num_samples);

  // Should return error because num_bins overflows LevelT
  CHECK(error1 == cudaErrorInvalidValue);
  // Should still initialize temp_storage_bytes to a valid value
  CHECK(temp_storage_bytes != canary_bytes);

  // Also verify that valid num_bins works
  const int valid_num_bins   = static_cast<int>(cs::numeric_limits<level_t>::max());
  const int valid_num_levels = valid_num_bins + 1;

  temp_storage_bytes = canary_bytes;
  const auto error2  = cub::DeviceHistogram::HistogramEven(
    nullptr,
    temp_storage_bytes,
    d_samples,
    raw_pointer_cast(d_histo_out.data()),
    valid_num_levels,
    lower_level,
    static_cast<level_t>(valid_num_bins), // upper_level must accommodate all bins
    num_samples);

  CHECK(error2 == cudaSuccess);
  CHECK(temp_storage_bytes != canary_bytes);
}
#endif // TEST_LAUNCH == 0

// Regression test for https://github.com/NVIDIA/cub/issues/489: integer rounding errors lead to incorrect bin detection
CUB_TEST("DeviceHistogram::HistogramEven bin calculation regression", "[histogram_even][device]", CUB_SMALL)
{
  constexpr int num_levels   = 8;
  const auto h_histogram_ref = c2h::host_vector<int>{1, 5, 0, 2, 1, 0, 0};
  const auto d_samples       = c2h::device_vector<int>{2, 6, 7, 2, 3, 0, 2, 2, 6, 999};
  constexpr int lower_level  = 0;
  constexpr int upper_level  = 12;

  auto d_histogram = c2h::device_vector<int>(h_histogram_ref.size());
  histogram_even(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    lower_level,
    upper_level,
    static_cast<int>(d_samples.size()));
  CHECK(h_histogram_ref == d_histogram);
}

// Regression tests for NVIDIA/cccl#10975: the even-bin arithmetic computed sample - min_level and
// max_level - min_level in the narrow common type before widening, so level ranges wider than the
// common type wrapped around (silently misbinning) or overflowed signed types (spuriously rejected).
CUB_TEST("DeviceHistogram::HistogramEven level range wider than int16", "[histogram_even][device]", CUB_SMALL)
{
  // Full int16 range with 100 equal bins: expected bins are 0, 50, and 99.
  constexpr int num_bins        = 100;
  constexpr int16_t h_samples[] = {cs::numeric_limits<int16_t>::min(), 0, cs::numeric_limits<int16_t>::max() - 1};
  auto d_samples                = c2h::device_vector<int16_t>(cs::begin(h_samples), cs::end(h_samples));
  auto d_histogram              = c2h::device_vector<int>(num_bins);
  histogram_even(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_bins + 1,
    cs::numeric_limits<int16_t>::min(),
    cs::numeric_limits<int16_t>::max(),
    static_cast<int>(d_samples.size()));
  c2h::host_vector<int> h_histogram = d_histogram;
  CHECK(h_histogram[0] == 1);
  CHECK(h_histogram[num_bins / 2] == 1);
  CHECK(h_histogram[num_bins - 1] == 1);
}

CUB_TEST("DeviceHistogram::HistogramEven wide int32 level range is not spuriously rejected",
         "[histogram_even][device]",
         CUB_SMALL)
{
  // A [-1.5e9, 1.5e9) range with 100 bins is well within the documented uint64 overflow bound,
  // but used to wrap the level subtraction in int32 and return cudaErrorInvalidValue.
  constexpr int num_bins    = 100;
  constexpr int lower_level = -1500000000;
  constexpr int upper_level = 1500000000;
  // 1400000000 lies 29/30 of the way through the range, so it lands in bin 96.
  constexpr int h_samples[] = {lower_level, 0, 1400000000};
  auto d_samples            = c2h::device_vector<int>(cs::begin(h_samples), cs::end(h_samples));
  auto d_histogram          = c2h::device_vector<int>(num_bins);
  histogram_even(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_bins + 1,
    lower_level,
    upper_level,
    static_cast<int>(d_samples.size()));
  c2h::host_vector<int> h_histogram = d_histogram;
  CHECK(h_histogram[0] == 1);
  CHECK(h_histogram[num_bins / 2] == 1);
  CHECK(h_histogram[96] == 1);
}

#if TEST_BF_T()
// Regression test for https://github.com/NVIDIA/cccl/issues/10940: HistogramEven computed garbage bins for
// __nv_bfloat16 because ComputeBin read an uninitialized member of the ScaleT union.
CUB_TEST("DeviceHistogram::HistogramEven bfloat16 bin calculation regression", "[histogram_even][device]", CUB_SMALL)
{
  constexpr int num_levels = 101; // 100 bins over [0, 8), reciprocal 12.5 is exactly representable in __nv_bfloat16
  const auto lower_level   = __float2bfloat16(0.0f);
  const auto upper_level   = __float2bfloat16(8.0f);

  // All sample values are exactly representable in __nv_bfloat16
  const auto d_samples = c2h::device_vector<__nv_bfloat16>{
    __float2bfloat16(0.0f), // bin 0
    __float2bfloat16(0.71875f), // bin 8:  0.71875    * 12.5 = 8.984375     (9.0 when computed in __nv_bfloat16)
    __float2bfloat16(0.87890625f), // bin 10: 0.87890625 * 12.5 = 10.986328125 (11.0 when computed in __nv_bfloat16)
    __float2bfloat16(4.0f), // bin 50
    __float2bfloat16(7.96875f), // bin 99 (last bin)
    __float2bfloat16(8.0f), // out of range (== upper_level)
    __float2bfloat16(-1.0f)}; // out of range

  auto h_histogram_ref = c2h::host_vector<int>(num_levels - 1, 0);
  h_histogram_ref[0]   = 1;
  h_histogram_ref[8]   = 1;
  h_histogram_ref[10]  = 1;
  h_histogram_ref[50]  = 1;
  h_histogram_ref[99]  = 1;

  auto d_histogram = c2h::device_vector<int>(num_levels - 1);
  histogram_even(
    thrust::raw_pointer_cast(d_samples.data()),
    thrust::raw_pointer_cast(d_histogram.data()),
    num_levels,
    lower_level,
    upper_level,
    static_cast<int>(d_samples.size()));
  CHECK(h_histogram_ref == d_histogram);
}
#endif // TEST_BF_T()
// Regression test for NVIDIA/cccl#10977: signed byte samples produced negative privatized bin
// indices in the pass-thru byte-sample path and were never counted.
CUB_TEST("DeviceHistogram::Histogram* negative signed byte samples", "[histogram][device]", CUB_SMALL)
{
  constexpr int num_bins         = 4;
  constexpr int num_levels       = num_bins + 1;
  constexpr int8_t lower_level   = -60;
  constexpr int8_t upper_level   = 64;
  const int8_t h_samples[]       = {lower_level, -1, 10, 63};
  auto d_samples                 = c2h::device_vector<int8_t>(cs::begin(h_samples), cs::end(h_samples));
  const auto* const d_sample_ptr = thrust::raw_pointer_cast(d_samples.data());
  const c2h::host_vector<int> h_expected{1, 1, 1, 1};

  SECTION("HistogramEven")
  {
    auto d_histogram = c2h::device_vector<int>(num_bins);
    histogram_even(
      d_sample_ptr,
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      static_cast<int>(d_samples.size()));
    CHECK(d_histogram == h_expected);
  }

  SECTION("HistogramRange")
  {
    const int h_levels[] = {lower_level, -30, 0, 30, upper_level};
    auto d_levels        = c2h::device_vector<int>(cs::begin(h_levels), cs::end(h_levels));
    auto d_histogram     = c2h::device_vector<int>(num_bins);
    histogram_range(
      d_sample_ptr,
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      thrust::raw_pointer_cast(d_levels.data()),
      static_cast<int>(d_samples.size()));
    CHECK(d_histogram == h_expected);
  }
}

// Regression test for NVIDIA/cccl#10977: with more than 127 bins, full-range int8_t histograms lost
// bins through the SampleT round trip of privatized bin indices in StoreOutput.
CUB_TEST("DeviceHistogram::Histogram* full 8-bit domain", "[histogram][device]", CUB_SMALL)
{
  constexpr int num_bins    = 256;
  constexpr int num_levels  = num_bins + 1;
  constexpr int lower_level = -128;
  constexpr int upper_level = 128;

  c2h::host_vector<int8_t> h_all_samples(num_bins);
  for (int i = 0; i < num_bins; ++i)
  {
    h_all_samples[i] = static_cast<int8_t>(i + lower_level);
  }
  auto d_all_samples             = c2h::device_vector<int8_t>(h_all_samples.begin(), h_all_samples.end());
  const auto* const d_sample_ptr = thrust::raw_pointer_cast(d_all_samples.data());
  const c2h::host_vector<int> h_expected(num_bins, 1);
  auto d_histogram = c2h::device_vector<int>(num_bins);

  SECTION("HistogramEven")
  {
    histogram_even(
      d_sample_ptr,
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      lower_level,
      upper_level,
      static_cast<int>(d_all_samples.size()));
    CHECK(d_histogram == h_expected);
  }

  SECTION("HistogramRange")
  {
    c2h::host_vector<int> h_levels(num_levels);
    for (int i = 0; i < num_levels; ++i)
    {
      h_levels[i] = i + lower_level;
    }
    auto d_levels = c2h::device_vector<int>(h_levels.begin(), h_levels.end());
    histogram_range(
      d_sample_ptr,
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      thrust::raw_pointer_cast(d_levels.data()),
      static_cast<int>(d_all_samples.size()));
    CHECK(d_histogram == h_expected);
  }
}

// Regression test for NVIDIA/cccl#10976: the privatized bin index was cast through the sample type
// before the output decode op, so bin indices that are not exactly representable in the sample type
// were merged or dropped (and, for float-like types, could write out of bounds).
CUB_TEST("DeviceHistogram::Histogram* bin indices survive the output decode", "[histogram][device]", CUB_SMALL)
{
  constexpr int num_bins   = 65'536; // 2^16
  constexpr int num_levels = num_bins + 1;

  c2h::host_vector<int16_t> h_i16_samples(num_bins);
  for (int i = 0; i < num_bins; ++i)
  {
    h_i16_samples[i] = static_cast<int16_t>(i - 32768);
  }
  auto d_samples                 = c2h::device_vector<int16_t>(h_i16_samples.begin(), h_i16_samples.end());
  const auto* const d_sample_ptr = thrust::raw_pointer_cast(d_samples.data());

  const c2h::host_vector<int> h_expected(num_bins, 1);

  SECTION("HistogramEven")
  {
    auto d_histogram = c2h::device_vector<int>(num_bins);
    histogram_even(
      d_sample_ptr,
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      -32768,
      32768,
      static_cast<int>(d_samples.size()));
    CHECK(d_histogram == h_expected);
  }

  SECTION("HistogramRange")
  {
    c2h::host_vector<int> h_i16_levels(num_levels);
    for (int i = 0; i < num_levels; ++i)
    {
      h_i16_levels[i] = i - 32768;
    }
    auto d_levels    = c2h::device_vector<int>(h_i16_levels.begin(), h_i16_levels.end());
    auto d_histogram = c2h::device_vector<int>(num_bins);
    histogram_range(
      d_sample_ptr,
      thrust::raw_pointer_cast(d_histogram.data()),
      num_levels,
      thrust::raw_pointer_cast(d_levels.data()),
      static_cast<int>(d_samples.size()));
    CHECK(d_histogram == h_expected);
  }

#if TEST_HALF_T()
  // fp16 mantissa is 10 bits, so it has 11 bits of effective precision. It means it can represent exactly 2^11
  // integer values.
  SECTION("__half samples with more than 2048 bins")
  {
    constexpr int fp16_num_bins   = 3000;
    constexpr int fp16_num_levels = fp16_num_bins + 1;
    const auto exact_fp16         = [](int i) {
      // In [2048, 4096), the spacing between adjacent half values becomes 2.
      const int k = i < 2048 ? i : 2048 + ((i - 2048) * 2);
      return half_t{static_cast<float>(k) / 1024.0f};
    };

    c2h::host_vector<half_t> h_fp16_levels(fp16_num_levels);
    for (int i = 0; i < fp16_num_levels; ++i)
    {
      h_fp16_levels[i] = exact_fp16(i);
    }
    c2h::host_vector<half_t> h_fp16_samples(fp16_num_bins);
    for (int i = 0; i < fp16_num_bins; ++i)
    {
      h_fp16_samples[i] = exact_fp16(i);
    }
    auto d_fp16_levels  = c2h::device_vector<half_t>(h_fp16_levels.begin(), h_fp16_levels.end());
    auto d_fp16_samples = c2h::device_vector<half_t>(h_fp16_samples.begin(), h_fp16_samples.end());

    auto d_histogram = c2h::device_vector<int>(fp16_num_bins);
    histogram_range(
      unwrap(thrust::raw_pointer_cast(d_fp16_samples.data())),
      thrust::raw_pointer_cast(d_histogram.data()),
      fp16_num_levels,
      unwrap(thrust::raw_pointer_cast(d_fp16_levels.data())),
      fp16_num_bins);

    const c2h::host_vector<int> h_fp16_expected(fp16_num_bins, 1);
    CHECK(d_histogram == h_fp16_expected);
  }
#endif // TEST_HALF_T()
}

CUB_TEST("DeviceHistogram::HistogramRange byte samples with wide bins",
         "[histogram][device]",
         CUB_SMALL,
         c2h::type_list<std::int8_t, std::uint8_t>,
         c2h::enum_type_list<int, 1, 3>)
{
  using sample_t                    = c2h::get<0, TestType>;
  constexpr int num_active_channels = c2h::get<1, TestType>::value;
  constexpr int num_channels        = num_active_channels == 1 ? 1 : 4;
  const int num_pixels              = GENERATE(0, 257, 65'536);
  const int num_bins                = GENERATE(256, 2'097'152);
  CAPTURE(num_pixels, num_bins);

  auto d_samples = c2h::device_vector<sample_t>(num_pixels * num_channels);
  c2h::gen(C2H_SEED(2), d_samples, std::numeric_limits<sample_t>::lowest(), std::numeric_limits<sample_t>::max());
  c2h::host_vector<sample_t> h_samples = d_samples;
  if (num_pixels > 0)
  {
    // Always include both signed/unsigned domain endpoints in every active channel.
    for (int channel = 0; channel < num_active_channels; ++channel)
    {
      h_samples[channel]                = std::numeric_limits<sample_t>::lowest();
      h_samples[num_channels + channel] = std::numeric_limits<sample_t>::max();
    }
    d_samples = h_samples;
  }

  array<int, num_active_channels> num_levels{};
  num_levels.fill(num_bins + 1);
  auto h_levels    = array<c2h::host_vector<float>, num_active_channels>{};
  auto d_levels    = array<c2h::device_vector<float>, num_active_channels>{};
  auto d_histogram = array<c2h::device_vector<int>, num_active_channels>{};
  for (int channel = 0; channel < num_active_channels; ++channel)
  {
    // Channel zero covers the whole domain; other channels also exercise out-of-range samples.
    const float channel_offset = static_cast<float>(channel * 16);
    const float lower          = static_cast<float>(std::numeric_limits<sample_t>::lowest()) + channel_offset;
    const float upper          = static_cast<float>(std::numeric_limits<sample_t>::max()) + 1.0f - channel_offset;
    h_levels[channel].resize(num_bins + 1);
    for (int i = 0; i <= num_bins; ++i)
    {
      h_levels[channel][i] = lower + ((upper - lower) * (static_cast<float>(i) / static_cast<float>(num_bins)));
    }
    d_levels[channel] = h_levels[channel];
    d_histogram[channel].resize(num_bins);
  }
  const auto sample_to_bin_index = [&](int channel, sample_t sample) {
    const auto& levels = h_levels[channel];
    return static_cast<int>(std::upper_bound(levels.begin(), levels.end(), static_cast<float>(sample)) - levels.begin())
         - 1;
  };
  const auto expected = compute_reference_result<num_channels, int>(
    h_samples, sample_to_bin_index, num_levels, num_pixels, 1, num_pixels * num_channels);
  const auto* sample_ptr = thrust::raw_pointer_cast(d_samples.data());
  const auto outputs     = to_array_of_ptrs(d_histogram);
  const auto levels      = to_array_of_const_ptrs(d_levels);
  if constexpr (num_channels == 1)
  {
    histogram_range(sample_ptr, outputs[0], num_levels[0], levels[0], num_pixels);
  }
  else
  {
    multi_histogram_range<num_channels, num_active_channels>(sample_ptr, outputs, num_levels, levels, num_pixels);
  }
  for (int channel = 0; channel < num_active_channels; ++channel)
  {
    REQUIRE(expected[channel] == d_histogram[channel]);
  }
}

CUB_TEST("DeviceHistogram::HistogramEven byte samples",
         "[histogram][device]",
         CUB_SMALL,
         c2h::type_list<std::int8_t, std::uint8_t>,
         c2h::enum_type_list<int, 1, 3>)
{
  using sample_t                    = c2h::get<0, TestType>;
  constexpr int num_active_channels = c2h::get<1, TestType>::value;
  constexpr int num_channels        = num_active_channels == 1 ? 1 : 4;
  const int num_pixels              = GENERATE(0, 257, 65'536);
  const int num_bins                = GENERATE(1, 7, 256);
  CAPTURE(num_pixels, num_bins);

  auto d_samples = c2h::device_vector<sample_t>(num_pixels * num_channels);
  c2h::gen(C2H_SEED(2), d_samples, std::numeric_limits<sample_t>::lowest(), std::numeric_limits<sample_t>::max());
  c2h::host_vector<sample_t> h_samples = d_samples;
  if (num_pixels > 0)
  {
    // Always include both signed/unsigned domain endpoints in every active channel.
    for (int channel = 0; channel < num_active_channels; ++channel)
    {
      h_samples[channel]                = std::numeric_limits<sample_t>::lowest();
      h_samples[num_channels + channel] = std::numeric_limits<sample_t>::max();
    }
    d_samples = h_samples;
  }

  array<int, num_active_channels> num_levels{};
  num_levels.fill(num_bins + 1);
  array<int, num_active_channels> lower_level{};
  array<int, num_active_channels> upper_level{};
  auto d_histogram = array<c2h::device_vector<int>, num_active_channels>{};
  for (int channel = 0; channel < num_active_channels; ++channel)
  {
    // Channel zero covers the whole domain; other channels also exercise out-of-range samples.
    lower_level[channel] = std::numeric_limits<sample_t>::lowest() + channel * 16;
    upper_level[channel] = std::numeric_limits<sample_t>::max() + 1 - channel * 16;
    d_histogram[channel].resize(num_bins);
  }
  const auto sample_to_bin_index = [&](int channel, sample_t sample) {
    const int lower = lower_level[channel];
    const int upper = upper_level[channel];
    if (sample < lower || sample >= upper)
    {
      return -1;
    }
    return static_cast<int>(std::int64_t{sample - lower} * num_bins / (upper - lower));
  };
  const auto expected = compute_reference_result<num_channels, int>(
    h_samples, sample_to_bin_index, num_levels, num_pixels, 1, num_pixels * num_channels);
  const auto* sample_ptr = thrust::raw_pointer_cast(d_samples.data());
  const auto outputs     = to_array_of_ptrs(d_histogram);
  if constexpr (num_channels == 1)
  {
    histogram_even(sample_ptr, outputs[0], num_levels[0], lower_level[0], upper_level[0], num_pixels);
  }
  else
  {
    multi_histogram_even<num_channels, num_active_channels>(
      sample_ptr, outputs, num_levels, lower_level, upper_level, num_pixels);
  }
  for (int channel = 0; channel < num_active_channels; ++channel)
  {
    REQUIRE(expected[channel] == d_histogram[channel]);
  }
}

// A negative sample is below every unsigned level and must not be counted. It used to be converted to the level type
// (HistogramRange) or to the common type of sample and level (HistogramEven), which wrapped it into the last bin.
CUB_TEST_LIST("DeviceHistogram::Histogram* negative samples with unsigned levels",
              "[histogram][device]",
              CUB_SMALL,
              int8_t,
              int16_t,
              int32_t)
{
  using sample_t                 = TestType;
  const sample_t h_samples[]     = {-6, -1, 5, 120};
  auto d_samples                 = c2h::device_vector<sample_t>(cs::begin(h_samples), cs::end(h_samples));
  const auto* const d_sample_ptr = thrust::raw_pointer_cast(d_samples.data());

  SECTION("HistogramEven")
  {
    constexpr int num_bins         = 4;
    constexpr uint32_t lower_level = 0;
    constexpr uint32_t upper_level = cs::numeric_limits<uint32_t>::max();
    auto d_histogram               = c2h::device_vector<int>(num_bins);
    histogram_even(
      d_sample_ptr,
      thrust::raw_pointer_cast(d_histogram.data()),
      num_bins + 1,
      lower_level,
      upper_level,
      static_cast<int>(d_samples.size()));
    CHECK(d_histogram == c2h::host_vector<int>{2, 0, 0, 0});
  }

  SECTION("HistogramRange")
  {
    const uint8_t h_levels[] = {0, 100, 200, 255};
    auto d_levels            = c2h::device_vector<uint8_t>(cs::begin(h_levels), cs::end(h_levels));
    auto d_histogram         = c2h::device_vector<int>(3);
    histogram_range(
      d_sample_ptr,
      thrust::raw_pointer_cast(d_histogram.data()),
      static_cast<int>(d_levels.size()),
      thrust::raw_pointer_cast(d_levels.data()),
      static_cast<int>(d_samples.size()));
    CHECK(d_histogram == c2h::host_vector<int>{1, 1, 0});
  }
}

// A sample above the largest value of the level type is above every level and must not be counted. It used to be
// converted to the level type, which wrapped it into a bin.
CUB_TEST("DeviceHistogram::HistogramRange samples above the level type's range", "[histogram_range][device]", CUB_SMALL)
{
  SECTION("signed samples, unsigned levels")
  {
    const int16_t h_samples[] = {5, 300};
    const uint8_t h_levels[]  = {0, 100, 200, 255};
    auto d_samples            = c2h::device_vector<int16_t>(cs::begin(h_samples), cs::end(h_samples));
    auto d_levels             = c2h::device_vector<uint8_t>(cs::begin(h_levels), cs::end(h_levels));
    auto d_histogram          = c2h::device_vector<int>(3);
    histogram_range(
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      static_cast<int>(d_levels.size()),
      thrust::raw_pointer_cast(d_levels.data()),
      static_cast<int>(d_samples.size()));
    CHECK(d_histogram == c2h::host_vector<int>{1, 0, 0});
  }

  SECTION("unsigned samples, signed levels")
  {
    const uint8_t h_samples[] = {5, 250};
    const int8_t h_levels[]   = {-10, 0, 10};
    auto d_samples            = c2h::device_vector<uint8_t>(cs::begin(h_samples), cs::end(h_samples));
    auto d_levels             = c2h::device_vector<int8_t>(cs::begin(h_levels), cs::end(h_levels));
    auto d_histogram          = c2h::device_vector<int>(2);
    histogram_range(
      thrust::raw_pointer_cast(d_samples.data()),
      thrust::raw_pointer_cast(d_histogram.data()),
      static_cast<int>(d_levels.size()),
      thrust::raw_pointer_cast(d_levels.data()),
      static_cast<int>(d_samples.size()));
    CHECK(d_histogram == c2h::host_vector<int>{0, 1});
  }
}
