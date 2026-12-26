//===----------------------------------------------------------------------===//
//
// Part of CUDASTF in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

/**
 * @file
 *
 * @brief Implements the tracking and recording of task statistics. Each task is uniquely
 * identified by the user set task symbol and the size of its dependencies. Can be enabled
 * by setting the CUDASTF_CALIBRATION_FILE environment variable to point to the file which
 * will store the results.
 *
 *
 * CUDASTF_CALIBRATION_FILE
 */

#pragma once

#include <cuda/__cccl_config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/source_location>

#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/exception_policy.cuh>
#include <cuda/experimental/__stf/utility/hash.cuh>
#include <cuda/experimental/__utility/meyers_singleton.cuh>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>

namespace cuda::experimental::stf::reserved
{
/**
 * @brief This class stores statistics about task execution time
 */
class task_statistics : public ::cuda::experimental::meyers_singleton<task_statistics>
{
protected:
  task_statistics()
  {
    if (const char* filename = ::std::getenv("CUDASTF_CALIBRATION_FILE"))
    {
      calibration_file = filename;
    }
  }

  ~task_statistics()
  {
    if (!calibration_file.empty())
    {
      write_stats();
    }
  }

public:
  bool is_calibrating() const
  {
    return !calibration_file.empty();
  }

  struct measurement
  {
    bool enabled;
    size_t footprint;

    explicit operator bool() const noexcept
    {
      return enabled;
    }
  };

  // release() drops all logical-data handles before the timing epilogue runs.
  // Keep a single footprint per measured task, without adding state to task_dep.
  template <typename Task>
  [[nodiscard]] measurement prepare(const Task& t, bool dot_timing) const
  {
    measurement result{dot_timing, 0};
    if (is_calibrating())
    {
      result.enabled = true;
      for (const auto& dep : t.get_task_deps())
      {
        // The task validates uninitialized handles at start().
        if (!dep.has_data())
        {
          continue;
        }
        const auto data = dep.get_data();
        if (data.is_initialized())
        {
          result.footprint += data.get_data_interface().data_footprint();
        }
      }
    }
    return result;
  }

  //! @brief Records calibration data without disrupting task teardown on failure.
  //!
  //! @param[in] t The task whose timing is recorded.
  //! @param[in] footprint Aggregated before dependency release.
  //! @param[in] time The task duration in milliseconds.
  //! @param[in] loc The caller location reported if recording fails.
  template <typename task_type>
  void log_task_time(const task_type& t,
                     size_t footprint,
                     double time,
                     const ::cuda::std::source_location loc = ::cuda::std::source_location::current()) noexcept
  {
    // Calibration is diagnostic only; allocation failures must not interfere
    // with task teardown.
    sump::notify.at(loc)->*[&] {
      auto key = ::std::pair{t.get_symbol(), footprint};

      auto it = statistics.find(key);
      if (it == statistics.end())
      {
        statistics.emplace(key, statistic(time));
      }
      else
      {
        it->second.update(time);
      }
    };
  }
  /**
   * @brief Time a task between two recorded events and hand the result to the DOT trace and the
   * calibration statistics.
   *
   * Timing is telemetry. A CUDA error here is usually a sticky error from earlier device work
   * surfacing at the next API call; with exceptions enabled it is reported and the task still
   * completes, clear() included. (Without exceptions cuda_try ends the program with a report, as
   * cuda_safe_call did.) Only a sink can change the outcome of the call; a guard cannot.
   *
   * @param t The task being timed
   * @param sample Timing request captured before dependency release
   * @param start_event Event recorded when the task started
   * @param end_event Event to record now, on `stream`
   * @param stream Stream the task ran on
   * @param dot Per-context DOT tracer
   * @param device Device that executed the task, or -1 if unspecified
   * @param loc The caller location reported if timing fails
   */
  template <typename task_type, typename dot_type>
  void record_task_timing(
    const task_type& t,
    measurement sample,
    cudaEvent_t start_event,
    cudaEvent_t end_event,
    cudaStream_t stream,
    dot_type& dot,
    int device                             = -1,
    const ::cuda::std::source_location loc = ::cuda::std::source_location::current()) noexcept
  {
    sump::notify.at(loc)->*[&] {
      cuda_try<cudaEventRecord>(end_event, stream);
      cuda_try<cudaEventSynchronize>(end_event);
      const float milliseconds = cuda_try<cudaEventElapsedTime>(start_event, end_event);
      if (dot.is_tracing())
      {
        dot.add_vertex_timing(t, milliseconds, device);
      }
      if (is_calibrating())
      {
        log_task_time(t, sample.footprint, milliseconds);
      }
    };
  }

  class statistic
  {
  public:
    statistic() = delete;
    explicit statistic(double initial_time)
        : num_calls(1)
        , mean(initial_time)
        , squares(0.0)
    {}

    void update(double new_time)
    {
      // Use Welford's method to compute mean https://stackoverflow.com/a/15638726
      num_calls++;

      double delta = new_time - mean;

      mean += delta / num_calls;
      squares += delta * (new_time - mean);

      double variance = (num_calls == 1 ? 0 : squares / (num_calls - 1));
      stddev          = ::std::sqrt(variance);
    }

    int get_num_calls() const
    {
      return num_calls;
    }
    double get_mean() const
    {
      return mean;
    }
    double get_stddev() const
    {
      return stddev;
    }

  private:
    int num_calls  = 0;
    double mean    = 0.0;
    double squares = 0.0;

    double stddev = 0.0;
  };

  using statistics_map_key_t = ::std::pair<::std::string, size_t>;
  using statistics_map_t =
    ::std::unordered_map<statistics_map_key_t, statistic, cuda::experimental::stf::hash<statistics_map_key_t>>;

private:
  ::std::string calibration_file;

  void write_stats() const
  {
    ::std::ofstream file(calibration_file);
    if (!file)
    {
      ::std::cerr << "Failed to write to calibration file '" << calibration_file << "'.\n";
      return;
    }

    file << "task,size,num_calls,mean,stddev\n";
    for (const auto& [key, value] : statistics)
    {
      double stddev = value.get_stddev();
      file << key.first << "," << key.second << "," << value.get_num_calls() << "," << value.get_mean() << "," << stddev
           << '\n';
    }

    file.close();
    if (file.rdstate() & ::std::ifstream::failbit)
    {
      ::std::cerr << "ERROR: Closing calibration file failed.\n";
    }
  }

  statistics_map_t statistics;
};
} // namespace cuda::experimental::stf::reserved
