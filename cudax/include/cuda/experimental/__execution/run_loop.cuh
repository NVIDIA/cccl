//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA C++ Core Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#ifndef __CUDAX_EXECUTION_RUN_LOOP
#define __CUDAX_EXECUTION_RUN_LOOP

#include <cuda/std/detail/__config>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <cuda/__utility/immovable.h>
#include <cuda/std/__atomic/order.h>
#include <cuda/std/__utility/exchange.h>
#include <cuda/std/atomic>

#include <cuda/experimental/__detail/type_traits.cuh>
#include <cuda/experimental/__detail/utility.cuh>
#include <cuda/experimental/__execution/atomic_intrusive_queue.cuh>
#include <cuda/experimental/__execution/completion_behavior.cuh>
#include <cuda/experimental/__execution/completion_signatures.cuh>
#include <cuda/experimental/__execution/cpos.cuh>
#include <cuda/experimental/__execution/domain.cuh>
#include <cuda/experimental/__execution/env.cuh>
#include <cuda/experimental/__execution/fwd.cuh>
#include <cuda/experimental/__execution/queries.cuh>

#include <cuda/experimental/__execution/prologue.cuh>

namespace cuda::experimental::execution
{
class _CCCL_TYPE_VISIBILITY_DEFAULT __run_loop_base : __immovable
{
public:
  _CCCL_HIDE_FROM_ABI __run_loop_base() = default;

  _CCCL_HOST_DEVICE_API void run() noexcept
  {
    // Execute work items until the finish task has run. A nested call only waits for __finishing_, because the
    // outer call may already have dequeued the finish task.
    const bool __nested = ::cuda::std::exchange(__running_, true);
    while (__nested ? !__finishing_.load(::cuda::std::memory_order_acquire) : !__finish_task_.__done_)
    {
      __queue_.wait_for_item();
      __execute_all();
    }
    // drain the queue, taking care to execute any tasks that get added while
    // executing the remaining tasks:
    while (__execute_all())
      ;
  }

  _CCCL_HOST_DEVICE_API void finish() noexcept
  {
    if (!__finishing_.exchange(true, ::cuda::std::memory_order_acq_rel))
    {
      // push a work item to the queue to wake up the consuming thread and let it
      // finish. Do not touch *this afterwards: run() may have returned and the
      // loop may have been destroyed.
      __queue_.push(&__finish_task_);
    }
  }

  struct _CCCL_TYPE_VISIBILITY_DEFAULT __task : __immovable
  {
    using __execute_fn_t _CCCL_NODEBUG = void(__task*) noexcept;

    _CCCL_HIDE_FROM_ABI __task() = default;
    _CCCL_HOST_DEVICE_API explicit __task(__execute_fn_t* __execute_fn) noexcept
        : __execute_fn_(__execute_fn)
    {}

    _CCCL_HOST_DEVICE_API void __execute() noexcept
    {
      (*__execute_fn_)(this);
    }

    __execute_fn_t* __execute_fn_ = nullptr;
    __task* __next_               = nullptr;
  };

  template <class _Rcvr>
  struct _CCCL_TYPE_VISIBILITY_DEFAULT __opstate_t : __task
  {
    __atomic_intrusive_queue<&__task::__next_>* __queue_;
    _Rcvr __rcvr_;

    _CCCL_HOST_DEVICE_API static void __execute_impl(__task* __p) noexcept
    {
      static_assert(noexcept(get_stop_token(declval<env_of_t<_Rcvr>>()).stop_requested()));
      auto& __rcvr = static_cast<__opstate_t*>(__p)->__rcvr_;

      if (get_stop_token(get_env(__rcvr)).stop_requested())
      {
        set_stopped(static_cast<_Rcvr&&>(__rcvr));
      }
      else
      {
        set_value(static_cast<_Rcvr&&>(__rcvr));
      }
    }

    _CCCL_HOST_DEVICE_API constexpr explicit __opstate_t(
      __atomic_intrusive_queue<&__task::__next_>* __queue, _Rcvr __rcvr)
        : __task{&__execute_impl}
        , __queue_{__queue}
        , __rcvr_{static_cast<_Rcvr&&>(__rcvr)}
    {}

    _CCCL_HOST_DEVICE_API constexpr void start() noexcept
    {
      __queue_->push(this);
    }
  };

  // Returns true if any tasks were executed.
  _CCCL_HOST_DEVICE_API bool __execute_all() noexcept
  {
    // Dequeue all tasks at once. This returns an __intrusive_queue.
    auto __queue = __queue_.pop_all();

    // Execute all the tasks in the queue.
    auto __it = __queue.begin();
    if (__it == __queue.end())
    {
      return false; // No tasks to execute.
    }

    do
    {
      // Take care to increment the iterator before executing the task,
      // because __execute() may invalidate the current node.
      auto __prev = __it++;
      (*__prev)->__execute();
    } while (__it != __queue.end());

    __queue.clear();
    return true;
  }

  struct _CCCL_TYPE_VISIBILITY_DEFAULT __finish_task_t : __task
  {
    _CCCL_HOST_DEVICE_API __finish_task_t() noexcept
        : __task{&__execute_impl}
    {}

    _CCCL_HOST_DEVICE_API static void __execute_impl(__task* __p) noexcept
    {
      static_cast<__finish_task_t*>(__p)->__done_ = true;
    }

    bool __done_ = false;
  };

  bool __running_ = false; // only accessed by the thread that calls run()
  ::cuda::std::atomic<bool> __finishing_{false};
  __atomic_intrusive_queue<&__task::__next_> __queue_{};
  __finish_task_t __finish_task_{};
};

template <class _Env>
struct _CCCL_TYPE_VISIBILITY_DEFAULT basic_run_loop : __run_loop_base
{
private:
  struct _CCCL_TYPE_VISIBILITY_DEFAULT __attrs_t
  {
    [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto query(get_completion_scheduler_t<set_value_t>) const noexcept;
    [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto query(get_completion_scheduler_t<set_stopped_t>) const noexcept;

    [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto query(get_completion_domain_t<set_value_t>) const noexcept;
    [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto query(get_completion_domain_t<set_stopped_t>) const noexcept;

    [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto query(get_completion_behavior_t) const noexcept
    {
      return completion_behavior::asynchronous;
    }

    basic_run_loop* __loop_;
  };

public:
  _CCCL_HOST_DEVICE_API constexpr explicit basic_run_loop(_Env __env) noexcept
      : __env_{static_cast<_Env&&>(__env)}
  {}

  class _CCCL_TYPE_VISIBILITY_DEFAULT scheduler : __attrs_t
  {
  private:
    friend basic_run_loop;

    _CCCL_HOST_DEVICE_API constexpr explicit scheduler(basic_run_loop* __loop) noexcept
        : __attrs_t{__loop}
    {}

  public:
    using scheduler_concept = scheduler_t;

    struct _CCCL_TYPE_VISIBILITY_DEFAULT __sndr_t
    {
      using sender_concept = sender_t;

      template <class _Rcvr>
      [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto connect(_Rcvr __rcvr) const noexcept -> __opstate_t<_Rcvr>
      {
        return __opstate_t<_Rcvr>{&__loop_->__queue_, static_cast<_Rcvr&&>(__rcvr)};
      }

      template <class _Self>
      [[nodiscard]] _CCCL_HOST_DEVICE_API static _CCCL_CONSTEVAL auto get_completion_signatures() noexcept
      {
        return completion_signatures<set_value_t(), set_stopped_t()>{};
      }

      _CCCL_HOST_DEVICE_API constexpr auto get_env() const noexcept -> __attrs_t
      {
        return __attrs_t{__loop_};
      }

    private:
      friend scheduler;
      _CCCL_HOST_DEVICE_API constexpr explicit __sndr_t(basic_run_loop* __loop) noexcept
          : __loop_(__loop)
      {}

      basic_run_loop* __loop_;
    };

    [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto schedule() const noexcept -> __sndr_t
    {
      return __sndr_t{this->__loop_};
    }

    using __attrs_t::query;

    [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto query(get_forward_progress_guarantee_t) const noexcept
      -> forward_progress_guarantee
    {
      return forward_progress_guarantee::parallel;
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
    operator==(const scheduler& __a, const scheduler& __b) noexcept
    {
      return __a.__loop_ == __b.__loop_;
    }

    [[nodiscard]] _CCCL_HOST_DEVICE_API friend constexpr bool
    operator!=(const scheduler& __a, const scheduler& __b) noexcept
    {
      return __a.__loop_ != __b.__loop_;
    }
  };

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto get_scheduler() noexcept -> scheduler
  {
    return scheduler{this};
  }

  [[nodiscard]] _CCCL_HOST_DEVICE_API constexpr auto get_env() const noexcept -> const _Env&
  {
    return __env_;
  }

private:
  /*_CCCL_NO_UNIQUE_ADDRESS*/ _Env __env_;
};

// A run_loop with an empty environment. This is a struct instead of a type alias to give
// it a simpler type name that is easier to read in diagnostics.
struct _CCCL_TYPE_VISIBILITY_DEFAULT run_loop : basic_run_loop<env<>>
{
  _CCCL_HIDE_FROM_ABI constexpr run_loop() noexcept
      : basic_run_loop<env<>>{env{}}
  {}
};

template <class _Env>
_CCCL_HOST_DEVICE_API constexpr auto
basic_run_loop<_Env>::__attrs_t::query(get_completion_scheduler_t<set_value_t>) const noexcept
{
  if constexpr (__callable<get_scheduler_t, _Env&>)
  {
    return execution::get_scheduler(__loop_->__env_);
  }
  else
  {
    return scheduler{__loop_};
  }
}

template <class _Env>
_CCCL_HOST_DEVICE_API constexpr auto
basic_run_loop<_Env>::__attrs_t::query(get_completion_scheduler_t<set_stopped_t>) const noexcept
{
  return query(get_completion_scheduler<set_value_t>);
}

template <class _Env>
_CCCL_HOST_DEVICE_API constexpr auto
basic_run_loop<_Env>::__attrs_t::query(get_completion_domain_t<set_value_t>) const noexcept
{
  if constexpr (__callable<get_domain_t, _Env&>)
  {
    return __call_result_t<get_domain_t, _Env&>();
  }
  else
  {
    return default_domain{};
  }
}

template <class _Env>
_CCCL_HOST_DEVICE_API constexpr auto
basic_run_loop<_Env>::__attrs_t::query(get_completion_domain_t<set_stopped_t>) const noexcept
{
  return query(get_completion_domain<set_value_t>);
}
} // namespace cuda::experimental::execution

#include <cuda/experimental/__execution/epilogue.cuh>

#endif // __CUDAX_EXECUTION_RUN_LOOP
