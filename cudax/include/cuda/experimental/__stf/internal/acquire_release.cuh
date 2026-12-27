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
 * @brief Enforce dependencies before and after task submission to implement
 *        the STF model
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
#include <cuda/std/__exception/exception_macros.h>
#include <cuda/std/__exception/throw_error.h>
#include <cuda/std/__host_stdlib/new>
#include <cuda/std/cassert>

#include <cuda/experimental/__places/places.cuh>
#include <cuda/experimental/__stf/internal/async_prereq.cuh>
#include <cuda/experimental/__stf/internal/backend_ctx.cuh>
#include <cuda/experimental/__stf/internal/constants.cuh>
#include <cuda/experimental/__stf/internal/dot.cuh>
#include <cuda/experimental/__stf/internal/exec_affinity.cuh>
#include <cuda/experimental/__stf/internal/instance_id.cuh>
#include <cuda/experimental/__stf/internal/logical_data.cuh>
#include <cuda/experimental/__stf/internal/stf_places_into_stf_core.cuh>
#include <cuda/experimental/__stf/internal/task.cuh>
#include <cuda/experimental/__stf/utility/core.cuh>
#include <cuda/experimental/__stf/utility/cuda_safe_call.cuh>
#include <cuda/experimental/__stf/utility/exception_policy.cuh>
#include <cuda/experimental/__stf/utility/unittest.cuh>

#include <algorithm>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace cuda::experimental::stf
{
_CCCL_HOST_API inline void task::resolve_place()
{
  // A task can override its data affinity independently of the execution place.
  // Skip the cast for host and device places, including an already resolved launch.
  auto& place = get_exec_place();
  if (place.is_device() || place.is_host())
  {
    return;
  }
  if (const auto* selector = dynamic_cast<const exec_place_deferred::deferred_impl*>(place.get_impl().get()))
  {
    EXPECT(get_task_phase() == phase::setup);
    reserved::ensure_task_deps_initialized(get_task_deps());
    auto chosen = selector->resolve(*this);
    // Never chase a chain of selectors, including a selector nested inside a grid.
    auto check = [](const exec_place& p) {
      if (!p.get_impl() || dynamic_cast<const exec_place_deferred::deferred_impl*>(p.get_impl().get()))
      {
        _CCCL_THROW_STD(invalid_argument, "a deferred execution place must return a concrete place");
      }
    };
    check(chosen);
    if (chosen.size() > 1)
    {
      for (size_t i = 0; i < chosen.size(); ++i)
      {
        check(chosen.get_place(i));
      }
    }
    if (get_affine_data_place().is_invalid())
    {
      set_affine_data_place(chosen.affine_data_place());
    }
    place = mv(chosen);
  }
}

/**
 * @brief Acquires necessary resources and dependencies for a task to run.
 *
 * This function prepares a task for execution by setting up its execution context,
 * sorting its dependencies to avoid deadlocks, and ensuring all necessary data
 * dependencies are fulfilled. It handles both small and large tasks by checking
 * the task size and adjusting its behavior accordingly. Dependencies are processed
 * to mark data usage, allocate necessary resources, and update data instances for
 * task execution. This function also handles the task's transition from the setup
 * phase to the running phase.
 *
 * @param ctx The backend context in which the task is executed. This context contains
 *            the execution stack and other execution-related information.
 * @return An event_list containing all the input events and any additional events
 *         generated during the acquisition of dependencies. This list represents the
 *         prerequisites for the task to start execution.
 *
 * @note The task must be in the setup phase with its execution place resolved.
 * @note Dependencies are sorted by logical data addresses to prevent deadlocks.
 * @note For tasks with multiple dependencies on the same logical data, only one
 *       instance of the data is used, and its access mode is determined by combining
 *       the access modes of all dependencies on that data.
 */
inline event_list task::acquire(backend_ctx_untyped& ctx)
{
  EXPECT(get_task_phase() == task::phase::setup);

  const auto eplace = get_exec_place();
  // If there are any extra dependencies to fulfill
  auto result = get_input_events();

  auto& task_deps = pimpl->deps;

  // Validate every dependency before the task touches any of them: a rejected task leaves no
  // activated place and no reference count behind, so the caller can still use the context.
  reserved::ensure_task_deps_initialized(task_deps);
  for (const auto& dep : task_deps)
  {
    logical_data_untyped d = dep.get_data();
    const access_mode mode = dep.get_access_mode();

    // Frozen data can only be accessed read-only, and only if it was frozen read-only: anything
    // else would modify data possibly being used outside the task.
    auto [frozen, frozen_mode] = d.is_frozen();
    if (frozen && !(frozen_mode == access_mode::read && mode == access_mode::read))
    {
      _CCCL_THROW(
        ::std::logic_error,
        ::std::string("illegal access on frozen logical data '")
          .append(d.get_symbol())
          .append("': frozen with mode ")
          .append(access_mode_string(frozen_mode))
          .append(", requested ")
          .append(access_mode_string(mode)));
    }

    // The logical data and the task must belong to the same context (compared by the addresses
    // of their context states).
    if (ctx != d.get_ctx())
    {
      _CCCL_THROW(
        ::std::invalid_argument,
        ::std::string("logical data '").append(d.get_symbol()).append("' does not belong to the context of the task"));
    }
  }

  // The task is counted once it is admitted: a rejected task never reaches release(), where the
  // matching finished-task count is kept.
  ctx.increment_task_count();

  // Automatically set the appropriate context (device, SM affinity, ...)
  pimpl->saved_place_ctx = exec_place_scope(eplace);

  for (auto index : each(task_deps.size()))
  {
    // Save index before reordering
    task_deps[index].dependency_index = static_cast<int>(index);
    // Mark up data to avoid them being reclaimed while they are going to be used anyway
    task_deps[index].get_data().add_ref();
  }

  // Sort deps by logical data addresses to avoid deadlocks when multiple
  // threads are going to acquire the mutexes associated to the different
  // logical data
  ::std::sort(task_deps.begin(), task_deps.end());

  // Process all dependencies one by one
  for (auto it = task_deps.begin(); it != task_deps.end(); ++it)
  {
    logical_data_untyped d = it->get_data();
    access_mode mode       = it->get_access_mode();

    // We possibly "merge" multiple dependencies. If they have different modes, those are combined.
    // Since logical data are ordered by addresses, "mergeable" deps will be
    // stored contiguously, so we can stop as soon as there is another
    // dependency
    const auto group_first = it;
    for (auto next = ::std::next(it); next != task_deps.end() && *it == *next; ++it, ++next)
    {
      mode |= next->get_access_mode();
      it->skipped = true;
    }

    // Merging picks one surviving dependency per logical data, so a
    // replicated dep in the group only takes effect if it survives, and the
    // MERGED mode governs the fetch. A group that mixes a replicated place
    // with a write-capable mode (one replica would be fetched writable,
    // leaving the others stale) or with a different place (the surviving
    // place would silently win) is rejected outright.
    for (auto g = group_first;; ++g)
    {
      const data_place& gdp = g->get_dplace();
      if (!gdp.is_invalid() && gdp.is_replicated())
      {
        if (mode != access_mode::read)
        {
          _CCCL_THROW(
            ::std::invalid_argument,
            "replicated data places only support read access (another dependency on the same logical data upgrades "
            "the merged access mode)");
        }
        if (!(it->get_dplace() == gdp))
        {
          _CCCL_THROW_STD(invalid_argument,
                          "conflicting data places for merged dependencies on the same logical data (one "
                          "of them is replicated)");
        }
      }
      if (g == it)
      {
        break;
      }
    }

    /* Get of this dependency which is not skipped, and save it in a vector. We also save the equivalent merged
     * mode. */
    size_t d_index = it - task_deps.begin();
    pimpl->unskipped_indexes.push_back(::std::make_pair(d_index, mode));

    /* Make sure the logical data is locked until the task is released */
    d.get_mutex().lock();

    // The affine data place is set at the task level, it can be inherited
    // from the execution place, or be some composite data place set up in
    // a parallel_for construct, for example
    data_place dplace = it->get_dplace().is_affine() ? get_affine_data_place() : it->get_dplace();

    // A deferred replicated place binds to THIS task's execution place: one
    // replica per grid member, or plain affine on a scalar place. The
    // materialized place is written back into the dep so release and grid
    // dispatch see a concrete place.
    if (dplace.is_replicated() && ::cuda::experimental::places::replicated_is_deferred(dplace))
    {
      dplace = (eplace.size() > 1) ? data_place::replicated(eplace) : eplace.affine_data_place();
      it->set_dplace(dplace);
    }

    if (dplace.instance_count() > 1)
    {
      // A dependency at a replicated place resolves to one ORDINARY data
      // instance per member place, each allocated and made valid by the
      // unchanged per-instance path below. The dep records the first
      // member's instance; grid dispatch resolves the other shards per
      // sub-task. Read-only and place-consistency across merged deps were
      // validated by the group check above.
      _CCCL_ASSERT(mode == access_mode::read, "replicated fetches are read-only");
      // Members with equal data places resolve to the same instance
      // (find_instance_id is keyed by place): fetch each distinct instance
      // exactly once.
      ::std::vector<instance_id_t> processed;
      processed.reserve(dplace.instance_count());
      for (size_t r = 0; r < dplace.instance_count(); r++)
      {
        const data_place member = dplace.member(r);
        const instance_id_t im  = d.find_instance_id(member);
        if (r == 0)
        {
          it->set_instance_id(im);
        }
        if (::std::find(processed.begin(), processed.end(), im) == processed.end())
        {
          processed.push_back(im);
          reserved::fetch_data(ctx, d, im, *this, mode, eplace, member, result);
        }
      }
      continue;
    }

    const instance_id_t instance_id =
      mode == access_mode::relaxed ? d.find_unused_instance_id(dplace) : d.find_instance_id(dplace);

    if (mode == access_mode::relaxed)
    {
      d.get_data_instance(instance_id).set_redux_op(it->get_redux_op());
    }

    // We will need to remind this when we need to access that
    // piece of data, or when we release it to manipulate the
    // proper instance.
    it->set_instance_id(instance_id);

    // This enforces dependencies with previous tasks, and ensures the data
    // instances can be used (there can be extra prereqs for an instance to
    // ensure it's properly allocated for example, or if there is a pending
    // copy from that instance to another, so we need to keep track of both
    // task dependencies (STF) and these instance-specific dependencies.
    reserved::fetch_data(ctx, d, instance_id, *this, mode, eplace, dplace, result);
  }

  // A task that ends up with no actual runtime prerequisite chained back from
  // previous tasks must instead depend on the context's entry point. This
  // covers two situations that need the same treatment:
  //   * tasks whose only deps are write-mode (no input dep at all), and
  //   * tasks reading from logical data that have no previous writer in this
  //     context yet -- e.g. an in-capture ``token().read()`` of a token that
  //     has not been ``.write()``-n by any task in this context. In that case
  //     ``enforce_stf_deps_before`` returns an empty event list because there
  //     is no prior writer/reader to chain back to, and ``fetch_data`` adds
  //     no allocation/MSI prereqs for void-interface (token) data.
  //
  // Both cases are observable as ``result`` still being empty after the
  // dependency loop above. Merging the context's start events here is the
  // only thing tying the task back to the context's entry point.
  //
  // This is required for correctness when the context's user stream is
  // participating in a CUDA graph capture: the pool stream picked for the
  // task would otherwise never issue the ``cudaStreamWaitEvent`` that forks
  // it into the capture, and subsequent waits from the (captured) user
  // stream onto events recorded on that (uncaptured) pool stream would fail
  // with ``cudaErrorStreamCaptureIsolation``.
  if (result.size() == 0 && ctx.has_start_events())
  {
    result.merge(ctx.get_start_events());
  }

  // @@@@ TODO@@@@ explain this algorithm, and why we need to go in reversed
  // order because we skipped equivalent dependencies that were stored
  // contiguously after sorting.
  instance_id_t previous_instance_id = instance_id_t::invalid;
  for (auto it : each(task_deps.rbegin(), task_deps.rend()))
  {
    if (!it->skipped)
    {
      previous_instance_id = it->get_instance_id();
    }
    else
    {
      assert(previous_instance_id != instance_id_t::invalid);
      // @@@@ TODO @@@@ make a unit test to make sure we have the same instance id for different acquired_data
      // ? fprintf(stderr, "SETTING SKIPPED INSTANCE ID ... %d\n", previous_instance_id);
      it->set_instance_id(previous_instance_id);
    }
  }

  for (const auto& e : task_deps)
  {
    logical_data_untyped d = e.get_data();

    if (e.get_access_mode() == access_mode::relaxed)
    {
      // Save the last task accessing the instance in with a relaxed coherency mode
      d.get_data_instance(e.get_instance_id()).set_last_task_relaxed(*this);
    }

    // Remove temporary reference
    d.remove_ref();
  }

  auto& dot = *ctx.get_dot();
  if (dot.is_tracing())
  {
    // Declare that the node identified by unique_id depends on these prereqs
    result.dot_declare_prereqs(dot, get_unique_id(), reserved::edge_type::prereqs);
  }

  // We consider the setup phase is over
  pimpl->phase = task::phase::running;

  return result;
}

/**
 * @brief Releases resources associated with a task and transitions it to the finished phase.
 *
 * This function releases a task after it has completed its execution. It merges the
 * list of prerequisites (events) that are marked as done, updates the dependencies for
 * the task's logical data, resets the execution context to its original configuration,
 * and marks the task as finished.
 *
 * After calling this function, the task is considered "over" and is transitioned
 * from the `running` phase to the `finished` phase. All associated resources are unlocked.
 *
 * @param ctx The context of the backend, which manages the execution environment.
 * @param done_prereqs A list of events that must be marked as complete before the task can be released.
 *
 * @pre The task must be in the `running` phase.
 * @pre The task's list of prerequisites (dependencies) must be empty at the time of calling.
 *
 * The function performs the following actions:
 * - Merges the provided list of `done_prereqs` into the task's list of prerequisites.
 * - Updates logical data dependencies based on the access mode (read or write).
 * - Ensures proper synchronization by setting reader/writer prerequisites on the logical data.
 * - Updates internal structures to reflect that the task has become a new "leaf task."
 * - Resets the execution context (device, SM affinity, etc.) to its previous state.
 * - Unlocks mutexes for the logical data that were locked during task execution.
 * - Releases any references to logical data, preventing potential memory leaks.
 *
 * The function also interacts with tracing and debugging tools, marking
 * the task's completion and declaring the task as a prerequisite for future tasks in the trace.
 *
 * @note After calling this function, the task is no longer in the `running` phase
 * and cannot be modified.
 *
 * @warning The task must have completed all its work before calling this function.
 * Failure to follow the task's lifecycle correctly may lead to undefined behavior.
 */
inline void task::release(backend_ctx_untyped& ctx, event_list& done_prereqs) noexcept
{
  // After release(), the task is over
  assert(get_task_phase() == task::phase::running);
  assert(get_done_prereqs().size() == 0);

  auto& task_deps = pimpl->deps;

  // Everything from here to leaves.add() below updates shared dependency state. Aborting on
  // failure is the standing ruling -- and it is also what keeps this function safe, since a
  // throw partway through would leave the dependency graph half updated AND every logical-data
  // mutex still locked (they are taken in acquire() and released in the loop below), which
  // deadlocks the next task touching that data.
  //
  // Two failure kinds are anticipated, and the policy names both rather than absorbing
  // everything. Allocation failures come from the event-list merges, the prereq containers and
  // the dot tracing structures. CUDA failures come from add_write_prereq -> event_list::optimize
  // -> factorize, which in the graph backend adds an empty node through cuda_try; the stream
  // backend's factorize is pure computation, so this arm only fires for graph contexts.
  //
  // if_monomorphic for bad_alloc on purpose: std::bad_array_new_length derives from it but means
  // a size computation went wrong, not that memory ran out, and should not be quietly treated
  // as memory pressure. Anything else we did not anticipate escapes into terminate rather than
  // being silently absorbed here.
  (sump::if_monomorphic<::std::bad_alloc>(sump::abort) | sump::if_isa<cuda_exception>(sump::abort))->*[&] {
    // We copy the list of prereqs into the task
    merge_event_list(done_prereqs);

    // Get the indices of logical data which were not skipped (redundant
    // dependencies are merged).
    for (auto& [ind, mode] : pimpl->unskipped_indexes)
    {
      auto& e                = task_deps[ind];
      logical_data_untyped d = e.get_data();

      auto&& data_instance = d.get_data_instance(e.get_instance_id());

      if (mode == access_mode::read)
      {
        // If we have a read-only task, we only need to make sure that write accesses waits for this task
        data_instance.add_write_prereq(ctx, done_prereqs);

        // A dep at a replicated place read one instance PER member place:
        // protect the others the same way (writes elsewhere must wait)
        const data_place& rel_dplace = e.get_dplace().is_affine() ? get_affine_data_place() : e.get_dplace();
        if (rel_dplace.instance_count() > 1)
        {
          ::std::vector<instance_id_t> protected_ids{e.get_instance_id()};
          protected_ids.reserve(rel_dplace.instance_count());
          for (size_t r = 1; r < rel_dplace.instance_count(); r++)
          {
            const instance_id_t im = d.find_instance_id(rel_dplace.member(r));
            if (::std::find(protected_ids.begin(), protected_ids.end(), im) == protected_ids.end())
            {
              protected_ids.push_back(im);
              d.get_data_instance(im).add_write_prereq(ctx, done_prereqs);
            }
          }
        }
      }
      else
      {
        data_instance.set_read_prereq(done_prereqs);
        data_instance.clear_write_prereq();
      }

      // Update last reader/writer tasks
      reserved::enforce_stf_deps_after(ctx, d, *this, mode);
    }

    // Automatically reset the context to its original configuration (device, SM affinity, ...)
    pimpl->saved_place_ctx = exec_place_scope();

    auto& dot = *ctx.get_dot();
    if (dot.is_tracing())
    {
      // These prereqs depend on the task identified by unique_id
      auto& done_prereqs_ = get_done_prereqs();
      done_prereqs_.dot_declare_prereqs_from(dot, get_unique_id(), reserved::edge_type::prereqs);
    }

    // This task becomes a new "leaf task" until another task depends on it
    ctx.get_state().leaves.add(*this);
  };

  // From here on nothing throws: the phase flip, the unlocks (shared_ptr copies plus a noexcept
  // unlock) and the resets are all allocation-free.
  pimpl->phase = task::phase::finished;

  /* We unlock the mutex which were locked. We only locked each logical data
   * once, so merged dependencies are ignored and we loop over unskipped indices.
   */
  for (auto& [ind, _] : pimpl->unskipped_indexes)
  {
    logical_data_untyped d = task_deps[ind].get_data();
    d.get_mutex().unlock();
  }

  // Doing this shunts a circular dependency that would otherwise leak logical_data objects.
  // Note that we do this for all dependencies, including redundant ones.
  for (auto& dep : task_deps)
  {
    dep.reset_logical_data();
  }

#ifndef NDEBUG
  ctx.increment_finished_task_count();
#endif
}
} // namespace cuda::experimental::stf
