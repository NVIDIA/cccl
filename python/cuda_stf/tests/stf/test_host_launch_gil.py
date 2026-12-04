# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. ALL RIGHTS RESERVED.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""
host_launch callbacks and the GIL.

CUDA runs a host_launch callback on a thread of its own, and a Python callback
needs the GIL there. A CUDA call can wait for a running host function (stream
creation does once enough streams are alive in the process), so a binding
call that enters CUDA while it holds the GIL deadlocks against a callback that
is waiting for the GIL.

Once host_launch is submitted without the GIL, several Python threads can be
inside the submission of one context at the same time, which the GIL used to
prevent. The last test covers that: threads that submit host_launch on one
context and one shared logical data must not wait for each other forever.

Each case runs in a child process: a regression is a deadlock, which must fail
the test instead of hanging the session, and the number of streams alive in
the process must not depend on the tests that ran before.
"""

import multiprocessing as mp

import numpy as np
import pytest

# Skip if the compiled CUDASTF bindings are unavailable (e.g. Windows wheels).
pytest.importorskip("cuda.stf._experimental._stf_bindings")
import cuda.stf._experimental as stf  # noqa: E402

# A stream context creates up to 4 streams; 20 live contexts are 80 streams,
# more than one period (64) of the stream creations that wait for a running
# host function.
_NUM_CONTEXTS = 20
_NUM_CALLBACKS = 5
_TIMEOUT_S = 120


def _host_launch_worker(context_type, follow_up):
    """Child-process body: many live contexts, each with queued callbacks."""
    import faulthandler  # noqa: PLC0415

    # Show where the child is stuck before the parent gives up on it.
    faulthandler.dump_traceback_later(_TIMEOUT_S / 2)

    def record(x, step, res):
        res[step] = float(x.sum())

    live = []
    for _ in range(_NUM_CONTEXTS):
        ctx = getattr(stf, context_type)()
        lX = ctx.logical_data(np.ones(32, dtype=np.float64))
        results = {}
        for i in range(_NUM_CALLBACKS):
            # The callback of this host_launch is likely still waiting for the
            # GIL when the next call enters CUDA.
            ctx.host_launch(lX.read(), fn=record, args=[i, results])
            if follow_up == "task":
                with ctx.task(lX.read()):
                    pass
        live.append((ctx, lX, results))

    for ctx, lX, results in live:
        ctx.finalize()
        assert results == {i: 32.0 for i in range(_NUM_CALLBACKS)}


@pytest.mark.parametrize("follow_up", ["host_launch", "task"])
@pytest.mark.parametrize("context_type", ["context", "stackable_context"])
def test_host_launch_does_not_deadlock_on_the_gil(context_type, follow_up):
    """Calls that follow a host_launch must not hold the GIL inside CUDA."""
    proc = mp.get_context("spawn").Process(
        target=_host_launch_worker, args=(context_type, follow_up)
    )
    proc.start()
    proc.join(timeout=_TIMEOUT_S)
    if proc.is_alive():
        proc.kill()
        proc.join()
        pytest.fail(
            f"{context_type}: a call after host_launch did not return within "
            f"{_TIMEOUT_S} s (deadlock between the GIL and a CUDA call that "
            "waits for the host_launch callback)"
        )
    assert proc.exitcode == 0, f"worker failed with exit code {proc.exitcode}"


_NUM_THREADS = 4
_NUM_STEPS = 15


def _shared_data_worker(use_graph):
    """Child-process body: threads submit to one context, one shared data."""
    import faulthandler  # noqa: PLC0415
    import threading  # noqa: PLC0415

    # Show where the child is stuck before the parent gives up on it.
    faulthandler.dump_traceback_later(_TIMEOUT_S / 2)

    ctx = stf.context(use_graph=use_graph)
    shared = ctx.logical_data(np.ones(16, dtype=np.float64))
    own = [
        ctx.logical_data(np.zeros(16, dtype=np.float64)) for _ in range(_NUM_THREADS)
    ]
    counts = [[0] for _ in range(_NUM_THREADS)]
    errors = []
    barrier = threading.Barrier(_NUM_THREADS)

    def bump(x, s, count):
        count[0] += int(s.sum()) // 16

    def submit(k):
        try:
            barrier.wait(_TIMEOUT_S / 4)
            for _ in range(_NUM_STEPS):
                # Every thread reads `shared`: a task keeps its logical data
                # locked from its start to its end.
                ctx.host_launch(own[k].rw(), shared.read(), fn=bump, args=[counts[k]])
        except BaseException as exc:
            errors.append(repr(exc))

    threads = [threading.Thread(target=submit, args=(k,)) for k in range(_NUM_THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ctx.finalize()

    assert not errors, errors
    assert counts == [[_NUM_STEPS]] * _NUM_THREADS


@pytest.mark.parametrize("use_graph", [False, True], ids=["stream", "graph"])
def test_host_launch_from_threads_on_shared_data(use_graph):
    """Threads submitting host_launch to one context must not deadlock."""
    proc = mp.get_context("spawn").Process(
        target=_shared_data_worker, args=(use_graph,)
    )
    proc.start()
    proc.join(timeout=_TIMEOUT_S)
    if proc.is_alive():
        proc.kill()
        proc.join()
        pytest.fail(
            f"use_graph={use_graph}: {_NUM_THREADS} threads did not submit "
            f"their host_launch within {_TIMEOUT_S} s (deadlock between "
            "threads that submit to one context and share a logical data)"
        )
    assert proc.exitcode == 0, f"worker failed with exit code {proc.exitcode}"
