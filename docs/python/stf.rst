.. _cccl-python-stf:

``cuda.stf._experimental``: Sequential Task Flow
================================================

The ``cuda.stf._experimental`` module provides a Python binding to the **Sequential
Task Flow (STF)** model for CUDA: you define logical data and submit tasks that read
or write that data; STF infers dependencies and orchestrates execution and data
movement. For the full description of the model, see the
:ref:`C++ CUDASTF documentation <stf>`.

Install the module with ``pip install cuda-stf[cu13]`` (or ``[cu12]``). Install
``cuda-cccl`` as well when using ``cuda.compute`` or compiling external C++ code
that needs the libcudacxx, CUB, or Thrust headers.

The module is exposed under the ``_experimental`` subpackage because the Python
API is still evolving and may change without notice. CUDASTF is currently Linux-only.

Example
-------

The following example registers three arrays as logical data and submits four GPU tasks
that scale and combine them. Each task only declares how it accesses its data
(``read()``, ``write()``, ``rw()``); from those annotations STF infers the dependency
graph, orders the tasks accordingly without any explicit synchronization, moves the data
to and from the device, and copies the results back into ``X``, ``Y``, and ``Z`` when the
context is finalized. ``scale`` and ``axpy`` are ordinary Numba CUDA kernels;
``t.stream_ptr()`` and ``numba_arguments(t)`` (described in *Tasks and interop* below)
bridge each task to its kernel launch.

.. literalinclude:: ../../python/cuda_stf/tests/stf/interop/test_numba.py
   :language: python
   :pyobject: axpy_chain_example
   :caption: Real tasks with dependencies inferred from data accesses. `View complete source on GitHub <https://github.com/NVIDIA/cccl/blob/main/python/cuda_stf/tests/stf/interop/test_numba.py>`__

Context and logical data
-------------------------

Create a **context** with ``context()`` (optionally ``use_graph=True`` for CUDA graph
execution). All logical data and tasks belong to one context.

When you are done submitting tasks, call ``finalize()`` to run the graph and
synchronize. A context does **not** finalize automatically when it is garbage
collected: it abandons its STF/CUDA resources and emits a ``ResourceWarning`` instead.
Always finalize explicitly, or -- preferably -- use the context as a context manager,
which finalizes on exit::

    with stf.context() as ctx:
        lX = ctx.logical_data(X)
        with ctx.task(lX.rw()) as t:
            ...
    # ctx.finalize() runs automatically here

For a default context, ``finalize()`` blocks until all work completes, matching the
C++ ``ctx.finalize()`` contract. If you create a context bound to a caller-owned CUDA
stream (``context(stream=my_stream)``), ``finalize()`` is **asynchronous**: it returns
without synchronizing your stream, exactly like the C/C++ API, and you are responsible
for synchronizing that stream before relying on results or reusing the resources.

Host callbacks scheduled with ``host_launch()`` run on a CUDA host thread and cannot
raise directly into your code. Any exception they raise is captured and re-raised by
the next blocking ``wait()`` or blocking ``finalize()``. For caller-stream contexts
(whose ``finalize()`` is asynchronous and therefore cannot observe a callback that has
not run yet), call ``ctx.check_errors()`` after synchronizing your stream to surface a
captured callback exception.

**Logical data** represents a buffer that tasks access. Create it from existing
buffers or allocate new ones:

* ``logical_data(buf, ...)`` -- from a NumPy array or any object implementing the
  **CUDA Array Interface** (CuPy, PyTorch, Numba device arrays) or the Python buffer
  protocol. The **registration placement** defaults to ``data_place.host()``; pass a
  :ref:`data_place <stf-data-place>` (e.g. ``data_place.device(0)``) for data that
  already lives on a device. The source must be C-contiguous, and a read-only source
  (a const CUDA Array Interface export or a non-writable buffer) may only be used with
  ``read()`` -- requesting ``write()``/``rw()`` on it raises ``ValueError``. The Python
  object backing the buffer is retained for the lifetime of the logical data, so do not
  resize or free it while the logical data is in use.
* ``logical_data_empty(shape, dtype, ...)`` -- uninitialized allocation.
* ``logical_data_full(shape, fill_value, ...)`` -- allocated and filled with a constant
  (like ``numpy.full()``). Any 1/2/4/8-byte element type is supported with no optional
  third-party dependency.
* ``logical_data_zeros(...)`` / ``logical_data_ones(...)`` -- convenience wrappers.

Pass each logical data into a task with an access mode: ``read()``, ``write()``,
or ``rw()``. Example: ``ctx.task(lX.read(), lY.rw())``. Unlike the registration
placement, the **dependency placement** defaults to ``data_place.affine()`` (the
runtime places the working instance near the task's execution place); override it
per dependency, e.g. ``lZ.rw(data_place.device(1))``.

CUDA Array Interface views obtained inside a task (``t.get_arg_cai()`` / ``t.args_cai()``)
are valid **only while the task is active** (until ``stf_task_end()`` / the end of the
``with ctx.task(...)`` block). The views advertise **no stream** (the CUDA Array
Interface ``stream`` is ``None``). This is intentional: inside a task you must launch
your own work on the task stream(s) -- ``stream_ptr()`` for a scalar task, or
``get_stream_at_index()`` / ``get_stream_ptrs()`` for a grid -- and STF has already
ordered those streams behind the data's producers, so no extra synchronization is
required. Advertising a concrete stream would instead trigger a host-side synchronize
in consumers such as Numba (illegal during graph capture) for no benefit. The same
rule makes the grid case correct with a single view: STF enforces the per-place
dependencies, and each place's work runs on its own place stream.

Tasks and interop
-----------------

Use ``with ctx.task(...) as t:`` to get a task handle. Inside the block:

* **Stream** -- ``t.stream_ptr()`` returns a ``CudaStream`` object for the task's CUDA
  stream. It implements the ``__cuda_stream__`` protocol (and also behaves like an
  integer raw pointer), so you can pass it straight to ``cuda.compute`` algorithms or
  wrap it for your framework (e.g. ``numba.cuda.external_stream(t.stream_ptr())`` or
  ``torch.cuda.ExternalStream(t.stream_ptr())``).
* **Buffer views** -- ``t.get_arg_cai(index)`` and ``t.args_cai()`` return object(s)
  that implement the **CUDA Array Interface**, so you can pass them to Numba
  (``cuda.from_cuda_array_interface(...)``), PyTorch (``torch.as_tensor(...)``), or
  CuPy (``cp.asarray(...)``).
* **Host callbacks** -- ``ctx.host_launch(...)`` schedules a Python callback with
  dependency tracking; the dependencies are unpacked as NumPy arrays and passed to the
  callback (e.g. ``ctx.host_launch(lX.read(), fn=lambda x: print(x.sum()))``).

For kernels that should become native CUDA graph nodes (instead of being captured from
a stream), use ``ctx.cuda_kernel(...)``. It accepts the same dependency and
``exec_place`` arguments as ``ctx.task(...)``, and the resulting object exposes a
``launch()`` method that describes the kernel to STF directly. The following excerpt
launches a precompiled AXPY ``kernel`` (see ``tests/stf/test_cuda_kernel.py`` for the
complete program)::

    with ctx.cuda_kernel(lX.read(), lY.rw(), symbol="axpy") as k:
        dX, dY = k.get_arg(0), k.get_arg(1)
        k.launch(kernel, grid=(4,), block=(256,),
                 args=[ctypes.c_int(N), ctypes.c_double(alpha), dX, dY])

Device memory interchange: CAI and DLPack
-----------------------------------------

``DeviceArray`` (memory allocated through a ``data_place``, including
composite localized places) implements **both** interchange protocols; they
are complementary and a consumer picks the semantics by construction:

* **CUDA Array Interface** (``__cuda_array_interface__``) *describes* the
  memory and transfers **no ownership** -- the array must outlive every
  borrowed view. It is the zero-copy path for task arguments, Numba,
  ``cuda.compute``, and ``torch.as_tensor``. Structured dtypes are only
  representable here.
* **DLPack** (``__dlpack__`` / ``__dlpack_device__``) *carries ownership*:
  the exported capsule keeps the array alive and the consumer's deleter
  releases it, so ``torch.from_dlpack(arr)`` yields a tensor whose storage
  lifetime owns the allocation. Deallocation remains with the
  ``DeviceArray`` finalizer -- one deallocation point regardless of how many
  protocols exported the buffer. The protocol stream handshake orders the
  consumer's stream after the allocation stream with an event wait (nothing
  blocks on the host).

Interop adapters
----------------

On top of the raw CUDA Array Interface, ``cuda.stf._experimental`` ships small,
**opt-in** adapters for Numba, PyTorch and Warp under ``cuda.stf._experimental.interop``.
Importing ``cuda.stf._experimental`` does **not** import Numba, PyTorch or Warp; the optional
runtime is imported lazily inside each adapter, and a missing dependency raises a clear
``ImportError`` at first use. You import only the adapter you need.

**PyTorch** (``cuda.stf._experimental.interop.pytorch``) -- ``pytorch_task`` opens a
task, makes the task's CUDA stream the current PyTorch stream for the duration of the
block, and yields the task arguments as ``torch.Tensor`` views. The following excerpt
stores ``2 * lX`` into ``lY`` (see ``tests/stf/interop/test_pytorch.py`` for the
complete program)::

    from cuda.stf._experimental.interop.pytorch import pytorch_task

    with pytorch_task(ctx, lX.read(), lY.rw()) as (x_tensor, y_tensor):
        y_tensor[:] = x_tensor * 2

``tensor_arg(task, index)`` and ``tensor_arguments(task)`` convert one or all
task arguments to tensors if you manage the task block yourself.

**Warp** (``cuda.stf._experimental.interop.warp``) -- Warp work enters a task graph as
ordinary cuda.stf: tasks, scopes, and tokens or logical data for the order between
tasks. ``warp_task(*deps)`` opens a task of the current context (``warp_task(ctx, *deps)``
names the context), makes the task's CUDA stream the current Warp stream
(``wp.ScopedStream``) for the block, and yields ``(stream, arrays)`` where ``arrays``
are ``wp.array`` views of the logical-data arguments (``dtypes=`` gives one Warp type
per argument where the scalar type of the data is not the one wanted).
``scope(ctx, launchable=...)`` is ``ctx.graph_scope()`` /
``ctx.launchable_graph_scope()``: a flat context for the code inside, one node for its
parent, ordered by the ``reads`` / ``writes`` it is given. When Warp owns the arrays
there is no logical data to declare and tokens carry the order: ``token()``, and
``scope_token()``, a token of the current scope that is created the first time it is
asked for and stays the same until the scope closes. Inside a scope every Warp launch
belongs to a task: plain Warp code outside one is a **record-time error** (Warp's
current stream is then a poison stream whose handle raises on work submission)::

    from cuda.stf._experimental.interop.warp import scope, scope_token, warp_task

    with scope(ctx, launchable=True) as graph:      # the code that records
        s = scope_token()
        with warp_task(s.rw(), symbol="collide"):
            example.collide()
        solver.step(state_in, state_out)            # records its own tasks, see below
        for _ in range(frames):
            graph.launch()

    # inside the solver: the sequence of the step, and two tasks that may overlap
    s = scope_token()
    with warp_task(s.rw()): prepare()
    with warp_task(s.read(), symbol="solve-a"): ...
    with warp_task(s.read(), symbol="solve-b"): ...
    with warp_task(s.rw()): update()                # waits for both

A library uses the adapter in one of two ways. Code **ordered by tokens** is
transparent: Warp owns the arrays and the calls take no context. A scope given a
context makes it the current one while it is open, and ``warp_task``, ``scope``,
``token`` and ``scope_token`` called without one use it. Called that way they do
nothing when no scope is open (the code is not being recorded) and inside a task (the
code runs as part of that task): the same library code runs unrecorded, or from a
caller that wraps the whole call in one task.

Code that **uses logical data** cannot be transparent: a logical data exists only in a
context, and its ``wp.array`` view only inside a task. It is written under a test of
``current_context()``, which is ``None`` when nothing is recorded, and names the
context::

    ctx = current_context()
    if ctx is None:
        step_plain()                                # plain Warp arrays and launches
    else:
        lx = ctx.logical_data(...)
        with warp_task(ctx, scope_token().read(), lx.rw()) as (s, (x,)):
            ...                                     # one view per logical data

With an explicit context, a task or a scope opened inside a task of that context
raises: such a library cannot be folded into its caller's task. ``warp_task`` without
a context raises when it is given a logical data and there is no task to open.

A library that records its own tasks is called from a scope; its caller gives it a
scope of its own (``scope(writes=(s,))``) where the library's sequence must not be the
caller's.

When the task stream is capturing (graph scopes), the block runs under a Warp external
capture so Warp's capture-aware paths (allocations, ``capture_if`` / ``capture_while``)
see the right state. This is ``capture="auto"``, the default of ``warp_task``;
``capture="never"`` issues no Warp capture call and ``capture="always"`` requires a
capturing stream. Warp's conditional captures need a capture-*origin* stream, which
task streams of a graph scope are and streams forked inside a Warp-owned capture are
not. While a scope is open, Warp's device allocator is routed
(``wp.set_device_allocator``) to the scope's own allocator
(``stackable_context.allocate``): an allocation made under capture is served outside
the capture, on the scope's support stream, and released when the scope is popped, so no
allocation node enters the graph (a CUDA child graph cannot hold one). This covers Warp's
Python-level allocations (``wp.zeros``, ``wp.empty``, array temporaries). Warp's native
capture-time temporaries (radix sort scratch, BVH and hash-grid buffers) bypass the
device allocator hook in current Warp releases and still allocate on the capturing
stream, so a scope nested inside another scope records only if its body does not sort or
rebuild a BVH, until Warp routes those temporaries through the hook as well. The
adapter's allocator declares ``serves_capture_allocations = True`` for a Warp that does;
released Warp ignores the attribute.

There is nothing to release by hand. The ``Graph`` handle that ``wp.capture_end``
returns for a captured task wraps STF's own graph: the adapter takes the graph out of
the handle and keeps the handle, which retains the kernel modules, until the context
object is collected. The ``wp.Stream`` of a task is unregistered from Warp when the
task ends, so it must not be kept beyond the block.

To look for a missing dependency, set ``CUDA_STF_WARP_SERIALIZE=1`` in the environment
of the code that records: every ``read()`` dependency of a ``warp_task`` and every
``reads`` entry of a ``scope`` is then recorded read-write, so tasks that share a token
or a logical data run one after the other, in program order. If the results differ
from those of the normal recording, two tasks that were allowed to overlap depend on
each other. ``current_task_symbol()`` gives the symbol of the open ``warp_task``, for
tools that attribute Warp events to the task that recorded them.

``get_arg_warp(task, index)`` and ``warp_arguments(task)`` convert one or all task
arguments if you manage the task block yourself, and ``wrap_stream`` returns the
``wp.Stream`` of a raw task stream, valid until the task ends. See
``tests/stf/interop/test_warp_adapter.py`` for complete programs.

**Numba** (``cuda.stf._experimental.interop.numba``) -- ``numba_task`` opens a task and
yields ``(numba_arrays, stream)``, where ``stream`` can be passed straight to
``cuda.compute`` algorithms. The following excerpt sums two logical data with
``cuda.compute`` (see ``tests/stf/interop/test_cuda_compute.py`` for the complete
program)::

    from cuda.stf._experimental.interop.numba import numba_task

    with numba_task(ctx, lA.read(), lB.read(), lC.rw()) as (args, stream):
        cuda.compute.binary_transform(args[0], args[1], args[2], OpKind.PLUS, N, stream=stream)

The ``jit`` decorator wraps ``numba.cuda.jit`` so a kernel can be launched
directly with STF ``dep`` arguments; the conversion into device arrays (and the
task that scopes them) happens automatically. The following excerpt declares an
AXPY kernel and launches it on two logical data (see
``tests/stf/interop/test_decorator.py`` for the complete program)::

    from numba import cuda

    from cuda.stf._experimental.interop.numba import jit

    @jit
    def axpy(a, x, y):
        i = cuda.grid(1)
        if i < x.size:
            y[i] = a * x[i] + y[i]

    axpy[grid, block](2.0, lX.read(), lY.rw())

``get_arg_numba(task, index)`` and ``numba_arguments(task)`` are the lower-level
converters used by these helpers.

Record-once task graphs
-----------------------

For repeated work, use ``task_graph()`` to record an STF task DAG once and launch it
many times. The graph owns a ``stackable_context`` exposed as ``graph.context``. Declare
logical data before recording, enter ``with graph:`` exactly once to submit tasks, then
call ``graph.launch()`` whenever the recorded graph should replay.

.. literalinclude:: ../../python/cuda_stf/tests/stf/test_task_graph.py
   :language: python
   :pyobject: _record_add_graph
   :caption: Record a task graph once. `View complete source on GitHub <https://github.com/NVIDIA/cccl/blob/main/python/cuda_stf/tests/stf/test_task_graph.py>`__

.. literalinclude:: ../../python/cuda_stf/tests/stf/test_task_graph.py
   :language: python
   :pyobject: test_task_graph_relaunch
   :caption: Replay the recorded graph many times.

``graph.context.task(...)`` is intentionally valid only while ``with graph:``
is active. This catches the common mistake of submitting a task to the owned
context outside the recorded graph. Data declarations such as
``graph.context.logical_data(...)`` and ``graph.context.token()`` remain valid
outside the recording block so buffers and ordering tokens can be prepared
first.

Keep the Python objects backing recorded logical data alive for as long as the
graph may launch. ``task_graph()`` records work against the memory referenced by
objects such as NumPy arrays, Warp arrays, PyTorch tensors, or CuPy arrays; it
does not take ownership of those Python objects or extend their lifetime.

The lower-level ``stackable_context.pop_prologue_shared()`` API remains
available for advanced code that manages stackable scopes manually, but most
Python examples should prefer ``task_graph()``.

Device-side loops
-----------------

A ``stackable_context`` (created directly or owned by a ``task_graph()``) can
nest scopes that become CUDA conditional graph nodes (CUDA 12.4+), so iteration
runs entirely on the device with no host round-trip per step:

* ``with ctx.repeat(count):`` -- run the body a fixed number of times.
* ``with ctx.while_loop() as loop:`` -- run the body while a condition holds.

A while body executes **at least once**. Call ``loop.continue_while(...)``
exactly once per body, after the body tasks; it schedules an internal task
that reads 1-element logical data and sets the continuation predicate for the
**next** iteration (tasks submitted after it still run in the current one).
Conditions compare device scalars against host constants and combine with
``&`` (continue while all hold) or ``|`` (continue while any holds), with
``~`` for negation -- the usual way to pair a convergence test with an
iteration cap so a non-converging solve cannot replay forever. The following
excerpt caps a solver loop on both the residual and an iteration counter (see
``tests/stf/examples/cg.py`` for the complete program)::

    liter = ctx.logical_data_zeros((1,), np.float64, name="iter")

    with ctx.while_loop() as loop:
        # ... solver step updating lresidual, and a task incrementing liter ...
        loop.continue_while((lresidual > tol) & (liter < max_iter))

``(lresidual > tol)`` is sugar for the canonical leaf constructor
``stf.cond(lresidual, ">", tol)``, which also suits generated code; both
forms lower onto a single condition task and one tiny kernel regardless of
the number of terms (at most 8, one ``&``-chain or one ``|``-chain per
condition). Use ``and`` / ``or`` and these expressions raise ``TypeError``.

See ``tests/stf/examples/cg.py`` and ``tests/stf/examples/bicgstab.py`` for
complete solvers built on device-side while loops.

Places
------

.. _stf-exec-place:

* **Execution place** (``exec_place``) -- where the task runs. Pass as the first
  argument to ``ctx.task(...)``: ``exec_place.device(device_id)`` or ``exec_place.host()``.
  Example: ``ctx.task(exec_place.device(0), lX.read(), lY.rw())``. Multi-device work can
  use ``exec_place_grid`` (via ``exec_place_grid.from_devices([...])`` or
  ``exec_place_grid.create(places, grid_dims=..., mapper=...)``); a grid retains its
  sub-places, and a ``composite`` data place retains its grid and partition-function
  closure, so those Python objects need not be kept alive separately.
  Places created from an external CUDA context (``exec_place.from_context(...)``, e.g.
  the green contexts produced by ``green_places()``) expose the backing object through
  the read-only ``place.backing_context`` property and keep it alive for the place's
  lifetime.

  ``exec_place_grid.create(places, grid_dims=...)`` arranges places into a
  C-order processor grid (the last axis enumerates fastest, like a NumPy
  shape). Existing grids can be viewed with new dimensions without
  reordering, replicating, or removing places::

      grid = exec_place_grid.create(places, grid_dims=(2, 3, 4))
      flat = grid.reshape((24,))
      grid_6x4 = grid.collapse_axes(0, 1)

  ``reshape()`` requires the new extents to have the same product as
  ``grid.size``. ``collapse_axes(first, last)`` merges a contiguous inclusive
  range of C-order axes; for example, collapsing axes 0 and 1 above produces
  dimensions ``(6, 4)``. Both return independently owned grid wrappers with
  the same linear place order.

.. _stf-data-place:

* **Data place** (``data_place``) -- where logical data lives:
  ``data_place.host()`` (the default for **registration**, i.e. ``logical_data(...)``),
  ``data_place.affine()`` (the default for a **dependency**, letting the runtime place
  data near the task's execution place), ``data_place.device(device_id)``, and
  ``data_place.managed()``. Use when creating logical data or in a dependency, e.g.
  ``lZ.rw(data_place.device(1))``.

Localizing tensor allocations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A structured partition describes how tensor coordinates map onto a grid of execution
places. The same partition can back a composite data place, whose geometry-aware
allocation localizes each allocation block on the device owning most of its elements.

The Python API is C/row-major throughout: shapes, per-dimension specifications,
callback coordinates, and grid axes all use axis 0 as the outermost dimension,
exactly like a NumPy shape -- no reversal is ever needed. (Internally, the C and
C++ layers use a dimension-0-fastest convention; the conversion is private to the
Python binding.)

For example, on a system with two CUDA devices, distribute the rows of a
NumPy-shaped tensor between them::

    import math

    import numpy as np

    import cuda.stf._experimental as stf

    stf.machine_init()

    shape = (4096, 8192)  # (rows, columns), last dimension contiguous
    dtype = np.dtype(np.float32)

    grid = stf.exec_place_grid.from_devices([0, 1])

    # Distribute row bands over grid axis 0; each row stays intact.
    partition = stf.cute_partition.from_spec(
        shape,
        (("blocked", 0), None),
        grid.dims,
    )

    place = stf.data_place.composite_cute(grid, partition)
    ptr = place.allocate(shape, elemsize=dtype.itemsize)

    try:
        # Use ptr through CUDA Python, Numba, CuPy, or another CUDA
        # interoperability layer.
        ...
    finally:
        place.deallocate(ptr, math.prod(shape) * dtype.itemsize)

``allocate()`` returns a raw CUDA pointer rather than a NumPy array; an
interoperability layer must wrap that pointer before a Python array library can
use it. Partitioning the outermost dimension gives each device contiguous row
bands and avoids interleaving owners within the allocation granularity.

Physical placement is page-granular: memory is localized in blocks of the
allocation granularity queried on device 0 (typically 2 MiB; granularity is
assumed uniform across devices), and a block landing on the boundary between
two owners is placed with the majority owner. Placement can therefore only
approximate element ownership when ownership runs are smaller than a page. Use
``placement_evaluate(grid, partition, None, elemsize)`` to score a candidate
mapping -- its ``accuracy`` is the fraction of bytes local to their owner --
before committing memory. The third argument is the data shape; pass ``None``
with a ``cute_partition``, which carries its own extents.

``accuracy`` is byte-exact for a ``cute_partition``: structured partitions
resolve through the same analytic (or census) tiers the allocation path uses,
which count bytes in closed form. A Python or native *callable* mapper is opaque,
so its blocks are scored by a sampled majority vote instead (``probes``
samples per block) and ``accuracy`` is then an estimate whose resolution is
bounded by the probe count -- as is a structured layout too dense for the
placement blocks, which falls back to the same sampling.

**Tensor of tiles.** Multidimensional distributions match the page granularity
best when storage is reorganized into tiles: a ``(tiles_y, tiles_x, tile_y,
tile_x)`` tensor keeps each tile's payload contiguous, so every ownership run
spans a whole tile regardless of the distribution policy. The data partition is
the tile partition's specification with the payload dimensions left
undistributed (``None``)::

    tiles = (16, 16)          # tile grid, distributed
    tile = (512, 1024)        # per-tile payload, 2 MiB of float32: page-exact
    shape = tiles + tile
    spec = (("blocked", 0), ("blocked", 1))   # how the TILE GRID is distributed

    grid = stf.exec_place_grid.from_devices([0, 1, 2, 3]).reshape((2, 2))

    # the data partition is the same spec, with the per-tile payload
    # dimensions undistributed
    partition = stf.cute_partition.from_spec(shape, (*spec, None, None), grid.dims)

    place = stf.data_place.composite_cute(grid, partition)
    ptr = place.allocate(shape, elemsize=4)

Ownership of element ``(i, j, y, x)`` depends only on the tile coordinates
``(i, j)``, so the same specification drives both tiled execution and data
placement. ``owner()`` answers the ownership question in closed form (C-order
coordinates in, C-order grid coordinates out), which makes the property easy
to check -- and is the primitive an adapter can use to reason about element
placement without re-implementing any policy::

    tile_partition = stf.cute_partition.from_spec(tiles, spec, grid.dims)
    assert partition.owner((i, j, y, x)) == tile_partition.owner((i, j))

Note that ``owner()`` is exact element-level ownership; the *physical*
placement of an allocation is page-granular and may only approximate it
(``placement_evaluate`` quantifies the difference). Note that tile-major storage is a real storage format: viewing it as
a conventional ``(rows, columns)`` spatial tensor requires a permutation, not a
reshape.

Tokens
------

``ctx.token()`` creates a **token** (logical data with no buffer) for ordering tasks
without data transfer. Use ``token.read()`` or ``token.rw()`` in task dependencies.

Example collections
-------------------

For runnable examples, see the
`STF tests and examples <https://github.com/NVIDIA/cccl/tree/main/python/cuda_stf/tests/stf>`_.
The ``interop/`` subdirectory exercises the Numba and PyTorch adapters (kernels,
tokens, multi-GPU, FDTD), and ``examples/`` holds larger end-to-end programs
(conjugate gradient, Cholesky, Burger, neural ODE).

For the full STF programming model, graph visualization, and C++ API, see
:ref:`CUDASTF (C++) <stf>`.

API Reference
-------------

- :ref:`cuda_stf_experimental-module`
