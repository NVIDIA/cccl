# CCCL Tile guidance

This subproject provides cooperative primitives for Tile programs. Tile-mode
support within libcu++ and CUB follows their guidance and
`docs/libcudacxx/tile.rst`.

Apply this guidance to the native implementation, language frontends, tests,
documentation, and runnable examples. Follow the repository's root guidance and
applicable style and test skills.

## Design tenets

- **Performant:** target negligible overhead over the underlying primitives
  through compile-time specialization, inlining, and LTO. Avoid hidden
  allocations, transfers, host or stream synchronization, and kernel launches.
- **Consistent:** align operation names, mathematical behavior, options, and
  result ownership across languages. Preserve and document intentional
  differences in syntax, shapes, and type behavior.
- **Delightful:** use idiomatic interfaces, useful defaults, and shape and type
  inference. Diagnose unsupported uses clearly.

## Tile semantics

APIs consume logical Tile values and return results. Preserve input values,
documented result shapes, element types, and key/value association. Make each
operation's constraints and valid output regions explicit.

The compiler selects physical participation and allocates temporary storage.
Keep per-thread storage and scratch-management concepts out of ordinary Tile
calls. Expose topology only when it changes an operation's meaning, such as an
exchange layout. Use each language's own load, store, launch, and composition
facilities. Tile operations own their required internal synchronization, and
callers must not need extra barriers around a collective.

Preserve CUB's supported numerical and ordering behavior. Do not promise stronger
determinism, tie ordering, overflow behavior, or output validity. Document
frontend adaptations such as reduction axes, broadcasting, and dtype promotion.
Cross-language consistency must not silently change established contracts.

## Ownership and interfaces

The shared provider and TileLib belong under `tile/cpp/tilelib`, public C++
headers under `tile/cpp/include`, and Python sources under
`python/cuda_coop_tile`. Language frontends share one native implementation.
C++ consumers must not require a Python package installation. Python packaging
consumes the native build's artifacts.
Keep build-tree and installed CMake usage requirements equivalent, including
compiler modes and host-compiler options.

The TileLib contains the provider that selects and builds native implementations.
The canonical interface is `tile/cpp/tilelib/interface/cuda_coop_tile.mlir`.
Edit it, regenerate declarations and schemas with
`tile/tools/generate_tile_declarations.py`, and verify agreement. Preserve
declaration, ABI, and artifact identity checks. Invalid explicit inputs must
produce useful errors and must never select an unrelated fallback.

State build prerequisites accurately. Preview SDK inputs supplied separately
must remain outside source and package payloads until approved for distribution.
When a native build is requested, missing SDK inputs must fail configuration
with a diagnostic naming the missing input.
Keep internal provenance and qualification records in private ledgers.

## Tests and documentation

Favor public primitive and realistic composition tests over tests that mirror
implementation details. Cover supported shapes, dtypes, ownership, meaningful
edge cases, and diagnostics. Exercise multiple logical extents and supported
multidimensional cases. Vary the compiler's worker-count hints when testing
participation behavior.
When testing input preservation, store the original logical Tile after the final
collective and compare it with an independent expected value.

Shared native changes need relevant Python and C++ coverage. Validate installed
artifacts and standalone C++ consumption when builds, packaging, headers, or
discovery change. Keep failures visible, and distinguish local, CI, and release
qualification.

Verify that Python tests exercise the intended checkout or installed artifact,
including with a competing editable install. Use an actual backend-generated
artifact for that check. Restore test doubles without breaking the identity of
loaded extension modules.

Keep API docstrings, typing declarations, C++ declarations, references, and
examples consistent. Tile documentation lives under `docs/tile` and follows the
Documentation section below. Execute affected examples, and inspect rendered
navigation and references after documentation moves.

## Documentation

Each fact has one home, and other pages link to it.

| What | Home |
|---|---|
| What a family does, its explorer, a tested kernel, where Python and C++ differ | The family page `docs/tile/primitives/<family>.rst`, with no parameter lists |
| A Python function's rules | Its docstring in `python/cuda_coop_tile/cuda/coop/tile/_api.py`, which `autofunction` renders in `docs/tile/python/api.rst` |
| A C++ function's rules | Its hand-written `cpp:function` entry in `docs/tile/cpp/api.rst` |
| What every kernel meets: tiles, calls, results, workers | `docs/tile/concepts.rst` |
| How to run the example programs, and the list of them | `docs/tile/examples.rst` |
| A setting a user can change: an environment variable or a CMake variable | `docs/tile/configuration.rst` |
| How the provider works, and the variables for work on the package | `docs/tile/development.rst` |

Four host tests in `python/cuda_coop_tile/tests/integration/docs` enforce the
rules under "Code on a page", "Explorers", and "API reference". They need no
GPU. Run them from `python/cuda_coop_tile` after every documentation change:

```bash
python -m pytest tests/integration/docs/test_tile_docs_sources.py \
    tests/integration/docs/test_tile_sphinx.py \
    tests/integration/docs/test_tile_explorers.py \
    tests/integration/docs/test_tile_cpp_reference.py
```

No test checks the table above or the prose rules. `docs/conf.py` suppresses
docutils warnings, so a `literalinclude` with a missing file or marker
disappears from the built page while the Sphinx build passes.

`docs/tile/glossary.rst` is a definition list under `rst-class:: glossary`,
in alphabetical order. Sphinx keeps one table of glossary terms for the whole
site, and the docs build fails when two pages declare the same term with the
`glossary` directive. The `cuda.coop.cutlass` glossary declares tile,
primitive, run, and key-value pair. `:term:` finds declared terms only, so
link the page that explains a Tile term with `:ref:`.

### Code on a page

- Every kernel on a page comes from a tested file by `literalinclude`. Put the
  comment lines `tile-<family>-<what>-begin` and `tile-<family>-<what>-end`
  around the excerpt and select it with `:start-after:` and `:end-before:`.
  Each marker text must match exactly one line of the file, which
  `test_tile_docs_sources.py` checks.
- An included file is under `python/cuda_coop_tile/examples`,
  `tile/cpp/examples`, or `tile/cpp/tilelib/interface`.
- A page has no inline `code-block:: python` or `code-block:: cpp`.
  `_INLINE_CODE` in that test names each exception by its page and the first
  line of its block, and gives the reason for it.
- A docstring example is a `code-block:: python`. Each `coop.` call and each
  whole `@ct.kernel` in the package docstring or a primitive's docstring is
  a statement of `examples/*.py` or of a
  `tests/integration/docs/test_*_documentation.py`, compared as syntax trees.
  The package docstring and each primitive's docstring show at least one.
  No test reads the examples of `get_cmake_dir` and `get_cpp_config` in
  `_cpp.py`.
- When a page quotes what an example prints, add the page and the line to
  `QUOTED` in `tests/support/example_output.py`. The example tests compare
  the same lines with what each program prints.
- `docs/tile/examples.rst` links every program under
  `python/cuda_coop_tile/examples` and `tile/cpp/examples` with `:download:`,
  and each row names the primitives its programs call with `:func:`. Add a
  row with each new program. The example tests run the `.py` files of the
  first directory and the `.cu` files of the second and of its
  subdirectories. A program anywhere deeper fails the page's test.
- A code block on a page is a `code-block::` with `bash`, `console`, `cpp`,
  `powershell`, `python`, or `text`. A tab set with a Python or a C++ tab
  holds both, with `:sync-group: lang` and `:sync: python` or `:sync: cpp`.
  Every figure has `:alt:` text.

### Explorers

- `tests/support/tile_reference.py` is the model: plain Python that states
  what each primitive returns. GPU tests compare it with kernels:
  `test_explorer_reference.py` for Scan, Reduce, and TopK, and
  `test_<family>_documentation.py` for the other six families.
- `tests/support/tile_explorer_cases.py` builds every case an explorer shows
  from the model. From `python/cuda_coop_tile`,
  `python -m tests.support.tile_explorer_cases --write` rewrites
  `docs/tile/_static/coop-tile-<family>.cases.js`, with the family's
  underscores written as hyphens, and
  `tile/cpp/test/support/tile_cpp_explorer_calls.cu`. `--check` lists the
  files that are out of date and exits 1. Do not edit those files by hand.
- `docs/_ext/coop_visualization.py` has three registries: `_TILE_EXPLORERS`
  (explorer name to case file), `_TILE_API_PAGES` (function to family page),
  and `_TILE_PAGE_TITLES` (family page to title).
- `test_tile_explorers.py` requires that:
  - the registered explorers, the case tables, and the family pages are the
    same nine names, and each case file on disk equals the generator's
    output,
  - each function and each combination of its controls has a case with a
    Python and a C++ call line, and every drawn cell has its own sentence,
  - no explorer text contains thread, lane, warp, register, barrier, or
    shared memory as a word,
  - the default Python call has the function and the keywords of a call in
    an example or in a `test_*_documentation.py`, each Python call line names
    its function and passes only that function's parameters, and the frontend
    stage of `ci/test_cuda_coop_tile.sh` compiles the generated C++ calls,
  - an explorer is on `docs/tile/primitives/<family>.rst` and on no other
    page, and its fallback holds both default call lines and a
    `code-block:: text` with the last frame of the default case,
  - `_TILE_API_PAGES` maps exactly the table's `reference` functions to the
    family, and each page in it has a title.
- `docs/_static/coop-explorer.js` and `docs/_static/coop-load.css` also serve
  the `cuda.coop.cutlass` explorers. Check those pages after changing either
  file. Tile's own script is `docs/tile/_static/coop-tile.js`.
- `docs/tile/_static/coop-tile-pages.css` is loaded on every page under
  `docs/tile`. It keeps long names and wide figures inside a phone's width.
  Give a figure that is wider than a phone `:figclass: tile-wide-figure`.

### API reference

- `python/cuda_coop_tile/cuda/coop/tile/__init__.pyi` carries the same
  docstring and parameters as `_api.py` for every primitive, and the same
  module docstring as `__init__.py`. Edit both files together.
- Each primitive is documented once, by `autofunction` in
  `docs/tile/python/api.rst`. No page has a `py:function` entry. The
  Parameters section of a rendered docstring lists the signature's parameters
  in order.
- `docs/tile/cpp/api.rst` has a `cpp:function` entry for each public function
  of `tile/cpp/include/cuda/coop/tile.cuh` and for no other name. A compiled
  `.cu` file calls each one. A family's section starts at its label
  `tile-cpp-<family>`, with the family's underscores written as hyphens, and
  every entry is in one of the nine sections. A signature is the header's
  declaration without `requires(...)`, `[[nodiscard]]`, the API macro, and
  `inline`.
- The table of `docs/tile/primitives/index.rst`, its toctree, and both
  references list the nine families in one order, that of the sections of
  the Python reference.

### Prose

These rules apply to the pages under `docs/tile` and to docstrings.

- Open with one sentence, then code or a figure. Say what happens.
- State each rule once. Write short sentences whose subjects a reader can
  type or see.
- Do not write "X, not Y", "not X but Y", "alone does not", "X; it does not
  Y", "rather than", "simply", "just", "note that", "it is worth noting",
  "essentially", "powerful", "seamless", or "leverage". Do not use em-dashes
  or rhetorical questions. Use semicolons only inside lists.
- User pages and docstrings say tile, block, tile coordinate, shape, element
  type, extent, primitive, result, worker, option, and runtime value. "Tile"
  with a capital is the programming model and "tile" is a value. A pair has a
  key and a value.
- User pages and docstrings do not say provider, lowering, catalog, foreign
  call, `LogicalRequest`, `provide_impls`, cache epoch, qualification, lane,
  shared memory, or barrier. They say thread and warp only to say who runs a
  kernel: the sentence that the compiler chooses the threads, the Workers
  section of Concepts, a worker hint, and Exchange's thread count. TileLib
  appears only where a reader sets its path or builds it. Argument names such
  as `block_threads` are fine. Provider terms belong in
  `docs/tile/development.rst`.
- Test each general sentence on the other case: Python and C++, a constant
  and a runtime value, keys and pairs, a full and a partly filled tile, each
  element type, with and without a worker hint.
- Use American spelling.
