.. _libcudacxx-extended-api-fp-fpmp:

fpmp: Arithmetic on Pairs of Floats
===================================

.. toctree::
   :hidden:
   :maxdepth: 1

   Examples <fpmp_example>
   Error bounds <fpmp_error_bounds>
   Full specification <fpmp_spec>

An ``fpmp2`` value represents a number as the unevaluated sum of two IEEE-754 floats,
``value = hi + lo``, which roughly doubles the available mantissa. The pair is stored directly in
the object, and each operation is built from
:ref:`error-free transformations <libcudacxx-extended-api-fp-fpmp-eft>` — primitives such as
``two_sum`` that recover the rounding error of a single hardware operation exactly — so the extra
precision comes from arithmetic the hardware already does fast rather than from a wider format the
hardware does not have. The exactness belongs to those primitives rather than to the operation
composed from them: a pair addition or multiply carries a small error of its own, and how small is
what the :ref:`accuracy levels <libcudacxx-extended-api-fp-fpmp-accuracy>` choose between.

That matters in two places. Below ``double``, GPUs typically have far more FP32 throughput than
FP64, so a float pair can be both more precise than ``float`` and faster than native ``double``.
Above ``double``, there is usually no IEEE-754 binary128 hardware at all, and a double pair
reaches 104 significand bits out of ordinary FP64 operations.

Which of the two applies is decided by one number, the rate at which the part runs FP64 against
FP32, and the :doc:`specification <fpmp_spec>` lists it for every platform measured — 1:2 on B200
against 1:64 on B300. ``fp64mp2`` spends FP64 throughput, so it is the cheap route to quad-like
precision on a part where FP64 runs close to FP32, and a costly one where FP64 is rationed: a
software binary128 is integer code and is not competing for the units ``fp64mp2`` needs.
``fp32mp2`` is the mirror image, and wins exactly where ``fp64mp2`` struggles.

On the parts :ref:`measured below <libcudacxx-extended-api-fp-fpmp-performance>`, that comes to an
``fp32mp2`` within a few digits of ``double`` at six to sixteen times its throughput, how many of
each depending on the accuracy level asked for, and an ``fp64mp2`` a couple of digits past
``double`` for roughly five times its time.

The types
---------

.. list-table::
   :widths: 18 22 25 20 15
   :header-rows: 1

   * - **Type**
     - **Representation**
     - **Significand**
     - **Range**
     - **Size**

   * - ``fp32mp2``
     - float-float
     - 46 bits = 2×24 − 2
     - ``float``'s, ~±10\ :sup:`38`
     - 8 bytes

   * - ``fp64mp2``
     - double-double
     - 104 bits = 2×53 − 2
     - ``double``'s, ~±10\ :sup:`308`
     - 16 bytes

Significand counts on this page always **include the implicit leading bit**, the convention
``cuda::std::numeric_limits::digits`` uses: ``float`` has 24 bits, 23 stored plus the implicit
one, and ``double`` has 53. A non-overlapping pair guarantees 2p − 2 of them, hence 46 and 104.
The two subtracted bits are what non-overlap costs — the halves must stay disjoint, so the pair
carries that many *contiguous* bits rather than the 48 or 106 that its two component significands
add up to. Read 46 as 2×24 − 2, not as 2×23: the arithmetic coincides, but the reasoning does not.

The other convention — stored field widths, which exclude the implicit bit — is what the
``fp_custom`` template parameters use, since they name IEEE-754 layouts. Each page says which one
it means.

The two types share one interface and are used identically; only the component type differs. Note
that a pair widens the significand but **not** the exponent range: ``fp32mp2`` carries more
precision than ``float`` while still overflowing where ``float`` overflows. Where the range
matters as much as the precision, ``fp64mp2`` is the one to reach for.

``cuda::std::numeric_limits`` is specialized for both, so generic code can query them as it does
the built-in types. The reported characteristics follow from the pair model rather than from
IEEE-754, so ``is_iec559`` is ``false``:

.. list-table::
   :widths: 40 30 30
   :header-rows: 1

   * - **Property**
     - ``fp32mp2``
     - ``fp64mp2``

   * - ``digits`` / ``digits10`` / ``max_digits10``
     - 46 / 13 / 15
     - 104 / 31 / 33

   * - ``min_exponent`` / ``max_exponent``
     - -101 / 128
     - -968 / 1024

   * - ``epsilon()``
     - 2\ :sup:`-45`
     - 2\ :sup:`-103`

   * - ``min()`` / ``max()``
     - 2\ :sup:`-102` / ``FLT_MAX``
     - 2\ :sup:`-969` / ``DBL_MAX``

The minimum exponent is raised relative to the component type because both halves have to stay
normal for the pair to carry its full significand.

.. _libcudacxx-extended-api-fp-fpmp-80-bit:

Retiring 80-bit CPU code
~~~~~~~~~~~~~~~~~~~~~~~~

Computations written for x87 double-extended — ``long double`` on Linux/x86 — carry a 64-bit
significand. ``fp64mp2`` carries 104 by the counting just given, so precision survives that move
with room to spare. What does not survive is exponent range, which stays ``double``'s
±10\ :sup:`308` rather than x87's ±10\ :sup:`4932`. Where the 80-bit format was chosen for its
mantissa, this is a substitution; where it was chosen for its range, the code needs rescaling.

.. _libcudacxx-extended-api-fp-fpmp-accuracy:

Accuracy levels
---------------

Each width comes at a selectable accuracy level, which decides how much work goes into keeping
the trailing limb correct. The level is part of the type:

.. list-table::
   :widths: 22 28 50
   :header-rows: 1

   * - **Type**
     - **Level**
     - **What it does**

   * - ``fp32mp2_low``
     - ``fpmp2_accuracy::low``
     - Fast arithmetic with no renormalization; the limbs are allowed to drift into overlap

   * - ``fp32mp2_mid``
     - ``fpmp2_accuracy::mid``
     - Dekker-based splitting and error accumulation, normalizing the result

   * - ``fp32mp2_high``
     - ``fpmp2_accuracy::high``
     - Thall-based splitting and error accumulation, also normalizing; the most accurate

   * - ``fp32mp2``
     - ``fpmp2_accuracy::def``
     - The default selector, equal to ``mid``

with the same four names for ``fp64mp2``. What each level guarantees, operation by operation and
in units of the limb's rounding error, is on the :ref:`error bounds
<libcudacxx-extended-api-fp-fpmp-error-bounds>` page. Three points are easy to miss. The default is ``mid``, so
asking for ``high`` is a deliberate step up rather than the level you already have. The levels
differ only in the trailing limb, so a result rounded to one ``double`` will often look identical
across levels — comparing them means printing ``hi`` and ``lo`` separately.

And the levels differ in the *state* they leave the result in, not only in its accuracy. ``mid``
and ``high`` finish every operation with a normalization step, so each result comes back with its
limbs non-overlapping — ``|lo| <= ulp(hi)/2``, which for ``fp32mp2`` is ``2^-24 * |hi|`` — the
invariant the rest of the interface is written against. ``low`` omits that step — it is most of
what makes it fast — so its results can carry overlapping limbs, and a chain of them drifts
further from the invariant as it goes. That is what the ``renormalize()`` function is for, and why
it is needed with ``low`` and not with the other two; the one exception at those two is
:ref:`scale_exact <libcudacxx-extended-api-fp-fpmp-scale-exact>` with a multiplier that is not a
power of two, which scales the limbs and does nothing else. Converting a value up to ``mid`` or ``high``
restores the invariant on its own, so what is left for the explicit call is a value that stays at
``low`` — see :ref:`changing the accuracy level <libcudacxx-extended-api-fp-fpmp-level-change>`.

.. seealso::
   :ref:`fpmp2_stat <libcudacxx-extended-api-fp-fptool-stat>` — the instrumented counterparts of
   these types, which **measure the limb gap and count overlaps** on real data. They are how to
   find out whether ``low`` is safe for a particular computation rather than assuming it.

The level can also be chosen per operation instead of per type, which is the point of the
accuracy-explicit functions:

.. code-block:: cuda

    using ffloat = cuda::fp32mp2_low;              // low accuracy for the bulk of the work
    ffloat a = ..., b = ...;

    ffloat r = cuda::add<cuda::fpmp2_accuracy::high>(a, b);   // this one step at high

``add``, ``sub``, ``mul``, ``div``, ``fma``, ``mad`` and
:ref:`add_scaled <libcudacxx-extended-api-fp-fpmp-add-scaled>` all take the level this way. The result
type is the operand type, so nothing else in the expression changes — useful where a low-accuracy
type carries a whole kernel but one step, typically an argument reduction, needs more. These call
the underlying scalar API on the ``(hi, lo)`` pairs directly rather than instantiating a second
class specialization, which avoids the register pressure that mixing types on a GPU otherwise
causes.

Using the types
---------------

.. code-block:: cuda

    #include <cuda/fpmp>   // types, operators, sqrt, rsqrt, fma, mad, and the math functions

One header carries the whole interface, the transcendental math functions included.

The component lives in the ``cuda`` namespace. Two spellings
then appear, and the convention below is worth following even though, for most of these functions,
either one compiles. The standard-named math functions are left **unqualified**, found by
argument-dependent lookup. The component's own functions have no counterpart for ``double``, so
they only occur in code written against the component to begin with, and naming the namespace says
so:

.. code-block:: cuda

    cuda::fp64mp2 x{2.0};
    auto r = sqrt(x);                  // unqualified: ADL finds the fpmp2 overload
    auto s = cuda::renormalize(x);    // component-specific; renormalize(x) also compiles

Leaving the standard names unqualified is what lets an existing body of ``double`` code keep its
call sites unchanged when the type underneath is swapped. ``sqrt(x)`` beats ``::sqrt(double)`` for
an ``fpmp2`` argument because taking the operand as-is is an exact match while reaching the
``double`` overload would cost a user-defined conversion.

The one case where the choice is not free is the accuracy-selecting ``add``, ``sub``, ``mul``,
``div``, ``fma`` and ``add_scaled``, called with their template argument spelled out. Under C++17,
``add<fpmp2_accuracy::high>(a, b)`` unqualified does not compile: ordinary lookup has to find the
name for the ``<`` to parse as a template argument list rather than as less-than, and ADL does not
help. C++20 lifted that, so the unqualified form works there. Qualifying them is therefore what
keeps code portable across both.

.. _libcudacxx-extended-api-fp-fpmp-conversions:

Construction and conversion
---------------------------

This is the one place where ``fpmp2`` deliberately does not behave like a built-in type, and the
first thing a new user is likely to hit. A conversion **into** the pair that cannot be represented
exactly is a narrowing conversion, and by default it must be written out:

.. code-block:: cuda

    cuda::fp32mp2 x = 1.2345678901234567;                                // error by default
    cuda::fp32mp2 y = static_cast<cuda::fp32mp2>(1.2345678901234567);    // correct, and constexpr

The reason is that an implicit narrowing conversion has only one place to go — the single-limb
constructor, which sets ``lo`` to zero and reports nothing. A value would silently arrive carrying
``float`` precision in a type that advertises 46 bits. Requiring the cast makes the conversion
visible and routes it through the accurate two-limb path.

What is exact for every value of the source type stays implicit, so ordinary code is not
disturbed:

.. list-table::
   :widths: 46 27 27
   :header-rows: 1

   * - **Source**
     - **into** ``fp32mp2``
     - **into** ``fp64mp2``

   * - ``float``
     - implicit
     - implicit

   * - ``double``
     - **cast required**
     - implicit

   * - ``bool``, ``char``, ``short``, ``int32_t``, ``uint32_t``
     - implicit
     - implicit

   * - ``int64_t``, ``uint64_t``
     - **cast required**
     - implicit

   * - ``long double``
     - **cast required**
     - **cast required**

So ``fp64mp2 acc = 0;`` and ``fp32mp2 t = some_float;`` compile as expected, while
``fp32mp2 t = some_double;`` does not. The cast is ``constexpr``, so full-precision coefficient
tables can be built at compile time.

Assignment follows initialization: ``t = some_float;`` compiles, and ``t = some_double;`` and
``t = some_int64;`` need the cast, as in ``t = fp32mp2(some_double);``. That holds for a literal
too, since the rule looks at the type and not at the value: ``t = 1.0;`` needs ``t = 1.0f;`` or
the cast. ``CCCL_FPMP_IMPLICIT_CONSTANTS``, described below, accepts a ``double`` constant in both
places. An ``fp64mp2`` can be assigned to an ``fp32mp2`` of the same accuracy level.

The same rule governs the way **out**. ``fp32mp2`` converts to ``double`` implicitly, because a
``double`` holds the whole pair; ``fp64mp2`` does not, because the conversion drops the low limb.
``float`` and the integer types need the cast from either.

A pair built from an integer is the pair that arithmetic produces for the same value, so the
two compare equal: the high limb is the integer rounded to nearest and the low limb is the rest.
The pair holds the integer exactly for the 32-bit types, for a 64-bit integer in ``fp64mp2``,
and for a 64-bit integer below 2\ :sup:`48` in ``fp32mp2``, which keeps the leading 48 bits or
more of a wider one. The low limb can have the sign opposite to the integer:
``fp64mp2(INT64_MAX)`` is ``{2^63, -1}``, and the cast back returns ``INT64_MAX``.

A cast to an integer type truncates the value of the pair, ``hi + lo``, toward zero:
``static_cast<int>(fp32mp2(33554431.5))`` is ``33554431``, although the high limb alone is
``2^25``. A value outside the range of the integer type saturates to the nearest limit of the
type, so a negative value converts to ``0`` in an unsigned type and an infinity to the largest
or the smallest value of the type. A pair with a NaN high limb converts to ``0``. Host and
device code give the same result for every input. The built-in conversion from ``float`` or
``double`` promises less: it is undefined in C++ when the truncated value does not fit the
integer type.

The saturation is to the 32-bit or the 64-bit type the conversion goes through. A narrower
destination takes the low bits of that result, as a built-in conversion between integer types
does, and is not clamped to its own range: ``static_cast<unsigned short>(fp32mp2(65536.0f))`` is
``0``. A NaN is looked for in the high limb only, which keeps the test off the path that
ordinary values take: the result for a pair with a finite high limb and a NaN low limb is
unspecified.

The ``fp32mp2`` conversions to and from ``double`` run on integer and FP32 instructions by default
(``CCCL_FPMP_OPTIMIZED_DOUBLE_TO_FPMP`` and ``CCCL_FPMP_OPTIMIZED_FPMP_TO_DOUBLE``, on unless
defined as 0), which keeps FP64 arithmetic off the path a kernel normally takes. Their corner
cases depend on the accuracy level of the type:

* ``fp32mp2_high`` converts exactly, on its rare paths as well. The conversion to ``double`` is
  the correctly rounded value of hi + lo (``{1, -2^-53}`` converts to ``1 - 2^-53``). The
  conversion from ``double`` keeps the sign of zero and the infinities in the head with a zero
  tail, rounds a ``double`` below the float range to the float denormal the cast gives, rounds a
  tail that is a float denormal (\|x\| < 2\ :sup:`-98`) once, so that the pair always has the value
  of the cast's pair, and always yields a finite pair for a ``double`` that rounds to a finite
  ``float``: the 8 doubles of either sign right below the float overflow threshold
  2\ :sup:`128` - 2\ :sup:`103` convert to ``{±FLT_MAX, ±2^103}``, and a ``double`` at or beyond
  the threshold converts to ``{±inf, ±0}``.
* ``fp32mp2`` (the default level) and ``fp32mp2_low`` have the faster conversions, which are
  exact away from these corners. The conversion to ``double`` can be one ``double`` ulp away from
  the correctly rounded value below a power-of-two head (``{1, -2^-53}`` converts to ``1``). The
  conversion from ``double`` gives ``{±inf, 0}`` for the infinities and from 2\ :sup:`128` on,
  and ``{-0, +0}`` for ``-0``. Between the float overflow threshold and 2\ :sup:`128` it gives
  ``{±inf, NaN}``, for the 8 doubles right below the threshold ``{±inf, ∓inf}``, and below
  2\ :sup:`-98` it rounds the denormal tail twice, so the pair can be one 2\ :sup:`-149` away
  from the cast's.

Code that needs the exact corners in a ``fp32mp2`` or ``fp32mp2_low`` value can convert through
``fp32mp2_high``. Converting from a ``double`` is ``fp32mp2{fp32mp2_high{x}}``, where the
:ref:`change of accuracy level <libcudacxx-extended-api-fp-fpmp-level-change>` copies the pair.
Converting to a ``double`` is ``double{fp32mp2_high{v.hi(), v.lo()}}``, which retags the limbs
without arithmetic. The limbs are written out because a level change out of ``low`` renormalizes
with a ``float`` sum, and that turns an infinite head, or a pair right below the float overflow
threshold such as ``{FLT_MAX, 2^103}``, into a pair that converts to NaN. The alternative is to
define the two macros as 0, which selects the FP64 cast-based conversions at every level. The
macros act on the conversions that are compiled from the headers, which is the default. A build
that links the precompiled library instead (``CCCL_FPMP_LIB=1``) calls the library's conversions,
and that choice was made when the library was built.

These corner results are those of the run-time conversions. In a constant expression the
constructor from ``double`` uses the FP64 casts at every level: hi is the ``float`` nearest to the
argument and lo the ``float`` nearest to what is left. For a ``double`` that rounds to a finite
``float`` that is the value the exact level gives, with a ``+0`` tail where the tail is a zero.
From the float overflow threshold on, for the infinities and for NaN, the head is the infinity or
the NaN and the tail is ``+0``. A host compiler that cannot detect constant
evaluation (GCC before 9) uses the casts at run time as well.

Taken together that is the C++23 rule for extended floating-point types (P1467R9) — implicit
where the conversion is value-preserving, written out where it is not — arrived at here from the
IEEE-754 ``float``-to-``double`` analogy rather than from the paper. ``fp32mp2`` stands to
``fp64mp2`` as ``float`` stands to ``double``, and the conversions behave accordingly.

Conversions are one thing and mixed arithmetic another. A binary operator between an ``fpmp2``
and a built-in scalar yields the pair, so ``some_fp32mp2 + some_double`` compiles rather than
being rejected as an expression over two types neither of which contains the other. A scalar that
one limb holds exactly is used as it is; any other scalar is converted **into** the pair first.
One limb holds a scalar exactly by its type — the limb type itself, ``float`` for ``fp64mp2``,
and integers up to the limb's significand width. A constant of a wider type counts too when its
value fits: a ``double`` that is zero or a normal ``float``, such as the ``2.0`` in ``y * 2.0``,
and an integer of magnitude at most ``2^24`` (``2^53`` for ``fp64mp2``), such as the ``2`` in
``y + 2``. That choice is made at compile time, where the compiler can see the value
(``__builtin_constant_p``: GCC, Clang, and nvcc and NVRTC from CUDA 13.4), so a scalar known only
at run time is always converted and pays no test. Sums, differences and quotients are the same
either way. A product by a constant that is not a power of two can differ in its last bits where
the compiler does not see the value, as in an unoptimized build; both results are within their
bounds. The ``double`` is brought into ``float`` exponent
range as it goes, so one too large for that arrives as infinity and the addition yields NaN.
Mixing two accuracy levels, ``fp32mp2`` with ``fp32mp2_low``, matches no overload and falls back
on built-in ``double`` arithmetic. Where the other operand is a ``double`` whose magnitude is not
known to fit, convert deliberately — to ``fp64mp2`` if the range is needed.

Quad interchange sits outside that table. ``fp64mp2`` converts both ways with the library's
128-bit type ``__fpmp_fp128`` — ``__float128`` on x86, IEEE ``long double`` on aarch64. Both
directions are explicit, and both are deleted on ``fp32mp2``: a double-float holds about 48
significand bits, fewer than a ``double``, so ``double`` is its interchange type and a quad image
is asked for through one — ``(__fpmp_fp128) (double) x`` — which is exact for any pair meeting the
double-float contract. Where the 128-bit type is ``long double`` itself, ``fp32mp2`` is not left
without a constructor from it: that is the ``long double`` constructor below.

On GCC, ``_Float128`` is frequently a *second* binary128 type: the same format as
``__fpmp_fp128``, but a distinct type with no implicit conversion between the two spellings. The
same explicit conversions therefore exist for ``_Float128`` wherever it is not already
``__fpmp_fp128``, so a ``static_cast<_Float128>`` of an ``fp64mp2`` compiles on aarch64 as well as
on x86. This second spelling requires GCC 13, the first release to accept the token in C++; Clang
offers no distinct type — it either rejects the token or aliases it to ``long double`` — so there
the ``__fpmp_fp128`` conversions are the only ones.

``long double`` converts **into** either type with the cast, whatever its format on the host,
because a floating-point literal operator can take nothing else:

.. code-block:: cuda

    constexpr cuda::fp32mp2 operator""_mp(long double v) noexcept
    {
      return cuda::fp32mp2(v);
    }

    const cuda::fp32mp2 third = 0.3333333333333333_mp;

``fp32mp2`` takes the value through ``double``, its interchange type: the literal is the pair of
the ``double`` that the ``long double`` rounds to. ``fp64mp2`` holds a ``long double`` exactly
where its significand fits the pair, and rounds it to the pair where it is binary128. An
``fp64mp2`` literal is therefore accurate to the 64 significand bits of the x87 format on
Linux/x86, not to the 106 of the pair, to the pair on aarch64, and to 53 bits where
``long double`` is a ``double``. A value beyond the range of the limb type is an infinity with a
``+0`` tail, and a NaN stays a NaN. The constructor takes a ``long double`` and nothing that
converts to one: a value of another type, or an object of a class that converts to a scalar, does
not reach it.

The conversion is a constant expression that the compiler folds where the literal is written, in
device code as well. A ``long double`` that is not a constant is a ``double`` in device code, as
nvcc reports (warning 20208) at the place that uses one. On aarch64 ``long double`` is the
128-bit type of the paragraphs above, and this constructor is the conversion from it for both
types: unlike the rest of the quad interchange it is callable in device code, so a literal works
there as it does on x86.

The compound forms follow the binary operators: ``acc += c``, ``-=``, ``*=`` and ``/=`` compile
wherever ``acc + c`` and the others do, and give the same value. ``acc += 1.5f`` on an ``fp32mp2``
takes the single-limb path, and so do ``acc += 2`` and ``acc += 1.5`` where the compiler sees the
constant, since a ``float`` holds both exactly. A ``double`` known only at run time, as in
``acc += d``, is converted to the pair with both limbs first, as in ``acc + d``, and so is a
``long double``.

Setting ``CCCL_FPMP_EXPLICIT_CASTS=0`` restores the fully implicit model, which is worth
considering when ``fpmp2`` is being dropped into a large existing ``double`` codebase and the edit
churn matters more than the diagnostics. The conversion still takes the accurate two-limb path
when it is allowed through — the macro decides whether the conversion is written out, not how
precisely it is done.

``CCCL_FPMP_IMPLICIT_CONSTANTS=1`` is the narrower choice for the same migration. It keeps the
strict model and adds one implicit conversion, from a ``double`` the compiler knows the value of
to ``fp32mp2``, so that the literals and ``constexpr`` constants of the original code stay as
they are:

.. code-block:: cpp

   constexpr double pi = 3.14159265358979323846;

   fp32mp2 a = 0.1;                 // accepted: a literal
   fp32mp2 t[2] = {pi, 1.0 / 3.0};  // accepted: constant expressions
   fp32mp2 f(fp32mp2 x);
   fp32mp2 b = f(0.5);              // accepted: an argument is copy-initialized too
   a = 0.1;                         // accepted: assignment follows initialization

   fp32mp2 c = d;                   // rejected for a run-time double d
   a = d;                           // rejected as well
   fp32mp2 e = fp32mp2(d);          // write the cast, as without the macro
   a = fp32mp2(d);

The conversions from ``fp64mp2``, from 64-bit integers and from the 128-bit types stay explicit,
and so does the conversion of a run-time ``double``; the cast and mixed arithmetic (``x * d``)
take one as before. Assignment accepts what initialization accepts, a constant and not a run-time
``double``. The value is the one the cast gives. How strictly a run-time ``double`` is rejected
depends on the dialect:

- In C++20 the converting constructor is ``consteval`` where the compiler implements that
  (``__cpp_consteval``), so the conversion is a compile error wherever it is written, in host and
  in device code. A ``const double`` that is not ``constexpr`` is not a constant expression and is
  rejected as well. The conversion is always evaluated by the compiler, so its value is that of the
  cast in a constant expression, described above. nvcc before CUDA 13.5 and NVRTC before CUDA
  13.3 do not get the ``consteval`` constructor: nvcc 12.9 to 13.4 evaluate it inside an
  unevaluated operand, so ``cuda::std::is_convertible_v<double, fp32mp2>`` would not compile
  under a host GCC before 14, nor would a ``decltype`` of a call that converts a ``double``.
  MSVC does not get it either: under nvcc 13.5, MSVC 14.44 rejects ``fp32mp2 x = 0.1;`` as not a
  constant expression.
- C++17, a C++20 compiler without ``consteval``, nvcc before CUDA 13.5, NVRTC before CUDA 13.3,
  and MSVC cannot tell a constant from a run-time value in a conversion. GCC and Clang report a
  run-time ``double`` in optimized host code, which under
  nvcc includes ``__host__ __device__`` functions when the host pass is optimized (``-O1`` and
  up). An unoptimized build, a function compiled for the device only, and any other compiler
  accept the conversion silently. The check asks whether the optimizer knows the value, which is
  narrower than a constant expression: it also reports a call to a ``constexpr`` function that
  the optimizer does not fold, and any inexact constant arithmetic such as ``1.0 / 3.0`` under
  ``-frounding-math``. Naming the value fixes both: ``constexpr double third = 1.0 / 3.0;``. A
  project that ships as C++17 gets the language's check from one additional C++20 build.

The macro is off by default because it changes overload resolution. ``double`` becomes implicitly
convertible to ``fp32mp2``, so a call that resolved to another overload taking a type a ``double``
also converts to can become ambiguous. ``cond ? x : 0.1`` is ambiguous with it, since each
operand converts to the other's type; write ``cond ? x : fp32mp2(0.1)``. Generic code that asks
whether a ``double`` converts and then converts one at run time, as
``std::function<fp32mp2(double)>`` does with a callable returning ``double``, is told yes and then
fails to compile in C++20. Under ``CCCL_FPMP_EXPLICIT_CASTS=0`` the macro has no effect.

One form of initialization stays rejected: a braced list for the pair itself, as in
``fp32mp2 a = {0.1};`` or ``return {0.1};``. List-initialization considers the explicit
constructor as well and prefers it, which is ill-formed in a copy context. Drop the braces or
write the cast. Lists that initialize something else from constants, an array, an aggregate or a
``std::vector<fp32mp2>``, are accepted.

.. _libcudacxx-extended-api-fp-fpmp-level-change:

Changing the accuracy level
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Moving a value between accuracy levels is a conversion of its own, and always written out, in
both directions — the level is part of the type, and it selects the algorithms downstream
arithmetic will use, so it does not change by accident:

.. code-block:: cuda

    cuda::fp32mp2_low fast = ...;
    cuda::fp32mp2     safe(fast);      // explicit; renormalizes on the way

Conversion **out of** ``low`` renormalizes. The reason is the state ``low`` leaves its results
in: they can carry overlapping limbs, while the ``mid`` and ``high`` algorithms are written
against the non-overlap invariant on their inputs, and so are the math functions, which read a
``low`` argument as it arrives. Handing them an overlapping pair compiles without complaint and
quietly returns a worse answer, so the conversion repairs the invariant rather than leaving it to
be remembered. That makes the mixed-accuracy pattern — ``low`` for the
bulk of the work, a higher level across a critical stretch — correct as written.

The step is one ``fast_two_sum`` and it is exact, so it changes how the number is stored and
never the number itself. Conversions in the other direction, **into** ``low``, are a plain limb
copy: the pair already satisfies the invariant, and moving into ``low`` is a deliberate step into
the fast regime. Where a pure retag is wanted, with no arithmetic at all, construct from the
limbs instead — ``fp32mp2{x.hi(), x.lo()}``.

One consequence worth knowing: because the conversion out of ``low`` is arithmetic rather than a
copy, it is not usable in a constant expression, while the level changes that copy still are.

Operations
----------

Arithmetic ``+ - * /`` and unary negation, compound assignment, and all six comparisons.
``sqrt``, ``rsqrt``, ``fma`` and ``mad`` come with the core header. Mixed-type arithmetic works
directly, so an ``fpmp2`` combines with a built-in scalar without a cast on the scalar side.

With a scalar ``c`` that one limb holds exactly, ``x + c``, ``x - c``, ``c - x``, ``x * c`` and
``x / c`` skip the arithmetic on the zero low limb that converting ``c`` to a pair would add. The
sum is the same value as with the converted ``c``, at 10 instead of 20 instructions at ``high``;
the product takes 6 instructions instead of 8 at ``mid`` and 9 at ``high``, and its error stays
below ``2u²`` where the product with the converted ``c`` reaches ``3u²``; the quotient is the same
value, one instruction cheaper. The :ref:`error bounds <libcudacxx-extended-api-fp-fpmp-error-bounds>`
page lists each case.

.. _libcudacxx-extended-api-fp-fpmp-add-scaled:

``add_scaled(x, y, m)`` is ``x + m * y`` for a multiplier ``m`` whose products with the limbs of
``y`` are exact, which they are for 0, ±1 or any other power of two. It is the addition of the
level with the multiplier folded into its operations, so the product is never formed and the call
costs what ``x + y`` costs: 8, 11 and 20 instructions at ``low``, ``mid`` and ``high``, where
``x + y * m`` takes 11, 17 and 26. The result has the bits of the addition of ``x`` and the scaled
pair: those of ``x + y`` for ``m == 1``, those of ``x - y`` for ``m == -1``, and ``x`` itself for
``m == 0``, renormalized unless the level is ``low``. A multiplier known only at run time can
therefore stand for a branch — 1 for a term to add, 2 for one that counts twice, 0 for one to
leave out — and the threads of a warp stay on one path:

.. code-block:: cuda

    cuda::fp32mp2_low acc = ..., term = ...;
    float m = ...;                                                    // 0, 1 or 2, per thread

    acc = cuda::add_scaled(acc, term, m);                             // at the level of the type
    acc = cuda::add_scaled<cuda::fpmp2_accuracy::high>(acc, term, m); // this one step at high

The multiplier is a scalar that one limb holds exactly by its type: the limb type, ``float`` next
to an ``fp64mp2``, or an integer no wider than the limb's significand. A zero multiplier leaves
out a finite term only, since ``0 * inf`` is NaN. The exactness of the products is an assumption,
checked as those of the :ref:`error-free transformations <libcudacxx-extended-api-fp-fpmp-eft>` are:
in a build with the CCCL assertions on, and not otherwise. A multiplier that is not a power of two
can meet it as well, 1.5 for limbs with a bit to spare; the scaled pair of a normalized ``y`` can
then have limbs that overlap by less than a bit, a state the
:ref:`error bounds <libcudacxx-extended-api-fp-fpmp-error-bounds>` of the addition do not cover.
The bits are those of the addition everywhere but at the very top of the range, where the
:ref:`two forms <libcudacxx-extended-api-fp-fpmp-eft>` overflow an intermediate for different
operands.

.. _libcudacxx-extended-api-fp-fpmp-scale-exact:

``scale_exact(x, m)`` is its companion for a term that is not added at once: ``m * x`` for the
same multipliers, as the pair ``(m * x.hi(), m * x.lo())``. That is two instructions at every
level, where ``x * m`` takes 3 at ``low`` and 6 at ``mid`` and ``high``, because it cannot assume
that the products are exact. A multiplier of 0 zeroes the term, -1 negates it and 2 doubles it,
again without a branch:

.. code-block:: cuda

    cuda::fp32mp2_low term = ...;
    float m = ...;                           // 0, 1, -1 or 2, per thread

    term = cuda::scale_exact(term, m);

The result is exact, so there is no level to name, and nothing is renormalized. For 0, ±1 and the
other powers of two the limbs keep the relation they have, so a normalized pair stays normalized.
A pair whose ``hi`` is ``hi + lo`` rounded, the state every ``mid`` and ``high`` operation
returns, gets the bits of ``x * m`` at every level. Any other pair is left as it is, where
``x * m`` renormalizes it unless the level is ``low``. That is a pair whose limbs overlap, and
also a normalized one on the tie, with ``lo`` exactly half a unit in the last place of ``hi`` and
``hi + lo`` rounding to the neighbor of ``hi``, as
:ref:`fast_two_fma <libcudacxx-extended-api-fp-fpmp-eft>` can return: in ``float`` and with
``m == 1``, ``(1 + 2^-23, -2^-24)`` stays, where ``x * m`` gives ``(1, 2^-24)`` at ``mid`` and
``high``, the same value.

A multiplier that is not a power of two can meet the assumption as well, and scales the value as
exactly, but can leave the limbs of a normalized pair overlapping by less than a bit: in
``float``, ``(1, 1.5·2^-25)`` times 1.5 is ``(1.5, 1.125·2^-24)``, where ``x * m`` returns the
normalized ``(1.5 + 2^-23, -1.75·2^-25)`` at ``mid`` and ``high``. Call ``renormalize`` on such a
result before an operation that expects a normalized pair; ``x * m`` is the alternative at
``mid`` and ``high`` only, since at ``low`` it does not renormalize either. The multiplier and
the assumption on the products are those of ``add_scaled``, and so is the check.

``sqrt`` and ``rsqrt`` are kept as short as the arithmetic itself. ``sqrt(0)`` is ``0``, but
``rsqrt(0)`` is NaN rather than infinity, and both return NaN for ``+inf``, for a negative
argument and for NaN, at every accuracy level. In the ``low`` and default types they take no
branch and expect a positive, finite argument whose high limb is a normal number: on the device
both return NaN for a subnormal argument, and ``sqrt`` keeps
its accuracy down to a high limb of about ``2^-100`` for ``fp32mp2`` and ``2^-960`` for
``fp64mp2``; below that its residual term is subnormal and the error grows (11 u² at ``2^-108``
for ``fp32mp2``, 100 u² at ``2^-976`` for ``fp64mp2``). Code that can meet such arguments should
use a ``high`` type, or test for them
before the call and scale a subnormal or tiny argument by an even power of two ``2^(2k)`` around
it: the result of ``sqrt`` is then scaled back by ``2^-k``, that of ``rsqrt`` by ``2^k``. In the
``high`` types (``fp32mp2_high``, ``fp64mp2_high``) ``sqrt`` and ``rsqrt`` are a different kernel,
which adds the second-order term of its Newton step:
for ``fp32mp2`` within ``1.3u²`` and ``2.9u²``, ``4.2u²`` for ``rsqrt`` on the device, against
``2.5u²`` and ``4.7u²``, ``5.9u²`` on the device. For ``fp64mp2`` it is within ``0.5u²`` and ``2.8u²``
on the host and ``1.9u²`` and ``2.5u²`` on the device, against ``2.5u²`` and ``4.6u²`` on the host
and ``2.6u²`` and ``4.9u²`` on the device. The kernel costs about 13% (``sqrt``) and 18% (``rsqrt``) of
the throughput of the short kernel on a GPU for ``fp32mp2``, and about 33% and 21% for ``fp64mp2``.
The ``high`` types also take every positive, finite argument, on the host and on the device: one
whose high limb is below ``2^-96`` (``fp32mp2``) or ``2^-960`` (``fp64mp2``), a subnormal one
included, is scaled into the kernel's range and gets the kernel's accuracy, and a negative one
returns NaN like any other negative argument. The test and the branch for it cost ``fp32mp2`` a
further 5 to 10% (``sqrt``) and 10 to 16% (``rsqrt``) of the throughput of a loop of nothing but
the call, and ``fp64mp2`` nothing.
The math functions below return the C99 Annex F
values for infinities, NaN and arguments outside their domain, except for the sign of a zero
result, covered next.

The sign of zero is not tracked, by the arithmetic or by most math functions. A pair is stored
renormalized, and the renormalization adds the two limbs, which turns a ``-0`` high limb into
``+0``: every zero result of ``+``, ``-``, ``*`` and ``fma`` is ``+0``, including ``(-0) + (-0)``,
``(-0) * 1`` and ``x * (-0)``, where IEEE 754 gives ``-0``. A zero from ``/`` or from a math
function carries whichever sign its evaluation happens to leave. The exceptions that do follow C99
are the operations that act on the sign bit itself (unary negation, ``fabs``, ``copysign``,
construction from a built-in ``-0.0``), the rounding functions ``ceil``, ``floor``, ``trunc``,
``round``, ``rint``, ``nearbyint`` and the fraction of ``modf``, whose zero result carries the sign
of the argument on the host and the device alike, ``fmax`` and ``fmin``, which order ``-0``
below ``+0``, and ``nextafter``, which returns ``y`` when it equals ``x`` and gives a zero result
the sign of ``x``. For ``fp32mp2`` they also include ``sin``,
``tan`` and the sine of ``sincos``, ``sinpi`` and the sine of ``sincospi``, ``expm1``, ``log1p``,
``sinh``, ``tanh``, ``asinh``, ``atanh``, ``erf`` and ``erfinv``, which return a zero argument
unchanged, ``asin``, ``atan`` and ``atan2``, which answer a zero argument on entry (``asin(-0)``
and ``atan(-0)`` are ``-0``, and ``atan2`` reads the sign bit of a zero ``y``), ``sinpi`` at a
nonzero integer, whose zero has the sign of the argument, and ``cospi``, which is ``+0`` at every
half-integer. ``fp64mp2`` does the same for the functions it shares kernels with: ``sin``,
``tan`` and the sine of ``sincos``, ``expm1``, ``log1p``, ``sinh``, ``tanh``, ``asinh``,
``atanh``, ``asin``, ``atan`` and ``atan2``.
``signbit`` reports the high limb. Code that
distinguishes ``-0`` from ``+0`` anywhere else has to take the sign from the operands, before the
arithmetic.

``renormalize(x)`` restores the non-overlap invariant, ``|lo| <= ulp(hi)/2``, which ``low``
accuracy can leave broken and, at the other levels, only ``scale_exact`` with a multiplier that is
not a power of two; see :ref:`accuracy levels <libcudacxx-extended-api-fp-fpmp-accuracy>`
above. Converting up out of ``low`` applies it automatically, so the explicit call is for
repairing a value that stays at ``low`` accuracy, or such a scaled pair.

The rest of the math surface arrives with the same header. Much of it is implemented directly in
float-float arithmetic for ``fp32mp2``, with no FP64 operation anywhere, which is the point on
hardware where FP64 is rationed:

- **Exponentials and logarithms** — ``exp``, ``exp2``, ``exp10``, ``expm1``, ``log``, ``log2``,
  ``log10``, ``log1p`` (``expm1`` and ``log1p`` evaluate a Taylor series below ``2^-7`` in
  ``fp32mp2_high``, which keeps them within ``2.4u²`` and ``1.8u²`` there, against ``4.4u²`` and
  ``3.9u²`` at the other levels; the extra branch costs throughput on a GPU where a warp mixes
  arguments on both sides of ``2^-7``)
- **Powers and roots** — ``pow``, ``cbrt``, ``rcbrt``, alongside the ``sqrt`` and ``rsqrt``
  already named above
- **Distances and norms** — ``hypot``, ``rhypot``, ``norm3d``, ``norm4d``, ``rnorm3d``,
  ``rnorm4d``, for ``fp64mp2`` as well, where they carry both limbs (``fp32mp2_high`` computes
  the four norms through ``double``, within ``0.6u²``, where the pair kernel of the other levels,
  with no FP64 operation, errs by up to ``5.1u²``, and ``8.1u²`` for the reciprocals)
- **Trigonometric** — ``sin``, ``cos``, ``tan``, ``sincos``, ``asin``, ``acos``, ``atan``,
  ``atan2``, and the pi-scaled ``sinpi``, ``cospi``, ``sincospi``, which split the argument over the
  limb pair rather than reducing it against a radian multiple of pi. The radian reduction is exact
  (Payne-Hanek) from ``|x| >= 2^20`` on; below that a four-piece ``pi/2`` leaves the reduced
  argument an absolute error of about ``n * 2^-100`` for ``n = round(2x/pi)``, so the near-zero one
  of ``sin`` and ``cos`` loses relative accuracy within ``n * 2^-54`` of a multiple of ``pi/2`` (a
  few u² at ``2^-40`` from a multiple near ``10^5``, 300 u² at ``2^-53`` from ``161 pi/2``, up to
  ``10^6`` u² for the float pairs closest to a multiple near ``2^19``). ``sin``, ``cos``, ``tan``,
  ``sincos``, ``sinpi``, ``cospi`` and ``sincospi`` evaluate a longer kernel in ``fp32mp2_high``,
  whose largest error for the sine and the cosine is about a quarter below that of the shorter
  kernel of the other levels, and a third for ``sinpi`` and ``cospi``, whose shorter kernels are
  polynomials in the fraction of ``x`` itself and never multiply it by pi. ``asin``, ``acos``, ``atan`` and ``atan2`` have two kernels: a
  table-driven one in ``fp32mp2_low`` and the default level, and polynomial ones in
  ``fp32mp2_high``, 1 to 1.5 bits more accurate for two to three times the instructions; the
  special values are the same at every level
- **Hyperbolic** — ``sinh``, ``cosh``, ``tanh``, ``asinh``, ``acosh``, ``atanh`` (``sinh`` and
  ``cosh`` stay finite up to ``|x| = 89.416``, where ``exp`` alone overflows from ``88.723``, and
  in ``fp64mp2`` up to ``710.476`` against ``709.783``;
  ``sinh``, ``tanh`` and ``atanh`` have a second ``fp32mp2`` kernel in ``fp32mp2_high``, with about
  half the worst-case error of the faster one the other levels share)
- **Error functions** — ``erf``, ``erfc``, ``erfcx``, ``erfinv``, ``erfcinv`` (``erfc`` and
  ``erfcx`` have a more accurate and slower kernel in ``fp32mp2_high``, with about half the error
  of the other levels for ``|x| >= 1/2``, and so does ``normcdf``)
- **Rounding, magnitude and scaling** — ``ceil``, ``floor``, ``trunc``, ``round``, ``fabs``,
  ``ldexp``, ``scalbn``, and ``nextafter``, exact on the limbs of both types. It returns the
  value next to ``x`` toward ``y`` among the values that a normalized pair can hold. The step
  moves the low limb to the limb next to it, so ``nextafter(1, 2)`` is ``(1, d)`` with ``d`` the
  ``denorm_min`` of the limb type, ``2^-149`` for ``fp32mp2`` and ``2^-1074`` for ``fp64mp2``.
  That is far below ``epsilon()``, the spacing at 1 of the numbers of ``digits`` significand
  digits that ``numeric_limits`` describes, and below the rounding error of the arithmetic. Use
  ``nextafter`` for the adjacent value, as in a strict bound, and a multiple of ``epsilon()``
  for a perturbation at the working precision. ``max()`` is the value next to the infinity.
  With ``--use_fast_math`` the device reads a subnormal ``float`` as zero. The result is then
  the adjacent value for normalized ``fp32mp2`` operands only: a pair that is not normalized,
  which ``fp32mp2_low`` can hold, is brought to that form in ``float`` arithmetic, where a
  subnormal limb is lost, so the step from ``(0, d)`` toward 1 returns ``d``, the value of that
  pair. And the step from an ``fp32mp2`` whose low limb is zero is lost in the next comparison
  or arithmetic operation
- **Minimum, maximum, difference and remainder** — ``fmin``, ``fmax``, ``min``, ``max``,
  ``fdim``, ``fmod``, ``remainder`` (in ``fp32mp2_high``, ``fmod``, ``remainder`` and ``remquo``
  reduce sparse pairs, whose tail sits far below the head, exactly and return the nearest pair to
  the remainder, as long as the divisor fits in 126 bits of the frame both operands are read in,
  which starts at the lowest set bit of either one: in ``fmod(2^100 + 2^-120, 2^100)`` the
  dividend's tail puts that bit at ``2^-120``, where the divisor spans 221 bits and the call is
  past the limit; the other levels compute on the pair rounded to 53 significant bits, as a
  ``double`` would. The ``fp64mp2`` ``remquo`` is a ``double`` fallback on the pair rounded to
  ``double``, not exact on the pair)
- **Probability** — ``normcdf``, ``normcdfinv``, and ``icdf`` for ``fp32mp2`` only, which turns a 32- or 64-bit
  uniform integer into a Gaussian variate. Taking an integer rather than a pair, it is the one
  function here that ADL cannot find, so it has to be written ``cuda::icdf(bits)``, and its
  accuracy level is a defaulted template parameter rather than a deduced one
- **Special** — ``boys_f0``, the zeroth-order Boys function, for arguments ``a >= 0``. A negative
  argument is outside the domain the kernels cover: they extrapolate there, with a relative error
  of ``2e-13`` at ``-0.25`` that grows to ``4%`` at ``-8``, and return ``+inf`` below ``-94``

In ``fp32mp2`` the exact operations — ``rint``, ``nearbyint``, ``lrint``, ``lround``, ``llrint``,
``llround``, ``copysign``, ``scalbln``, ``frexp``, ``modf``, ``logb``, ``ilogb``, ``nextafter``,
``remquo`` and the classification predicates — are written directly on the two float limbs, with
no FP64 arithmetic: an exact operation is exact however it is written, and the limb pair is the
cheapest place to write it. ``lrint``, ``lround``, ``llrint`` and ``llround`` pass a NaN, an
infinity and a value outside the integer type to the ``double`` function of the platform, so that
the argument keeps the value the platform reports for it; where ``long`` has 32 bits, ``lrint``
and ``lround`` round the pair to a ``double`` for that. In both types ``rint``, ``nearbyint``,
``lrint`` and ``llrint`` round to the nearest integer with ties to even, and do not follow a
rounding direction that a host program sets with ``fesetround``. Like the rest of the pair
arithmetic, they are exact only where the limb arithmetic rounds to nearest, which device code
always does; see :ref:`error-free transformations <libcudacxx-extended-api-fp-fpmp-eft>`.
The remaining names are present with the same signatures, but implemented generically rather than
through a dedicated float-float path: ``tgamma``, ``lgamma``, and the Bessel family ``j0``, ``j1``,
``jn``, ``y0``, ``y1``, ``yn``, ``cyl_bessel_i0`` and ``cyl_bessel_i1``, which evaluate through
the backend covered in the next section.

The predicates come in two spellings. ``fpmp_isfinite``, ``fpmp_isinf``, ``fpmp_isnan`` and
``fpmp_signbit`` are always available, while the standard names ``isfinite``, ``isinf``, ``isnan``
and ``signbit`` are exposed only where the platform has not already claimed them as macros, so the
prefixed forms are the portable choice.

Beyond the arithmetic, both types overload ``atomicAdd`` and ``atomicSub`` (``fp32mp2`` through
64-bit ``atomicCAS``, ``fp64mp2`` through 128-bit ``atomicCAS``, which needs compute capability
9.0 or later), and the warp shuffles ``__shfl_sync``, ``__shfl_up_sync``, ``__shfl_down_sync`` and
``__shfl_xor_sync`` on sm_70 and later. Volatile objects are supported as storage only — loads,
stores, copies and reading ``hi()``/``lo()``, with a bit-preserving round-trip and trivial
copyability retained. A volatile lvalue is not an operand: arithmetic takes ``const fpmp2&``, so
compute on a non-volatile copy and store the result back, exactly as the compiler does for a
built-in ``volatile double``.

.. _libcudacxx-extended-api-fp-fpmp-eft:

Error-free transformations
--------------------------

The pair arithmetic is built from a few primitives that return one hardware operation together
with its rounding error. They are available as functions, for code that keeps its own
``(hi, lo)`` accumulators or wants a step that the pair operators do not offer. Each takes
limbs, ``float`` or ``double``, and returns the pair of that limb type: ``hi()`` is the
operation rounded once, and ``lo()`` is the rounding error of that operation.

.. code-block:: cuda

    float a = ..., b = ...;

    cuda::fp32mp2 s = cuda::two_sum(a, b);     // s.hi() == a + b rounded, s.hi() + s.lo() == a + b
    cuda::fp32mp2 p = cuda::two_prod(a, b);    // p.hi() == a * b rounded, p.hi() + p.lo() == a * b

.. list-table::
   :widths: 25 16 14 11 34
   :header-rows: 1

   * - **Function**
     - ``hi()``
     - ``lo()``
     - **Operations**
     - **Requires**

   * - ``two_sum(a, b)``
     - ``fl(a + b)``
     - exact
     - 6
     - nothing

   * - ``fast_two_sum(a, b)``
     - ``fl(a + b)``
     - exact
     - 3
     - ``a == 0``, or the exponent of ``a`` not below that of ``b``

   * - ``two_prod(a, b)``
     - ``fl(a * b)``
     - exact
     - 2
     - nothing

   * - ``two_sum_scaled(a, b, m)``
     - ``fl(a + m * b)``
     - exact
     - 6
     - ``m * b`` exact: ``m`` is 0, ±1 or another power of two

   * - ``fast_two_fma(x, y, s)``
     - ``fl(x * y + s)``
     - rounded once
     - 3
     - ``fl(x * y + s) - s`` exact: the sum within a factor of two of ``s``

``fl`` is the rounding of the limb format to nearest, ties to even, and *exact* means that
``hi() + lo()`` is the mathematical result, with nothing lost. ``two_sum`` and ``two_prod``
assume nothing of their operands. The other three save operations by assuming something of
theirs, and return a wrong ``lo()`` where the assumption does not hold.

The sums are exact only when the limb arithmetic rounds to nearest. Device code always does, and
so does the host unless the program sets another rounding direction with ``fesetround``. Under
such a direction ``two_sum``, ``fast_two_sum`` and ``two_sum_scaled`` return a wrong ``lo()`` for
some operands, and the pair arithmetic built on them can return wrong results. ``two_prod`` stays
exact.

``fast_two_sum`` takes half the operations of ``two_sum`` when the operand with the larger
exponent is known and comes first. ``|a| >= |b|`` is enough but more than is needed: equal
exponents come in either order, so ``fast_two_sum(1.25f, 1.75f)`` is as exact as the reverse,
and a zero ``a`` may precede any ``b``. With the operands the other way round the error is
lost, for most values: ``fast_two_sum(1.0f + 0x1p-23f, 4.0f)`` returns ``(5, 0)`` where the
sum is ``5 + 2^-23``.

``two_sum_scaled`` is a ``two_sum`` of ``a`` and ``m * b`` that never forms the product: the
multiplier goes into the two ``fma`` operations the transformation is written with, so it
costs nothing.
It is exact when ``m * b`` is, which holds for ``m`` of 0, ±1 or any other power of two. With
``m == 1`` the result is that of ``two_sum(a, b)`` to the bit, and with ``m == 0`` it is
``(a, 0)``. That makes a multiplier known only at run time free in an accumulation, where it
can stand for a branch. The pair addition built on it is
:ref:`add_scaled <libcudacxx-extended-api-fp-fpmp-add-scaled>`; ``two_sum_scaled`` is the step
for code that builds its own. A zero multiplier leaves out a finite term only: ``0 * inf`` is
NaN, here as anywhere.

``fast_two_fma`` adds a product to ``s`` in three operations, where a ``two_prod`` followed by
a ``fast_two_sum`` takes five. It is the step of a sum of products. Its assumption is that
``hi() - s`` is exact, which holds for ``s == 0`` and wherever the sum stays within a factor
of two of ``s``; a product of at most half the magnitude of ``s`` ensures that. The error of an
``fma`` can need two limbs, so ``lo()`` is that error rounded to one: ``hi() + lo()`` is within
``u·|lo()|`` of ``x * y + s``, which is ``u²`` of the result, and equal to it where the error
fits. Rounded, ``lo()`` can reach exactly half a unit in the last place of ``hi()``, which a
normalized pair allows; ``hi() + lo()`` in one limb is then not always ``hi()``.
In an accumulation the assumption is met by starting the accumulator on a seed that
keeps every partial sum in one binade, and taking the seed off at the end:

.. code-block:: cuda

    // The sum of n products, each below 4 in magnitude, n at most 64: every partial sum is
    // within 256 of the seed, 1.5 * 2^10, and so in [2^10, 2^11).
    const float seed = 1536.0f;
    float acc  = seed;
    float tail = 0.0f;
    for (int i = 0; i < n; ++i)
    {
      const auto r = cuda::fast_two_fma(x[i], y[i], acc);
      acc = r.hi();
      tail += r.lo();
    }
    cuda::fp32mp2 sum = cuda::two_sum(acc - seed, tail);

The functions take no ``fpmp2`` argument, so the accuracy level of the result cannot be deduced
from one. It is a template parameter that defaults to the default level:
``cuda::two_sum(a, b)`` returns an ``fp32mp2`` or an ``fp64mp2``, and
``cuda::two_sum<cuda::fpmp2_accuracy::low>(a, b)`` an ``fp32mp2_low``. The limbs are the same
whatever the level, and the pair is normalized, so it is a valid operand at any of them; name
the level of the values it is going to meet, since two levels do not mix in one expression.
Taking built-in arguments only, the functions are not found by argument-dependent lookup
either, and are written with the namespace. The limbs have to be of one type: a ``float`` and
a ``double``, or an integer, are not converted.

The three assumptions can be checked. A build with the CCCL assertions on —
``-DCCCL_ENABLE_ASSERTIONS``, which a debug build implies (``_DEBUG`` or ``DEBUG``, and
``nvcc -G`` for device code) — stops at a call that breaks one, on the host and on the device.
A build without them has no test at all and such a call returns its wrong ``lo()`` silently.
``fast_two_sum`` is tested on the exponents, with a subnormal number taking the exponent of the
smallest normal one; ``two_sum_scaled`` on ``m * b`` being exact, whatever ``m`` is;
``fast_two_fma`` on ``hi() - s`` being exact. Operands that are not finite are never reported:
the result is not finite either, and neither is the ``lo()`` of a ``hi()`` that overflows.

The range of the limb sets two more limits. At its very top, an intermediate of ``two_sum`` or
``two_sum_scaled`` can overflow although the sum does not, and ``lo()`` is then not finite
beside a finite ``hi()``. That takes ``a`` in ``two_sum``, or ``m * b`` in ``two_sum_scaled``, to
be the largest finite number in magnitude, as in ``two_sum(-FLT_MAX, 0x1.8p104f)``. The pair
operations inherit the limit, each from its transformation: ``x + y`` where ``x.hi()`` is that
number, ``add_scaled(x, y, m)`` where ``m * y.hi()`` is. Such operands are the one place where
``add_scaled(x, y, 1)`` and ``x + y`` do not have the same bits: one returns a pair that is not
finite where the other returns the sum. Below the range, a product
whose error has bits under the smallest subnormal number loses them, which for ``two_prod``
means products under about ``2^-103`` for ``float`` and ``2^-970`` for ``double``. The check of
an exact product is that error, so it misses one that underflows to zero:
``two_sum_scaled(a, 0x1p-149f, 0.5f)`` passes although the product rounds to zero.

.. _libcudacxx-extended-api-fp-fpmp-math-accuracy:

Math function accuracy
----------------------

How much precision a math function actually delivers depends on the type. Every dedicated
``fp32mp2`` implementation is pure float-float with no FP64 operations, which is the point on
FP64-throttled hardware; the one exception is the four norms in ``fp32mp2_high``, which go through
``double``. ``fp32mp2`` is never limited by its backend: functions without a
dedicated implementation evaluate in ``double`` and split into the pair, and binary64 already
carries more significand than a float pair holds.

``fp64mp2`` is the different case, because a double pair asks for more precision than binary64
can express. ``sqrt``, ``rsqrt``, ``fdim``, ``hypot``, ``rhypot`` and the four norms are
double-double kernels, which carry both limbs in every build. So are the exponentials, logarithms,
cube roots, trigonometric and hyperbolic functions listed in the table: the kernels of ``fp32mp2``
with ``double`` limbs (``cbrt`` has a kernel of its own, which returns the cube root of a cube
exactly),
measured within a few ``u²`` (``u = 2⁻⁵³``) of the exact result on the host and the device
alike, for results whose two limbs are normal numbers. The exact operations are exact without a
backend, except ``remquo``, which rounds the pair to ``double`` first. The other functions need a binary128 backend to be evaluated in. By
default, whether one is active is decided per compilation pass:

.. list-table::
   :widths: 34 22 22 22
   :header-rows: 1

   * - **Function class**
     - ``fp32mp2``
     - ``fp64mp2``\ **, binary128**
     - ``fp64mp2``\ **,** ``double``

   * - Exact operations and predicates
     - exact
     - exact; ``binary64`` for ``remquo``
     - exact; ``binary64`` for ``remquo``

   * - ``sqrt``, ``rsqrt``, ``fdim``, ``hypot``, ``rhypot``, the norms
     - float-float; ``double`` for the four norms in ``fp32mp2_high``
     - double-double
     - double-double

   * - ``exp``, ``exp2``, ``exp10``, ``expm1``, ``log``, ``log2``, ``log10``, ``log1p``, ``cbrt``,
       ``rcbrt``, ``sin``, ``cos``, ``tan``, ``sincos``, ``asin``, ``acos``, ``atan``, ``atan2``,
       ``sinh``, ``cosh``, ``tanh``, ``asinh``, ``acosh``, ``atanh``
     - float-float
     - double-double
     - double-double

   * - Other transcendentals with a binary128 backend
     - float-float
     - binary128
     - binary64

   * - ``erf``, ``erfc``, ``normcdf``
     - float-float
     - binary64
     - binary64

   * - Functions with no binary128 backend
     - float-float
     - binary64
     - binary64

``binary64`` in an ``fp64mp2`` column means only the high limb carries information and ``lo`` is
zero: a correctly formed double-double holding no more than a ``double`` would. That is the one
case where the type promises more than the function delivers, so it is worth knowing which column
applies. A host-only compilation takes the binary128 column wherever ``__float128`` is available;
a CUDA translation unit takes it in the device pass only, and only on architectures that can run
``fp128``, so the two halves of one program can differ. Setting
``CCCL_FPMP_FP128_MATH_FALLBACK=1`` puts both on the quad path, at the cost of a quad-precision
math dependency on hosts that need one.

.. seealso::
   :doc:`Full fpmp specification <fpmp_spec>` — the measured accuracy, special-value behavior and
   performance of every function, per type and accuracy level, which this page does not repeat.

.. _libcudacxx-extended-api-fp-fpmp-performance:

Measured performance
--------------------

The figures below come from a midpoint-rule π integration — 2\ :sup:`26` terms, five arithmetic
operations per term, no memory traffic worth speaking of — so they price arithmetic pipelines
rather than bandwidth, and every type runs identical code. "Correct digits" means correct decimal
digits of the computed integral, with every step carried out in the type being measured, the
sequential reduction of the 131072 per-thread partials included: what is reported is therefore what
a program written in that type costs end to end, not the loop in isolation. Native ``double`` is
measured in the same run, as the baseline each row is reported against.

.. seealso::
   :ref:`fpmp examples <libcudacxx-extended-api-fp-fpmp-example>` — the program behind these
   figures, which selects the type it measures from the build line.

**Below** ``double``\ **, where FP64 throughput is rationed.** On these parts native FP64 runs at a
small fraction of FP32, and a float pair rides the units that are plentiful. Accuracy is a property
of the arithmetic rather than of the GPU — the three parts below agree on it to the last digit
reported — so it is one column for all of them:

.. list-table::
   :widths: 22 16 21 21 20
   :header-rows: 1

   * - **Type**
     - **Correct digits**
     - **RTX 6000 Ada**
     - **RTX PRO 6000 Blackwell**
     - **B300**

   * - ``float``
     - 3.1
     - 28.2×
     - 25.4×
     - 32.3×

   * - ``fp32mp2``, ``low``
     - 9.5
     - **15.8×**
     - **11.5×**
     - **16.0×**

   * - ``fp32mp2``, ``mid``
     - 12.0
     - **9.9×**
     - **8.6×**
     - **10.8×**

   * - ``fp32mp2``, ``high``
     - 12.7
     - **6.1×**
     - **5.5×**
     - **6.7×**

   * - ``double``
     - 14.8
     - 1.0×
     - 1.0×
     - 1.0×

Each GPU column is speed relative to native ``double`` on that part, which is why the ``double``
row reads 1.0× in all of them. A float pair lands within three digits of ``double`` at several
times its throughput, and the three levels do separate here — but they separate very unevenly, and
the shape of that is worth reading rather than the numbers alone.

The large step is from ``low`` to ``mid``: 2.5 digits, for 1.6× the time. It is not cancellation
that does it, since every term of this integrand is positive. It is that ``low`` is the one level
that omits the closing renormalization, so its two limbs are free to overlap, and the overlap
compounds along a chain of 131072 additions until part of the trailing limb is no longer carrying
information. ``mid`` and ``high`` both restore the invariant on every operation, and neither drifts.

The step from ``mid`` to ``high`` is small by comparison — 0.7 digits, for another 1.6× — and that
is what to expect on a sum of same-signed values. Both levels normalize; what ``high`` adds is the
recovery of the rounding error committed when the two trailing limbs are added, and that error only
grows into the result when something amplifies it. Cancellation is the usual amplifier and there is
none here, so ``high`` collects a fraction of a digit. On a computation that does cancel, the same
0.7 digits can be several. Which is the reason to measure a given computation rather than to assume
from a table, and the reason the program linked above takes its type from the build line.

Plain ``float`` is not an alternative, and not merely because it is 11.7 digits behind here. Its
accuracy gets *worse* as terms are added — 5.2 digits at 2\ :sup:`20` against 2.8 at
2\ :sup:`28` — so the extra work buys less answer rather than more. With 24 significand bits it can
neither place the grid points at that spacing nor carry the sum across that many additions.
``double`` holds near 14 digits over the same range. That divergence is the wall these types exist
to get past.

**Above** ``double``\ **.** The same program run with ``fp64mp2`` reaches 17.2 digits where
``double`` reaches 14.8, and takes roughly five times ``double``'s time on all three parts above: a
pair operation is a run of operations on the limbs, and on these parts those are the rationed FP64
ones.
The digits past ``double`` are therefore bought at a real price, unlike the ones below it, and how
bearable that price is follows from the FP64 throughput underneath. Where FP64 runs at full rate the
comparison that matters is against software binary128, and the :doc:`specification <fpmp_spec>` has
it per function: on B200 a ``mid`` addition is 7.8× faster than software binary128 and division
17.8×, while on B300 binary128 is 1.4–4× faster than ``fp64mp2`` operation for operation.

Optimization guide
------------------

``fp32mp2`` pays for its digits in FP32 instructions and wins only where FP64 is rationed;
``fp64mp2`` pays in FP64 instructions and wins only where FP64 runs at full rate. Past that first
decision, what a kernel gets out of either type depends on where its conversions sit, which accuracy
level each step runs at, and whether its reductions go through atomics. The
:ref:`FP optimization guide <libcudacxx-extended-api-fp-optimization-guide-fpmp>` covers those
choices for both types, with per-operation costs, and its opening section on
:ref:`choosing the type <libcudacxx-extended-api-fp-optimization-guide-choosing>` places ``fpmp``
against the other components.

References
----------

The arithmetic implements these algorithms:

1. **Dekker, T. (1971)** "A floating-point technique for extending the available precision",
   *Numerische Mathematik* 18, 224–242.
   `DOI: 10.1007/BF01397083 <https://doi.org/10.1007/BF01397083>`__
2. **Karp, A. H., & Markstein, P. (1997)** "High Precision Division and Square Root",
   *ACM TOMS* 23(4), 561–589.
   `DOI: 10.1145/279232.279237 <https://doi.org/10.1145/279232.279237>`__
3. **Thall, A.** "Extended-Precision Floating-Point Numbers for GPU Computation".
   `PDF <http://andrewthall.org/papers/df64_qf128.pdf>`__
4. **Nagai et al. (2008)** "Fast Quadruple Precision Arithmetic Library on Parallel Computer
   SR11000/J2", *ICCS '08*.
5. **Ogita, T., Rump, S. M., & Oishi, S. (2005)** "Accurate Sum and Dot Product",
   *SIAM J. Sci. Comput.* 26(6), 1955–1988.
