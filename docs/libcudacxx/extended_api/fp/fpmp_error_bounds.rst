.. _libcudacxx-extended-api-fp-fpmp-error-bounds:

Error Bounds for the Basic Operations
=====================================

..
   Maintainer note. The "proven" constants were checked against the theorem statements:
   JMP17 Thm 2.2 (DWPlusFP, 2u^2), Thm 3.1 (AccurateDWPlusDW, 3u^2/(1-4u)), Table 1; MR22
   Prop. 2.2, Thms 2.7-2.9 and Table 1 (DWTimesDW1 tightened to 5u^2 under ties-to-even).
   The operation sequences in fpmp_impl_muladd.h were compared line by line with Algorithms
   4, 5, 6 and 7 of JMP17. "Derived" and "measured" entries are this document's own.

This page states what the ``fpmp2`` arithmetic guarantees, operation by operation. Each
bound is given in units of ``u²``, where ``u`` is the unit roundoff of the limb format,
because that is the natural scale of a double-word result: the limbs hold ``2p`` bits, and
the best any pair operation can do is a few units in the last of them.

.. list-table::
   :widths: 16 20 22 22 20
   :header-rows: 1

   * - **Type**
     - ``u``
     - ``u²``
     - ``3u²``
     - **A bound of** ``c·u²`` **means**

   * - ``fp32mp2``
     - 2\ :sup:`-24` ≈ 6.0e-8
     - 2\ :sup:`-48` ≈ 3.6e-15
     - 1.1e-14 (46.4 bits)
     - ``48 - log₂ c`` correct bits

   * - ``fp64mp2``
     - 2\ :sup:`-53` ≈ 1.1e-16
     - 2\ :sup:`-106` ≈ 1.2e-32
     - 3.7e-32 (104.4 bits)
     - ``106 - log₂ c`` correct bits

Conventions
-----------

- The error of an operation is ``|computed - exact| / |exact|`` (relative) or
  ``|computed - exact|`` (absolute), where *computed* is the exact real value ``hi + lo`` of
  the result pair and *exact* is the mathematically exact result for the exact real values
  of the operands. Nothing is rounded to a single ``float`` or ``double`` on the way.
- Operands are **normalized** pairs, ``|lo| <= ulp(hi)/2`` — the state every ``mid`` and
  ``high`` operation leaves its result in. The ``low`` level does not normalize; see
  :ref:`below <libcudacxx-extended-api-fp-fpmp-error-bounds-low>`.
- No overflow and no underflow occurs in either limb, in the operands, the result or the
  intermediates, and no operand is a NaN or an infinity. Behaviour on special values is in
  the :ref:`specification <libcudacxx-extended-api-fp-fpmp-spec-special-values-legend-floating-point>`.
- The bounds are *first order*: terms in ``u³`` and beyond are dropped where the source
  does so, and shown where the source keeps them.
- Host and device run the same operation sequences, and differ only in the seed that starts
  the ``div``, ``sqrt`` and ``rsqrt`` iterations: the device uses the approximate reciprocal
  and reciprocal-square-root instructions (good to ``2^-22`` for ``fp32mp2`` and to ``2^-20``
  for ``fp64mp2``, which takes one or two more single-limb steps to make up for it) and the host
  an exact division. One Newton step leaves about ``(3/2)·ε²`` of a seed error ``ε``, which at
  double-word precision is visible: a 1u seed leaves 1.5u², a 1.5u seed 3.4u², a 2u seed 6.5u².
  ``sqrt`` and ``rsqrt`` therefore correct their seed in single limbs before the low limb is
  formed, and ``div`` corrects its quotient with a residual, so that the seed's accuracy does
  not enter. The ``fp64mp2`` division seed falls back to the correctly rounded reciprocal where
  the divisor or its reciprocal is not a normal number. Where the sides differ, the tables quote
  the larger figure.

The bounds
----------

*Status* says where a bound comes from: **proven** — a published theorem about the same
operation sequence, formally verified in Coq by Muller and Rideau; **derived** — first-order
error accounting over the sequence as implemented, not formally verified; **measured** — no
proof, the figure is the largest error seen. *Measured* columns give the largest relative
error observed, in units of ``u²``, over 2\ :sup:`24` operands from each operation's working
range on the device (the runs that feed the specification) and 2\ :sup:`24` per regime on the
host against binary128 — whichever of the two is larger.

.. list-table::
   :widths: 17 9 26 11 19 9 9
   :header-rows: 1

   * - **Operation**
     - **Level**
     - **Bound**
     - **Status**
     - **Holds for**
     - ``fp32mp2``
     - ``fp64mp2``

   * - ``x += c``, ``x + c``, ``x - c`` (scalar ``c`` held exactly by one limb)
     - all
     - relative ≤ ``2u²`` (asymptotically optimal)
     - proven [JMP17]_ Thm 2.2, [MR22]_
     - all operands, cancellation included
     - 2.0
     - 2.0

   * - ``x + y``, ``x - y``
     - ``high``
     - relative ≤ ``3u²/(1 - 4u) < 3u² + 13u³`` (asymptotically optimal)
     - proven [JMP17]_ Thm 3.1, [MR22]_ Prop. 2.2
     - all operands, cancellation included
     - 2.8
     - 2.0

   * - ``x + y``, ``x - y``
     - ``low``, ``mid``
     - absolute ≤ ``4u²·(|x| + |y|)`` (Dekker); ``3u²·(|x| + |y|)`` to first order, hence relative ≤ ``3u²`` when ``x`` and ``y`` have the same sign
     - Dekker 1971 as quoted in [JMP17]_; first-order constant derived
     - the absolute form always; the relative form only without cancellation
     - 2.4 [#same]_
     - 2.6 [#same]_

   * - ``x * y``
     - ``low``
     - relative ≤ ``6u²``
     - derived
     - all operands
     - 5.0 [#host]_
     - 3.9 [#host]_

   * - ``x * y``
     - ``mid``
     - relative ≤ ``6u²`` to first order
     - derived; measures as Algorithm 10 of [JMP17]_, for which [MR22]_ Thm 2.7 proves ``5u²``
     - all operands
     - 5.0 [#host]_
     - 5.0 [#host]_

   * - ``x * y``
     - ``high``
     - relative ≤ ``5u²`` to first order
     - derived
     - all operands
     - 4.0 [#host]_
     - 4.0 [#host]_

   * - ``x * c`` (scalar ``c`` held exactly by one limb)
     - all
     - relative ≤ ``2u²`` to first order
     - derived
     - all operands
     - 1.98 [#host]_
     - 1.99 [#host]_

   * - ``fma(x, y, z)``
     - ``low``, ``mid``
     - absolute ≤ ``9u²·(|x·y| + |z|)`` to first order; relative ≤ ``9u²`` when ``x·y`` and ``z`` have the same sign
     - derived
     - the absolute form always; the relative form only without cancellation
     - 5.0 [#same]_
     - 5.0 [#same]_

   * - ``fma(x, y, z)``
     - ``high``
     - absolute ≤ ``6u²·(|x·y| + |z|)``; relative ≤ ``6u²`` when ``x·y`` and ``z`` have the same sign
     - derived
     - as above
     - 3.0 [#same]_
     - 3.2 [#same]_

   * - ``x / y``
     - ``low``
     - —
     - measured
     - all operands
     - 14.1
     - 9.2

   * - ``x / y``
     - ``mid``, ``high``
     - —
     - measured
     - all operands
     - 7.1
     - 6.6

   * - ``sqrt(x)``
     - ``low``, ``mid``
     - —
     - measured
     - ``x > 0``
     - 2.8
     - 2.6 [#seed]_

   * - ``sqrt(x)``
     - ``high``
     - —
     - measured
     - ``x > 0``
     - 1.3
     - 1.9 [#high]_

.. [#host] Measured on the host against an exact reference, the error accumulated from
   error-free transforms, over ``5·10⁷`` normalized operand pairs from random and structured
   regimes plus a hill-climbing search for the worst case.
.. [#same] Largest relative error over operands that do not cancel. Under cancellation the
   relative error of these operations is unbounded (next section); their absolute error stays
   within the stated absolute bound — the largest observed is in the
   :ref:`regime table <libcudacxx-extended-api-fp-fpmp-error-bounds-regimes>` below.
.. [#seed] Measured against MPFR over 2\ :sup:`22` operands in each of three ranges, the widest
   spanning 200 binades: 2.6 on the device and 2.5 on the host. Both types take their Newton
   step on the exact residual and refine the reciprocal root once more before forming the low
   limb, so the seed's accuracy does not show. ``rsqrt`` of the ``low`` and ``mid`` types stays
   within 5.9 (``fp32mp2``) and 4.9 (``fp64mp2``) on the device, and within 4.7 and 4.6 on the
   host. The specification's own tables predate these kernels.
.. [#high] ``sqrt`` and ``rsqrt`` of a ``high`` type add the second-order term of their Newton
   step, which removes the seed floor described in *Conventions*. Unlike the short kernels they
   also take operands below ``2^-96`` (``fp32mp2``) or ``2^-960`` (``fp64mp2``), subnormal ones
   included, which all but the ``fp64mp2`` ``rsqrt`` scale into the kernel's range behind a
   branch; that one takes them as they are. The figures hold there
   too, except that the ``fp32mp2`` ``sqrt`` reaches 1.5 for an operand whose low limb is exactly
   half an ulp of its high limb, which is common once the low limb is subnormal. The ``fp32mp2``
   ``sqrt`` rounds its remainder and its
   correction once each, which keeps it within three operations of the short kernel: 1.26 on
   the host and on the device, whose results differ in the last bit for 7% of the operands,
   against a reference with a 64-bit significand over 2\ :sup:`21` to 2\ :sup:`23` operands in
   each of six ranges. The ``fp64mp2`` ``sqrt``
   carries both rounding errors: measured against MPFR over 2\ :sup:`18` operands per range,
   the figure is the device's, which takes its reciprocal square root as the seed without
   refining it; the host stays within 0.5. ``rsqrt(x)`` at ``high`` stays within 2.9 on the host
   and 4.2 on the device for ``fp32mp2``, against 4.7 and 5.9 for its short kernel. For ``fp64mp2``
   it stays within 2.8 and 2.5, against 4.6 and 4.9, over 2\ :sup:`22` operands in each of three
   ranges against MPFR.

``low`` and ``mid`` addition, ``low`` and ``mid`` ``fma``, and multiplication by a one-limb
scalar at every level compute the *same value*; the normalizing levels additionally normalize it, which is exact, so they share a bound
and differ only in the state of the result. Division by a one-limb scalar gives the value of
``x / y`` with ``y = (c, 0)``, one operation cheaper. ``add_scaled(x, y, m)`` returns, at each
level, the bits of ``x + y'`` for the pair ``y' = (m·y_hi, m·y_lo)``, which is ``m·y`` exactly
under its assumption that both products are exact; the bounds of ``x + y`` at that level are
therefore its bounds, with ``m·y`` in the place of ``y``, as long as ``y'`` is normalized as ``y``
is. A multiplier of 0, ±1 or another power of two keeps it so; any other multiplier with exact
products can leave its limbs overlapping by less than a bit, which the bounds do not cover.
``scale_exact(x, m)`` returns that scaled pair itself, ``(m·x_hi, m·x_lo)``, and has no error
under the same assumption; it is normalized on the same condition. The division and square-root sequences (Nagai et al. 2008
and Karp-Markstein 1997 iterations) have no published analysis; double-word divisions with
proven bounds exist ([JMP17]_ Algorithm 18, ``9.8u²`` at 31 operations) but are not the ones
implemented.

.. _libcudacxx-extended-api-fp-fpmp-error-bounds-eft:

The error-free transformations
------------------------------

The :ref:`functions on limbs <libcudacxx-extended-api-fp-fpmp-eft>` are the building blocks of
the operations above, and four of the five have no error to bound: ``hi() + lo()`` is the
exact result of the operation on the limbs. What they have instead is a condition.

.. list-table::
   :widths: 24 30 30 16
   :header-rows: 1

   * - **Function**
     - **Error of** ``hi() + lo()``
     - **Holds for**
     - **Status**

   * - ``two_sum(a, b)``
     - none
     - all operands
     - proven, Knuth's 2Sum

   * - ``fast_two_sum(a, b)``
     - none
     - ``a == 0``, or the exponent of ``a`` not below that of ``b``
     - proven, Dekker's Fast2Sum

   * - ``two_prod(a, b)``
     - none
     - all operands
     - proven, 2MultFMA

   * - ``two_sum_scaled(a, b, m)``
     - none
     - ``m * b`` exact
     - derived

   * - ``fast_two_fma(x, y, s)``
     - absolute ≤ ``u·|lo()|``, which is ``u²`` of the result; none where the error of the
       ``fma`` fits one limb
     - ``fl(x * y + s) - s`` exact
     - derived

As everywhere on this page, no limb and no intermediate overflows; and the error of a product
does not underflow, which takes a product of at least ``2^-103`` for ``float`` and ``2^-970`` for
``double``. In ``two_sum`` and ``two_sum_scaled`` an intermediate overflows where the result does
not only at the very top of the range: the first intermediate is within half an ulp of ``a``,
respectively of ``m * b``, so it takes that operand to be the largest finite number in magnitude.

``two_sum_scaled`` is the 2Sum of ``a`` and the number ``c = m * b``, in which each of the two
operations that read ``c`` is an ``fma``: ``fl(a + c)`` is ``fma(b, m, a)``, and
``fl(c - b')`` is ``fma(b, m, -b')``. Both are the 2Sum's own operations as long as ``c`` is a
limb, that is, as long as ``m * b`` is exact, and the proof of the 2Sum carries over unchanged.
A power of two for ``m`` is the case where that holds for every ``b``.

``fast_two_fma`` is the Fast2Sum of ``s`` and the unrounded product, again with an ``fma`` for
each of the two operations that read it. With ``s' = fl(x * y + s)``, the middle step computes
``s' - s``. Where that difference is exact, the last ``fma`` rounds ``x * y - (s' - s)``,
which is the error ``x * y + s - s'`` of the first one; hence one rounding, of a quantity no
larger than half a unit in the last place of ``s'``. The difference is exact for ``s == 0``,
and by Sterbenz's lemma whenever ``s'`` has the sign of ``s`` and is within a factor of two of
it, which ``|x * y| <= |s| / 2`` ensures. The ordering of exponents that is enough for the
Fast2Sum is not enough here: a product can cancel ``s`` down to bits that lie below the last
place of ``s' - s``, which a single limb ``b`` cannot do. Where the difference is not exact,
``lo()`` is off by its rounding error.

Why some bounds are absolute: cancellation
------------------------------------------

A double-word addition computes the sum of the high limbs exactly, then adds the low limbs
with one or two roundings. Those roundings are small compared with the *operands* — a few
``u²`` of ``|x| + |y|`` — but when ``x`` and ``y`` nearly cancel, the *result* is far smaller
than the operands, and an error that is tiny against ``|x| + |y|`` can be the whole result.
The default addition commits its roundings before it knows whether the high limbs cancelled,
so its relative error has no bound at all — [JMP17]_ exhibits operands for which it equals 1,
a result with no correct digit, and its recommendation is to use this algorithm only when both
operands are known to have the same sign. The ``high`` level orders the work so that the
error is committed against the result, which is what its unconditional ``3u²`` buys.

The same happens to ``fma`` at every level. Its residual, the exact error of the hardware
``fma(x_hi, y_hi, z_hi)``, is recovered from pieces whose roundings are relative to
``|x·y|`` and ``|z|``, not to ``x·y + z``. When ``x·y ≈ -z`` there is no level that restores a
relative guarantee; the absolute bound is the statement, and it is still a few ``u²`` of the
larger operand.

Concretely, with ``fp32mp2``: take ``x = (1, -2⁻²⁴)`` and ``y = (-1 + 2⁻²³, -2⁻²⁶ + 2⁻⁴⁹)``,
both normalized pairs. The high limbs cancel to ``2⁻²³``, the exact sum is
``1.5·2⁻²⁵ + 2⁻⁴⁹``, and the default addition returns ``1.5·2⁻²⁵`` exactly: the ``2⁻⁴⁹`` was
rounded away when the low limbs were added, before the cancellation was known. That is a
relative error of ``4.0e-8``, about 25 correct bits from a format that carries 46, and well
inside the absolute bound (``2⁻⁴⁹`` against ``3u²·(|x| + |y|) ≈ 2⁻⁴⁵``).
``add<fpmp2_accuracy::high>(x, y)`` returns ``(1.5·2⁻²⁵, 2⁻⁴⁹)``, the exact sum. If a
difference in your code can cancel and its relative accuracy matters, compute it at ``high``;
the cost is a few extra FP32 operations on that one step, as
:ref:`Accuracy levels <libcudacxx-extended-api-fp-fpmp-accuracy>` shows.

.. _libcudacxx-extended-api-fp-fpmp-error-bounds-regimes:

Measured maxima by operand regime
---------------------------------

The device figures above cover each operation's working range. The table below separates
the operand regimes the bounds distinguish, measured on the host against a binary128
reference, 2\ :sup:`24` operands per cell; *same* has operands of one sign, *random*
independent signs, *cancel* forces ``y = -x·(1 ± 2⁻ᵏ)`` for ``k`` up to ``2p``. Relative
errors are over ``|exact|``, absolute ones over ``|x| + |y|`` (``|x·y| + |z|`` for ``fma``).

.. list-table::
   :widths: 16 8 10 10 11 12 10 10 11 12
   :header-rows: 2

   * - **Operation**
     - **Level**
     - ``fp32mp2`` relative
     -
     -
     - absolute
     - ``fp64mp2`` relative
     -
     -
     - absolute
   * -
     -
     - same
     - random
     - cancel
     - any regime
     - same
     - random
     - cancel
     - any regime
   * - ``x + y``
     - ``low``
     - 2.4
     - unbounded
     - unbounded
     - 2.5
     - 2.6
     - unbounded
     - unbounded
     - 2.6
   * - ``x + y``
     - ``mid``
     - 2.4
     - unbounded
     - unbounded
     - 2.5
     - 2.6
     - unbounded
     - unbounded
     - 2.6
   * - ``x + y``
     - ``high``
     - 1.9
     - 2.5
     - 2.4
     - 1.9
     - 1.9
     - 2.4
     - 2.3
     - 1.9
   * - ``x += c``
     - ``low``
     - 1.0
     - 2.0
     - 2.0
     - 1.0
     - 1.0
     - 2.0
     - 1.9
     - 1.0
   * - ``x += c``
     - ``mid``
     - 1.0
     - 2.0
     - 2.0
     - 1.0
     - 1.0
     - 2.0
     - 1.9
     - 1.0
   * - ``x += c``
     - ``high``
     - 1.0
     - 2.0
     - 2.0
     - 1.0
     - 1.0
     - 2.0
     - 1.9
     - 1.0
   * - ``fma(x, y, z)``
     - ``low``
     - 4.8
     - unbounded
     - unbounded
     - 4.8
     - 5.0
     - unbounded
     - unbounded
     - 5.0
   * - ``fma(x, y, z)``
     - ``mid``
     - 4.8
     - unbounded
     - unbounded
     - 4.8
     - 5.0
     - unbounded
     - unbounded
     - 5.0
   * - ``fma(x, y, z)``
     - ``high``
     - 2.9
     - unbounded
     - unbounded
     - 2.9
     - 3.2
     - unbounded
     - unbounded
     - 3.2

Relative errors in units of ``u²``; *unbounded* marks cells above 10³ ``u²``, where the
maximum is set by how close to total the cancellation drawn happened to be, not by the
arithmetic. The multiplicative operations have a single regime and appear in the main table
only.

.. _libcudacxx-extended-api-fp-fpmp-error-bounds-low:

The ``low`` level, and composing operations
-------------------------------------------

Every bound assumes normalized operands. A ``low`` result is not normalized — its limbs may
overlap — and feeding it to a further operation weakens that operation's bound by roughly
the overlap: an input with ``|lo| ≤ k·u·|hi|`` instead of ``u·|hi|`` scales the ``u²``
constants of the next operation by about ``k``. The ``fp32mp2_low`` functions ``expm1``,
``log``, ``log2``, ``log10``, ``log1p``, ``sinh``, ``tanh``, ``asinh``, ``acosh`` and ``atanh``
renormalize an argument with ``|lo| > 2^-20·|hi|`` themselves, because their kernels take the
size of the argument, and with it the domain test, from the high limb, which a cancellation can
leave at zero: ``(2^24, 0.25) - 2^24`` is ``(0, 0.25)``. ``cosh`` renormalizes such an argument
too, because its reduction subtracts a multiple of its step from the high limb, which is exact
only where that limb is close to the value: ``(2^25, 2 - 2^25)`` is ``2``. ``exp``, ``exp2`` and
``exp10`` need no such step: they take the size of the argument and the multiple of their
reduction from the sum of the limbs. The ``fp32mp2_low`` functions ``sin``, ``cos``, ``tan``,
``sincos``, ``sinpi``, ``cospi``, ``sincospi``, ``asin``, ``acos`` and ``atan`` take an argument
with a zero high limb for its low limb, as ``atan2`` does for its operands at every level. The
``fp64mp2_low`` functions ``expm1``, ``log``, ``log2``, ``log10``, ``log1p``, ``sin``, ``cos``,
``tan``, ``sincos``, ``asin``, ``acos``, ``atan``, ``atan2``, ``sinh``, ``cosh``, ``tanh``,
``asinh``, ``acosh`` and ``atanh`` renormalize every argument that is not normalized, so an
overlap of any size leaves their accuracy as it is. A pair of finite limbs that sum to an
infinity is left as it is at both ``low`` types. The other ``fp64mp2`` functions add the limbs
of their argument, except for those named next. ``rhypot``,
``norm3d``, ``norm4d``, ``rnorm3d``, ``rnorm4d``, ``frexp``, ``ilogb``, ``logb``, and the
``fp64mp2`` ``cbrt``, ``rcbrt`` and ``hypot`` read a ``low`` operand whose low limb is the larger
one in magnitude with its limbs exchanged. That covers a zero high limb, a high limb far below
the low one, and an infinity in the low limb alone.
``sqrt``, ``rsqrt``, and the ``fp32mp2`` ``cbrt``, ``rcbrt``, ``hypot``, ``pow`` and ``fmod``
take the special cases and the size of their argument from the high limb alone: renormalize
such an argument before the call. Below the
threshold the domain of a function is decided on the high limb, except for ``acosh``, which
decides ``x < 1`` on both limbs.
Over a long ``low`` chain the overlap grows
with the chain, which is why ``renormalize()`` exists and why converting a ``low`` value to
``mid`` or ``high`` restores the invariant (:ref:`changing the accuracy level
<libcudacxx-extended-api-fp-fpmp-level-change>`). The
:ref:`fpmp2_stat <libcudacxx-extended-api-fp-fptool-stat>` types measure the overlap on real
data.

Errors of successive operations add to first order: a sequence of ``n`` operations with
constants ``c₁ … cₙ`` has relative error at most ``(c₁ + … + cₙ)·u²`` as long as no step
cancels and every input is normalized. A step that cancels contributes its *absolute* bound
to the running error, which is what makes the relative error of a long computation depend
on the data rather than on the operation count.

How the figures were obtained
-----------------------------

The *measured* columns come from the same harness that produces the per-function tables of
the :ref:`specification <libcudacxx-extended-api-fp-fpmp-spec-measured-accuracy-legend>`:
2\ :sup:`24` random operands per test over the operation's working range (and 2\ :sup:`32`
structured bit patterns, whose maxima are dominated by subnormal operands and are not quoted
here), compared with a quad-precision reference computed on the device. For ``fp64mp2`` the
reference is binary128, which carries seven more bits than the pair; its own rounding puts an
uncertainty of about one percent on the ``fp64mp2`` figures. Nothing on this page comes from a
formal verification of the CCCL sources themselves: *proven* means the operation sequence is
the one the cited theorem is about. Where the literature gives the worst constructible case —
``2u²`` for the accumulate, ``3u²`` for the ``high`` addition, ``4.986u²`` for the multiply at
``p = 24`` — the device maxima above sit within a few percent of it, which is as close as random
sampling gets to inputs that have to be built by hand.

.. [JMP17] M. Joldes, J.-M. Muller, V. Popescu, *Tight and rigorous error bounds for basic
   building blocks of double-word arithmetic*, ACM Transactions on Mathematical Software
   44(2), 2017.
.. [MR22] J.-M. Muller, L. Rideau, *Formalization of double-word arithmetic, and comments on
   "Tight and rigorous error bounds for basic building blocks of double-word arithmetic"*,
   ACM Transactions on Mathematical Software 48(1), 2022.

Further background: T. J. Dekker, *A floating-point technique for extending the available
precision*, Numer. Math. 18, 1971 (the error-free transformations); D. E. Knuth, *The Art of
Computer Programming*, vol. 2, *Seminumerical Algorithms* (the 2Sum); T. Ogita, S. M. Rump,
S. Oishi, *Accurate sum and dot product*, SIAM J. Sci. Comput. 26(6), 2005 (the 2Mult with an
``fma``); S. Boldo, J.-M. Muller,
*Exact and approximated error of the FMA*, IEEE Trans. Computers 60(2), 2011 (the residual
the ``fma`` levels recover); A. H. Karp, P. Markstein, *High-precision division and square
root*, ACM TOMS 23(4), 1997 and T. Nagai et al., *Fast quadruple precision arithmetic library
on parallel computer SR11000/J2*, ICCS 2008 (the ``div`` and ``sqrt`` iterations).
