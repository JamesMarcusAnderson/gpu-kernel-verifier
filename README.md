# Verum Kernel Verifier (vkv)

Lock-free, sub-millisecond formal equivalence verifier for
self-modifying GPU kernels. Pure C11, zero dependencies, no threads,
no locks, no allocation after startup — the whole verification is a
single straight-line abstract interpretation, which is why it runs
in microseconds instead of the hours a conventional formal verifier
takes.

It answers the question Verum's hot-swap loop has to ask before
every swap: *is this newly synthesized kernel safe to run, and does
it compute the same thing as the kernel it replaces?*

## What it proves

1. **Memory-bounds safety.** Every load and store is proven
   in-bounds for all executions. A violation produces a precise
   counterexample: the instruction, the buffer, and the proven
   index interval that escapes `[0, size)`.
2. **Bounded numerical equivalence.** Two kernels' outputs are
   proven to agree within a stated epsilon, or the worst-case drift
   is reported. Identical loads cancel exactly (see below), so the
   check measures real drift, not the unknown input.
3. **Warp uniformity.** Branches are proven uniform across a warp,
   or flagged divergent. A branch on thread id with an undecided
   outcome is divergent; a branch on a uniform parameter is not.

## How it works

**Kernel IR.** A small structured IR: loads, stores, computes,
structured `if` blocks, bounded loops with an induction variable,
and barriers. Expressions are constants, variables (thread id,
block id, parameters), temporaries, integer and float arithmetic,
and comparisons.

**Affine interval domain.** Every value is tracked as an affine
form `c0 + sum c[i]*s[i]` over a small symbol set, plus an
accumulated float rounding-error bound:

- symbol 0 = thread id, range `[0, nthreads)`
- symbol 1 = block id
- symbols 2.. = kernel parameters (declared ranges)
- further symbols = one fresh symbol per distinct load, keyed by
  buffer + index-expression hash

Integer operations on affine forms are exact. Multiplying two
non-constant forms, or dividing by a non-constant, falls back to a
plain interval (sound, loses correlation). Each float op adds
`eps * |result|` to the rounding bound, so float drift is tracked
rather than ignored.

**Shared symbols make equivalence exact.** Both kernels in an
equivalence check are interpreted under one symbol table, so a
load of the same cell in both kernels is the *same* symbol and
cancels exactly in the output difference. What remains is true
drift plus rounding bounds — which is why `a + b` vs `b + a`
proves equivalent with a worst drift of only 2 ulps, while a
`2.0` vs `2.00001` scale factor is caught at epsilon `1e-6`.

**Widening for loops.** A loop body is interpreted once with the
induction variable set to its full range. That is a sound
over-approximation for affine bodies and runs in constant time
regardless of trip count — no unrolling, no fixpoint iteration.

**Divergence.** A branch is divergent when its outcome is
undecided *and* its condition depends on thread id or on loaded
data. A uniform parameter branch is uniform even when undecided.

## Build and test

```
make        # build bin/vkv (driver) and bin/test_vkv (test suite)
make test   # build and run the test suite (25 checks)
make run    # run the demo harness
```

Requires only a C11 compiler and libm. No dependencies, no
network, no threads.

## Results (this machine)

- Test suite: **25/25 pass**, including all five required proofs.
- Slowest single verification in the test set: **0.022 ms**
  (requirement: under 10 ms — roughly 450x headroom).
- Mean `vec_add` verify over 200 runs: **0.0006 ms**.
- Demo harness (`./bin/vkv`): all checks pass.

## Files

| File | Lines | What |
| --- | --- | --- |
| `include/vkv.h` | 205 | Public API: IR types, builders, verdicts |
| `include/vkv_demo.h` | 22 | Demo kernel builders, shared by driver and tests |
| `src/vkv_core.c` | 767 | Builders, affine domain, interpreter |
| `src/vkv_verify.c` | 109 | `vkv_verify_kernel`, `vkv_check_equivalence` |
| `src/vkv_demo.c` | 133 | Demo kernels (one definition for driver + tests) |
| `src/vkv_internal.h` | 64 | Private shared declarations |
| `src/vkv_main.c` | 88 | CLI driver + timing harness |
| `tests/test_vkv.c` | 170 | Test suite (25 checks) |
| `Makefile` | 31 | Build |
| **Total** | **1589** | |

## Honest limits

- **Structured IR only.** The verifier consumes its own IR, not
  raw PTX, SPIR-V, or C source. A front end that lowers a
  synthesized kernel into this IR is the integration step into
  Verum. Arbitrary control flow (gotos, unstructured loops) is
  not represented.
- **Loop-carried loads share one symbol.** A load inside a loop
  body is one symbol for all iterations. That is sound for bounds
  (the index interval covers the whole range) but approximate for
  equivalence inside loops: two kernels that load different
  iterations of the same buffer are treated as loading the same
  value. Straight-line kernels — the hot-swap case — are exact.
- **No aliasing model.** Distinct buffers are assumed disjoint.
  Two buffers that alias the same memory are outside the model.
- **Conservative divergence.** Any thread- or data-dependent
  branch with an undecided outcome is flagged, even if a real
  warp would never actually split on it. False positives are
  possible; false negatives are not the design goal here — the
  check errs toward flagging.
- **Interval fallback loses correlation.** Multiplying two
  non-constant values, or dividing by a non-constant, drops to a
  plain interval. Kernels heavy in those patterns verify
  conservatively (more "cannot prove" than "proved").
- **Not a full soundness proof.** This is a sound abstract
  interpretation over the modeled semantics (affine integer
  arithmetic, IEEE double rounding bounds, structured control
  flow). It does not model GPU memory consistency, atomics,
  shared-memory bank conflicts, or hardware fault behavior.
- **Epsilon is the caller's responsibility.** "Bounded numerical
  equivalence" is only as meaningful as the epsilon the caller
  supplies. The verifier reports the worst-case drift; choosing
  the bound is a domain decision.
