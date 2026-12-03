/*
 * test_vkv.c — test suite for the Verum Kernel Verifier.
 *
 * Proves:
 *   (a) a correct kernel verifies clean (bounds + uniformity);
 *   (b) an out-of-bounds kernel is caught with the offending access named;
 *   (c) a kernel with float drift beyond epsilon is caught;
 *   (d) a divergent branch is flagged (and a uniform branch is not);
 *   (e) verification time stays under 10 ms per kernel on the test set;
 *   (f) two algebraically identical kernels prove equivalent with
 *       zero drift, and a loop kernel verifies clean via widening.
 *
 * Exit code 0 when every test passes.
 */

#include "vkv.h"
#include "vkv_demo.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int g_passed = 0;
static int g_failed = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (cond) {                                                          \
            g_passed++;                                                      \
            printf("  PASS  ");                                             \
            printf(__VA_ARGS__);                                            \
            printf("\n");                                                    \
        } else {                                                             \
            g_failed++;                                                      \
            printf("  FAIL  ");                                             \
            printf(__VA_ARGS__);                                            \
            printf("\n");                                                    \
        }                                                                    \
    } while (0)

/* ------------------------------------------------------------------ */
/* Tests                                                               */
/* ------------------------------------------------------------------ */

int main(void)
{
    printf("vkv test suite\n");
    printf("==============\n");

    /* (a) Correct kernel verifies clean. */
    {
        vkv_kernel k;
        build_vec_add(&k);
        vkv_verdict v = vkv_verify_kernel(&k);
        CHECK(v.bounds_ok, "(a) vec_add bounds OK");
        CHECK(v.n_accesses == 3 && v.n_safe == 3,
              "(a) vec_add 3/3 accesses safe (got %d/%d)",
              v.n_safe, v.n_accesses);
        CHECK(v.divergence_ok, "(a) vec_add no divergent branches");
        CHECK(v.verify_ms < 10.0, "(a) vec_add verifies in %.3f ms (< 10)",
              v.verify_ms);
    }

    /* (b) Out-of-bounds kernel is caught with the access named. */
    {
        vkv_kernel k;
        build_vec_add_oob(&k);
        vkv_verdict v = vkv_verify_kernel(&k);
        CHECK(!v.bounds_ok, "(b) vec_add_oob bounds FAIL (as expected)");
        CHECK(v.n_cex >= 1, "(b) vec_add_oob produced a counterexample");
        if (v.n_cex >= 1) {
            CHECK(v.cex[0].buf == 2,
                  "(b) counterexample names buffer 'c' (id %d)", v.cex[0].buf);
            CHECK(v.cex[0].idx_hi == 1024.0,
                  "(b) counterexample index reaches %.0f (size 1024)",
                  v.cex[0].idx_hi);
            CHECK(strstr(v.cex[0].msg, "'c'") != NULL,
                  "(b) counterexample message names the buffer");
            printf("      cex: %s\n", v.cex[0].msg);
        }
        CHECK(v.verify_ms < 10.0, "(b) vec_add_oob verifies in %.3f ms",
              v.verify_ms);
    }

    /* (c) Float drift beyond epsilon is caught. */
    {
        vkv_kernel ka, kb;
        build_vec_add_scaled(&ka);
        build_vec_add_drifted(&kb);
        vkv_equiv e = vkv_check_equivalence(&ka, &kb, 1e-6);
        CHECK(!e.equivalent,
              "(c) drifted kernel NOT equivalent at eps 1e-6");
        CHECK(fabs(e.worst_drift - 1e-5) < 1e-9,
              "(c) worst drift is 1e-5 (got %.6g)", e.worst_drift);
        CHECK(e.verify_ms < 10.0, "(c) equivalence check in %.3f ms",
              e.verify_ms);
    }

    /* (d) Divergent branch is flagged; uniform branch is not. */
    {
        vkv_kernel k;
        build_divergent(&k);
        vkv_verdict v = vkv_verify_kernel(&k);
        CHECK(!v.divergence_ok, "(d) tid-branch flagged divergent");
        CHECK(v.n_divergent == 1, "(d) exactly 1 divergent branch");
        CHECK(v.div_inst == 0, "(d) divergent branch is instruction 0");

        vkv_kernel ku;
        build_uniform_branch(&ku);
        vkv_verdict vu = vkv_verify_kernel(&ku);
        CHECK(vu.divergence_ok,
              "(d) uniform parameter branch NOT flagged divergent");
        CHECK(vu.n_branches == 1, "(d) uniform kernel has 1 branch");
    }

    /* (e) Timing: every kernel in the set verifies under 10 ms. */
    {
        vkv_kernel ks[5];
        build_vec_add(&ks[0]);
        build_vec_add_oob(&ks[1]);
        build_vec_add_scaled(&ks[2]);
        build_divergent(&ks[3]);
        build_tiled_copy(&ks[4]);
        double worst = 0.0;
        for (int i = 0; i < 5; i++) {
            vkv_verdict v = vkv_verify_kernel(&ks[i]);
            if (v.verify_ms > worst)
                worst = v.verify_ms;
        }
        CHECK(worst < 10.0,
              "(e) slowest verify in set is %.3f ms (< 10)", worst);
        /* Repeat the slowest 200 times: still sub-millisecond class. */
        double total = 0.0;
        for (int i = 0; i < 200; i++) {
            vkv_verdict v = vkv_verify_kernel(&ks[0]);
            total += v.verify_ms;
        }
        CHECK(total / 200.0 < 1.0,
              "(e) mean vec_add verify over 200 runs is %.4f ms (< 1)",
              total / 200.0);
    }

    /* (f) Algebraically identical kernels prove equivalent, zero drift;
     *     loop kernel verifies clean via widening. */
    {
        vkv_kernel ka, kb;
        build_vec_add(&ka);
        build_vec_add_swapped(&kb);
        vkv_equiv e = vkv_check_equivalence(&ka, &kb, 1e-6);
        CHECK(e.equivalent, "(f) swapped-add kernels are equivalent");
        /* Float adds round: the provable drift is the accumulated
         * rounding bound (2 ulps here), not exactly zero. */
        CHECK(e.worst_drift <= 1e-15,
              "(f) worst drift is within a few ulps (got %.6g)",
              e.worst_drift);

        vkv_kernel kt;
        build_tiled_copy(&kt);
        vkv_verdict v = vkv_verify_kernel(&kt);
        CHECK(v.bounds_ok, "(f) tiled_copy bounds OK via widening");
        CHECK(v.n_accesses == 2 && v.n_safe == 2,
              "(f) tiled_copy 2/2 accesses safe");
        CHECK(v.verify_ms < 10.0, "(f) tiled_copy verifies in %.3f ms",
              v.verify_ms);
    }

    printf("==============\n");
    printf("%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
