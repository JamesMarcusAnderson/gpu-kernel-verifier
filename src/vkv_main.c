/*
 * vkv_main.c — command-line driver and timing harness.
 *
 * Builds a small set of representative kernels, runs the full
 * verification (bounds + divergence) and the equivalence checker on
 * them, and prints a verdict report with wall-clock timings.
 *
 * Usage: vkv
 *   No arguments: verify the built-in demo kernels and report.
 *   Exit code 0 when every kernel verifies within 10 ms, else 1.
 *
 * This is a demonstration harness. The verifier itself is the
 * library in vkv_core.c / vkv_verify.c; a real integration would
 * feed it kernels produced by Verum's hot-swap loop.
 */

#include "vkv.h"
#include "vkv_demo.h"

#include <stdio.h>

/* ------------------------------------------------------------------ */
/* Reporting                                                           */
/* ------------------------------------------------------------------ */

static void print_verdict(const char *name, const vkv_verdict *v)
{
    printf("kernel %-18s bounds %s (%d/%d accesses safe)",
           name, v->bounds_ok ? "OK " : "FAIL", v->n_safe, v->n_accesses);
    if (!v->bounds_ok) {
        for (int i = 0; i < v->n_cex && i < VKV_MAX_CEX; i++)
            printf("\n    counterexample: %s", v->cex[i].msg);
    }
    printf("\n    divergence %s (%d branches, %d divergent)",
           v->divergence_ok ? "OK " : "FAIL",
           v->n_branches, v->n_divergent);
    if (!v->divergence_ok)
        printf(" first at instruction %d", v->div_inst);
    printf("\n    verify time %.3f ms  %s\n",
           v->verify_ms, v->verify_ms < 10.0 ? "under 10 ms" : "OVER 10 ms");
}

int main(void)
{
    int failures = 0;
    vkv_kernel k1, k2, k3, k4, k5, k6;

    printf("vkv — Verum Kernel Verifier (pure C11, zero dependencies)\n");
    printf("==========================================================\n");

    build_vec_add(&k1);
    vkv_verdict v1 = vkv_verify_kernel(&k1);
    print_verdict(k1.name, &v1);
    if (!v1.bounds_ok || !v1.divergence_ok || v1.verify_ms >= 10.0)
        failures++;

    build_tiled_copy(&k5);
    vkv_verdict v5 = vkv_verify_kernel(&k5);
    print_verdict(k5.name, &v5);
    if (!v5.bounds_ok || !v5.divergence_ok || v5.verify_ms >= 10.0)
        failures++;

    build_divergent(&k6);
    vkv_verdict v6 = vkv_verify_kernel(&k6);
    print_verdict(k6.name, &v6);
    if (v6.divergence_ok || v6.verify_ms >= 10.0)
        failures++; /* this kernel is expected to be flagged */

    build_vec_add_swapped(&k2);
    vkv_equiv e1 = vkv_check_equivalence(&k1, &k2, 1e-6);
    printf("equivalence %-18s vs %-18s: %s (worst drift %.6g, %.3f ms)\n",
           k1.name, k2.name, e1.msg, e1.worst_drift, e1.verify_ms);
    if (!e1.equivalent || e1.verify_ms >= 10.0)
        failures++;

    build_vec_add_scaled(&k3);
    build_vec_add_drifted(&k4);
    vkv_equiv e2 = vkv_check_equivalence(&k3, &k4, 1e-6);
    printf("equivalence %-18s vs %-18s: %s (worst drift %.6g, %.3f ms)\n",
           k3.name, k4.name, e2.msg, e2.worst_drift, e2.verify_ms);
    if (e2.equivalent || e2.verify_ms >= 10.0)
        failures++; /* drift of 1e-5 must be caught at eps 1e-6 */

    printf("==========================================================\n");
    printf(failures == 0 ? "ALL DEMO CHECKS PASSED\n"
                         : "%d DEMO CHECK(S) FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
