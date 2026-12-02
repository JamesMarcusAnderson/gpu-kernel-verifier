/*
 * vkv_verify.c — public verification entry points.
 *
 * vkv_verify_kernel: bounds safety + warp uniformity for one kernel,
 * with wall-clock timing.
 *
 * vkv_check_equivalence: bounded numerical equivalence of two
 * kernels. Both kernels are interpreted under one shared symbol
 * table, so identical loads (same buffer, same index expression)
 * map to the same symbol and cancel exactly in the output
 * difference. What remains is the true drift plus the accumulated
 * float rounding-error bounds.
 */

#define _POSIX_C_SOURCE 199309L

#include "vkv.h"
#include "vkv_internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

static double vkv_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1.0e6;
}

static void vkv_rep_init(vkv_verdict *rep)
{
    memset(rep, 0, sizeof(*rep));
    rep->bounds_ok = 1;
    rep->divergence_ok = 1;
    rep->div_inst = -1;
}

vkv_verdict vkv_verify_kernel(const vkv_kernel *k)
{
    vkv_verdict rep;
    vkv_rep_init(&rep);

    double t0 = vkv_now_ms();
    vkv_ctx ctx;
    vkv_state st;
    vkv_interpret(k, &ctx, &st, &rep);
    double t1 = vkv_now_ms();
    rep.verify_ms = t1 - t0;
    return rep;
}

vkv_equiv vkv_check_equivalence(const vkv_kernel *a, const vkv_kernel *b,
                                double epsilon)
{
    vkv_equiv res;
    memset(&res, 0, sizeof(res));
    res.epsilon = epsilon;
    res.worst_drift = INFINITY;

    if (a->nparams != b->nparams) {
        snprintf(res.msg, sizeof(res.msg),
                 "kernels declare different parameter counts (%d vs %d)",
                 a->nparams, b->nparams);
        return res;
    }
    if (a->out < 0 || b->out < 0) {
        snprintf(res.msg, sizeof(res.msg),
                 "both kernels must declare an output tmp");
        return res;
    }

    double t0 = vkv_now_ms();

    /* One shared symbol table for both kernels: identical loads
     * cancel exactly in the output difference. */
    vkv_ctx ctx;
    vkv_verdict rep_a, rep_b;
    vkv_rep_init(&rep_a);
    vkv_rep_init(&rep_b);
    vkv_state st_a, st_b;
    memset(&st_a, 0, sizeof(st_a));
    memset(&st_b, 0, sizeof(st_b));

    vkv_ctx_init(&ctx, a, &rep_a);
    vkv_exec(&ctx, a, &st_a);
    ctx.rep = &rep_b;
    vkv_exec(&ctx, b, &st_b);

    double t1 = vkv_now_ms();
    res.verify_ms = t1 - t0;

    if (!st_a.defined[a->out] || !st_b.defined[b->out]) {
        snprintf(res.msg, sizeof(res.msg),
                 "output tmp is not defined on all paths in one kernel");
        return res;
    }

    vkv_affine diff = vkv_affine_diff(&ctx, &st_a.tmps[a->out],
                                      &st_b.tmps[b->out]);
    double worst = fmax(fabs(diff.lo), fabs(diff.hi));
    res.worst_drift = worst;
    res.equivalent = (worst <= epsilon);
    snprintf(res.msg, sizeof(res.msg),
             "worst-case |out_a - out_b| in [%.6g, %.6g], "
             "epsilon %.6g -> %s",
             diff.lo, diff.hi, epsilon,
             res.equivalent ? "EQUIVALENT" : "DRIFT");
    return res;
}
