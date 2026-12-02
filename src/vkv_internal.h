/*
 * vkv_internal.h — private shared declarations for the verifier core.
 * Not installed, not part of the public API.
 */

#ifndef VKV_INTERNAL_H
#define VKV_INTERNAL_H

#include "vkv.h"

/* Affine form: c0 + sum c[i]*s[i], plus a float rounding-error bound. */
typedef struct {
    double c0;
    double c[VKV_MAX_SYMS];
    double err;
    int    valid;   /* 0 = interval-only fallback */
    double lo;      /* cached interval bound */
    double hi;
} vkv_affine;

typedef struct {
    unsigned long long key;
    double lo;
    double hi;
    int    used;
} vkv_sym;

typedef struct {
    vkv_sym syms[VKV_MAX_SYMS];
    int     nsyms;
    int     nparams;
    long long nthreads;
    vkv_verdict *rep;
} vkv_ctx;

typedef struct {
    vkv_affine tmps[VKV_MAX_TMPS];
    int        defined[VKV_MAX_TMPS];
    int        dep_tid[VKV_MAX_TMPS];
    int        dep_load[VKV_MAX_TMPS];
} vkv_state;

/* Interpret a whole kernel into a fresh state, filling the report. */
void vkv_interpret(const vkv_kernel *k, vkv_ctx *ctx, vkv_state *st,
                   vkv_verdict *rep);

/* Execute a kernel under an already-initialized context (used by the
 * equivalence checker so two kernels share one symbol table). */
void vkv_exec(vkv_ctx *ctx, const vkv_kernel *k, vkv_state *st);

/* Initialize a context for a kernel (reserved symbols: tid, bid,
 * parameters). Does not clear an existing symbol table. */
void vkv_ctx_init(vkv_ctx *ctx, const vkv_kernel *k, vkv_verdict *rep);

/* Evaluate one expression under an abstract state. */
vkv_affine vkv_eval(vkv_ctx *ctx, const vkv_kernel *k,
                    const vkv_state *st, int ei);

/* Exact affine difference (x - y), used by the equivalence checker.
 * Identical load symbols cancel exactly. */
vkv_affine vkv_affine_diff(vkv_ctx *ctx, const vkv_affine *x,
                          const vkv_affine *y);

#endif /* VKV_INTERNAL_H */
