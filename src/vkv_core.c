/*
 * vkv_core.c — kernel IR builders, affine interval domain, and the
 * abstract interpreter.
 *
 * Values are tracked as affine forms over a small set of symbols:
 *   symbol 0          = thread id, range [0, nthreads)
 *   symbol 1          = block id, range [0, +inf)
 *   symbols 2..2+P-1  = kernel parameters, declared ranges
 *   symbols 2+P..     = one fresh symbol per distinct load
 *                       (keyed by buffer + index-expression hash,
 *                       so two kernels loading the same cell share
 *                       the same symbol and their difference cancels
 *                       exactly in the equivalence check)
 *
 * An affine form is c0 + sum c[i]*s[i], plus an accumulated float
 * rounding-error bound. Integer operations on affine forms are exact;
 * multiplying two non-constant forms, or dividing by a non-constant,
 * falls back to a plain interval (valid=0). Interval bounds are
 * recomputed from the coefficients and the symbol ranges on demand,
 * so the form stays sound under widening.
 *
 * Loops are handled by widening: the body is interpreted once with
 * the induction variable set to its full range [lo, hi). That is a
 * sound over-approximation for affine bodies and it runs in constant
 * time, which is what keeps verification sub-millisecond.
 */

#include "vkv.h"
#include "vkv_internal.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* Double-precision unit roundoff; each float op adds eps*|result|. */
#define VKV_EPS 1.1102230246251565e-16

/* ------------------------------------------------------------------ */
/* Kernel builders                                                     */
/* ------------------------------------------------------------------ */

void vkv_kernel_init(vkv_kernel *k, const char *name, long long nthreads)
{
    memset(k, 0, sizeof(*k));
    k->name = name;
    k->nthreads = nthreads;
    k->out = -1;
}

int vkv_add_buf(vkv_kernel *k, const char *name, long long size,
                double val_lo, double val_hi)
{
    if (k->nbufs >= VKV_MAX_BUFS)
        return -1;
    int id = k->nbufs++;
    k->bufs[id].name = name;
    k->bufs[id].size = size;
    k->bufs[id].val_lo = val_lo;
    k->bufs[id].val_hi = val_hi;
    return id;
}

int vkv_add_param(vkv_kernel *k, double lo, double hi)
{
    if (k->nparams >= VKV_MAX_PARAMS)
        return -1;
    int id = k->nparams++;
    k->param_lo[id] = lo;
    k->param_hi[id] = hi;
    return id;
}

static int vkv_new_expr(vkv_kernel *k, vkv_expr e)
{
    if (k->nexprs >= VKV_MAX_EXPRS)
        return -1;
    int id = k->nexprs++;
    k->exprs[id] = e;
    return id;
}

int vkv_c(vkv_kernel *k, double v)
{
    vkv_expr e;
    memset(&e, 0, sizeof(e));
    e.kind = VKV_E_CONST;
    e.c = v;
    return vkv_new_expr(k, e);
}

int vkv_var(vkv_kernel *k, int var)
{
    vkv_expr e;
    memset(&e, 0, sizeof(e));
    e.kind = VKV_E_VAR;
    e.var = var;
    return vkv_new_expr(k, e);
}

int vkv_tmp(vkv_kernel *k, int tmp)
{
    vkv_expr e;
    memset(&e, 0, sizeof(e));
    e.kind = VKV_E_TMP;
    e.var = tmp;
    return vkv_new_expr(k, e);
}

int vkv_bin(vkv_kernel *k, vkv_ekind kind, int a, int b)
{
    vkv_expr e;
    memset(&e, 0, sizeof(e));
    e.kind = kind;
    e.a = a;
    e.b = b;
    return vkv_new_expr(k, e);
}

int vkv_cmp(vkv_kernel *k, vkv_ekind kind, int a, int b)
{
    return vkv_bin(k, kind, a, b);
}

int vkv_neg(vkv_kernel *k, int a)
{
    vkv_expr e;
    memset(&e, 0, sizeof(e));
    e.kind = VKV_E_NEG;
    e.a = a;
    return vkv_new_expr(k, e);
}

static void vkv_new_inst(vkv_kernel *k, vkv_inst in)
{
    if (k->ninsts >= VKV_MAX_INSTS)
        return;
    k->insts[k->ninsts++] = in;
}

void vkv_inst_load(vkv_kernel *k, int dst, int buf, int idx)
{
    vkv_inst in;
    memset(&in, 0, sizeof(in));
    in.kind = VKV_LOAD;
    in.dst = dst;
    in.buf = buf;
    in.idx = idx;
    vkv_new_inst(k, in);
}

void vkv_inst_store(vkv_kernel *k, int buf, int idx, int val)
{
    vkv_inst in;
    memset(&in, 0, sizeof(in));
    in.kind = VKV_STORE;
    in.buf = buf;
    in.idx = idx;
    in.val = val;
    vkv_new_inst(k, in);
}

void vkv_inst_compute(vkv_kernel *k, int dst, int val)
{
    vkv_inst in;
    memset(&in, 0, sizeof(in));
    in.kind = VKV_COMPUTE;
    in.dst = dst;
    in.val = val;
    vkv_new_inst(k, in);
}

void vkv_inst_if(vkv_kernel *k, int cond, int count)
{
    vkv_inst in;
    memset(&in, 0, sizeof(in));
    in.kind = VKV_IF;
    in.cond = cond;
    in.count = count;
    vkv_new_inst(k, in);
}

void vkv_inst_loop(vkv_kernel *k, int ivar, long long lo, long long hi,
                   long long step, int count)
{
    vkv_inst in;
    memset(&in, 0, sizeof(in));
    in.kind = VKV_LOOP;
    in.ivar = ivar;
    in.lo = lo;
    in.hi = hi;
    in.step = step > 0 ? step : 1;
    in.count = count;
    vkv_new_inst(k, in);
}

void vkv_inst_barrier(vkv_kernel *k)
{
    vkv_inst in;
    memset(&in, 0, sizeof(in));
    in.kind = VKV_BARRIER;
    vkv_new_inst(k, in);
}

/* ------------------------------------------------------------------ */
/* Intervals and affine arithmetic                                     */
/* ------------------------------------------------------------------ */

static void vkv_affine_interval(vkv_ctx *ctx, vkv_affine *a)
{
    if (!a->valid) {
        return; /* lo/hi already hold the interval */
    }
    double lo = a->c0;
    double hi = a->c0;
    for (int i = 0; i < ctx->nsyms; i++) {
        double ci = a->c[i];
        if (ci == 0.0)
            continue;
        double slo = ctx->syms[i].lo;
        double shi = ctx->syms[i].hi;
        if (ci > 0.0) {
            lo += ci * slo;
            hi += ci * shi;
        } else {
            lo += ci * shi;
            hi += ci * slo;
        }
    }
    a->lo = lo - a->err;
    a->hi = hi + a->err;
}

static vkv_affine vkv_affine_const(double v)
{
    vkv_affine a;
    memset(&a, 0, sizeof(a));
    a.c0 = v;
    a.valid = 1;
    a.lo = v;
    a.hi = v;
    return a;
}

static vkv_affine vkv_affine_symbol(vkv_ctx *ctx, int sym)
{
    vkv_affine a;
    memset(&a, 0, sizeof(a));
    a.c[sym] = 1.0;
    a.valid = 1;
    a.lo = ctx->syms[sym].lo;
    a.hi = ctx->syms[sym].hi;
    return a;
}

static vkv_affine vkv_affine_interval_only(double lo, double hi)
{
    vkv_affine a;
    memset(&a, 0, sizeof(a));
    a.valid = 0;
    a.lo = lo;
    a.hi = hi;
    return a;
}

static int vkv_affine_is_const(const vkv_affine *a)
{
    if (!a->valid)
        return 0;
    for (int i = 0; i < VKV_MAX_SYMS; i++) {
        if (a->c[i] != 0.0)
            return 0;
    }
    return 1;
}

/* Finish a valid affine form: recompute its interval bounds and, for
 * float ops, add the rounding-error term for the result magnitude. */
static void vkv_affine_finish(vkv_ctx *ctx, vkv_affine *r, int is_float)
{
    vkv_affine_interval(ctx, r);
    if (is_float)
        r->err += VKV_EPS * fmax(fabs(r->lo), fabs(r->hi));
    vkv_affine_interval(ctx, r);
}

/* Shared core of add and sub: coefficient-wise sum or difference of
 * two affine forms, with the float rounding term when is_float. */
static vkv_affine vkv_affine_addsub(vkv_ctx *ctx, const vkv_affine *x,
                                    const vkv_affine *y, int is_float,
                                    int subtract)
{
    vkv_affine r;
    if (!x->valid || !y->valid) {
        r = subtract
                ? vkv_affine_interval_only(x->lo - y->hi, x->hi - y->lo)
                : vkv_affine_interval_only(x->lo + y->lo, x->hi + y->hi);
        return r;
    }
    memset(&r, 0, sizeof(r));
    r.c0 = subtract ? x->c0 - y->c0 : x->c0 + y->c0;
    for (int i = 0; i < VKV_MAX_SYMS; i++)
        r.c[i] = subtract ? x->c[i] - y->c[i] : x->c[i] + y->c[i];
    r.err = x->err + y->err;
    r.valid = 1;
    vkv_affine_finish(ctx, &r, is_float);
    return r;
}

static vkv_affine vkv_affine_add(vkv_ctx *ctx, const vkv_affine *x,
                                 const vkv_affine *y, int is_float)
{
    return vkv_affine_addsub(ctx, x, y, is_float, 0);
}

static vkv_affine vkv_affine_sub(vkv_ctx *ctx, const vkv_affine *x,
                                 const vkv_affine *y, int is_float)
{
    return vkv_affine_addsub(ctx, x, y, is_float, 1);
}

/* Interval bound of two bound pairs, from the four corner values.
 * Used by the mul/div fallbacks when the forms are not constant
 * multiples. */
static vkv_affine vkv_affine_corners(const double p[4])
{
    double lo = p[0], hi = p[0];
    for (int i = 1; i < 4; i++) {
        if (p[i] < lo) lo = p[i];
        if (p[i] > hi) hi = p[i];
    }
    return vkv_affine_interval_only(lo, hi);
}

static vkv_affine vkv_affine_mul(vkv_ctx *ctx, const vkv_affine *x,
                                 const vkv_affine *y, int is_float)
{
    vkv_affine r;
    if (x->valid && vkv_affine_is_const(x)) {
        memset(&r, 0, sizeof(r));
        r.c0 = x->c0 * y->c0;
        for (int i = 0; i < VKV_MAX_SYMS; i++)
            r.c[i] = x->c0 * y->c[i];
        r.err = fabs(x->c0) * y->err;
        r.valid = y->valid;
        if (!y->valid) {
            r.lo = x->c0 >= 0.0 ? x->c0 * y->lo : x->c0 * y->hi;
            r.hi = x->c0 >= 0.0 ? x->c0 * y->hi : x->c0 * y->lo;
            return r;
        }
        vkv_affine_finish(ctx, &r, is_float);
        return r;
    }
    if (y->valid && vkv_affine_is_const(y))
        return vkv_affine_mul(ctx, y, x, is_float);
    /* Non-constant product: interval fallback (sound, loses correlation). */
    double p[4] = { x->lo * y->lo, x->lo * y->hi, x->hi * y->lo, x->hi * y->hi };
    return vkv_affine_corners(p);
}

static vkv_affine vkv_affine_div(vkv_ctx *ctx, const vkv_affine *x,
                                 const vkv_affine *y, int is_float)
{
    vkv_affine r;
    if (y->valid && vkv_affine_is_const(y) && y->c0 != 0.0) {
        vkv_affine inv = vkv_affine_const(1.0 / y->c0);
        return vkv_affine_mul(ctx, x, &inv, is_float);
    }
    /* Non-constant divisor: interval fallback. */
    if (y->lo <= 0.0 && y->hi >= 0.0) {
        /* Divisor may be zero: result is unbounded. */
        r = vkv_affine_interval_only(-INFINITY, INFINITY);
        return r;
    }
    double p[4] = { x->lo / y->lo, x->lo / y->hi, x->hi / y->lo, x->hi / y->hi };
    return vkv_affine_corners(p);
}

static vkv_affine vkv_affine_neg(vkv_ctx *ctx, const vkv_affine *x)
{
    vkv_affine r;
    if (!x->valid) {
        r = vkv_affine_interval_only(-x->hi, -x->lo);
        return r;
    }
    memset(&r, 0, sizeof(r));
    r.c0 = -x->c0;
    for (int i = 0; i < VKV_MAX_SYMS; i++)
        r.c[i] = -x->c[i];
    r.err = x->err;
    r.valid = 1;
    vkv_affine_interval(ctx, &r);
    return r;
}

/* ------------------------------------------------------------------ */
/* Symbol table                                                        */
/* ------------------------------------------------------------------ */

static unsigned long long vkv_hash_expr(const vkv_kernel *k, int ei)
{
    /* FNV-1a over the expression tree. Deterministic across kernels
     * built the same way, so identical loads share a symbol. */
    const vkv_expr *e = &k->exprs[ei];
    unsigned long long h = 1469598103934665603ULL;
    h ^= (unsigned long long)(e->kind + 1);
    h *= 1099511628211ULL;
    h ^= (unsigned long long)e->var;
    h *= 1099511628211ULL;
    unsigned long long bits;
    memcpy(&bits, &e->c, sizeof(bits));
    h ^= bits;
    h *= 1099511628211ULL;
    if (e->kind != VKV_E_CONST && e->kind != VKV_E_VAR && e->kind != VKV_E_TMP) {
        h ^= vkv_hash_expr(k, e->a);
        h *= 1099511628211ULL;
        if (e->kind != VKV_E_NEG) {
            h ^= vkv_hash_expr(k, e->b);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

static int vkv_load_symbol(vkv_ctx *ctx, const vkv_kernel *k, int buf, int idx)
{
    unsigned long long key = 1469598103934665603ULL;
    key ^= (unsigned long long)(buf + 1);
    key *= 1099511628211ULL;
    key ^= vkv_hash_expr(k, idx);
    key *= 1099511628211ULL;
    for (int i = 0; i < ctx->nsyms; i++) {
        if (ctx->syms[i].used && ctx->syms[i].key == key)
            return i;
    }
    if (ctx->nsyms >= VKV_MAX_SYMS)
        return -1; /* table full: caller falls back to interval-only */
    int id = ctx->nsyms++;
    ctx->syms[id].key = key;
    ctx->syms[id].lo = k->bufs[buf].val_lo;
    ctx->syms[id].hi = k->bufs[buf].val_hi;
    ctx->syms[id].used = 1;
    return id;
}

void vkv_ctx_init(vkv_ctx *ctx, const vkv_kernel *k, vkv_verdict *rep)
{
    memset(ctx, 0, sizeof(*ctx));
    ctx->nparams = k->nparams;
    ctx->nthreads = k->nthreads;
    ctx->rep = rep;
    /* Reserved symbols: 0 = tid, 1 = bid, 2.. = parameters. */
    ctx->syms[0].key = 0;
    ctx->syms[0].lo = 0.0;
    ctx->syms[0].hi = (double)(k->nthreads - 1);
    ctx->syms[0].used = 1;
    ctx->syms[1].key = 1;
    ctx->syms[1].lo = 0.0;
    ctx->syms[1].hi = INFINITY;
    ctx->syms[1].used = 1;
    ctx->nsyms = 2;
    for (int i = 0; i < k->nparams; i++) {
        ctx->syms[ctx->nsyms].key = 2ULL + (unsigned long long)i;
        ctx->syms[ctx->nsyms].lo = k->param_lo[i];
        ctx->syms[ctx->nsyms].hi = k->param_hi[i];
        ctx->syms[ctx->nsyms].used = 1;
        ctx->nsyms++;
    }
}

/* ------------------------------------------------------------------ */
/* Expression evaluation                                               */
/* ------------------------------------------------------------------ */

vkv_affine vkv_eval(vkv_ctx *ctx, const vkv_kernel *k,
                    const vkv_state *st, int ei);

static void vkv_expr_deps(const vkv_kernel *k, const vkv_state *st, int ei,
                          int *dep_tid, int *dep_load)
{
    const vkv_expr *e = &k->exprs[ei];
    switch (e->kind) {
    case VKV_E_CONST:
        break;
    case VKV_E_VAR:
        if (e->var == VKV_VAR_TID)
            *dep_tid = 1;
        break;
    case VKV_E_TMP:
        if (e->var >= 0 && e->var < VKV_MAX_TMPS && st->defined[e->var]) {
            if (st->dep_tid[e->var])
                *dep_tid = 1;
            if (st->dep_load[e->var])
                *dep_load = 1;
        }
        break;
    case VKV_E_NEG:
        vkv_expr_deps(k, st, e->a, dep_tid, dep_load);
        break;
    default:
        vkv_expr_deps(k, st, e->a, dep_tid, dep_load);
        vkv_expr_deps(k, st, e->b, dep_tid, dep_load);
        break;
    }
}

vkv_affine vkv_eval(vkv_ctx *ctx, const vkv_kernel *k,
                    const vkv_state *st, int ei)
{
    const vkv_expr *e = &k->exprs[ei];
    switch (e->kind) {
    case VKV_E_CONST:
        return vkv_affine_const(e->c);
    case VKV_E_VAR:
        if (e->var == VKV_VAR_TID)
            return vkv_affine_symbol(ctx, 0);
        if (e->var == VKV_VAR_BID)
            return vkv_affine_symbol(ctx, 1);
        if (e->var >= VKV_VAR_PARAM0 &&
            e->var < VKV_VAR_PARAM0 + ctx->nparams)
            return vkv_affine_symbol(ctx, 2 + (e->var - VKV_VAR_PARAM0));
        return vkv_affine_interval_only(-INFINITY, INFINITY);
    case VKV_E_TMP:
        if (e->var >= 0 && e->var < VKV_MAX_TMPS && st->defined[e->var])
            return st->tmps[e->var];
        return vkv_affine_interval_only(-INFINITY, INFINITY);
    default:
        break;
    }
    /* Binary / unary operators: evaluate operands first. */
    vkv_affine a = vkv_eval(ctx, k, st, e->a);
    vkv_affine b;
    switch (e->kind) {
    case VKV_E_ADD:
        b = vkv_eval(ctx, k, st, e->b);
        return vkv_affine_add(ctx, &a, &b, 0);
    case VKV_E_SUB:
        b = vkv_eval(ctx, k, st, e->b);
        return vkv_affine_sub(ctx, &a, &b, 0);
    case VKV_E_MUL:
        b = vkv_eval(ctx, k, st, e->b);
        return vkv_affine_mul(ctx, &a, &b, 0);
    case VKV_E_DIV:
        b = vkv_eval(ctx, k, st, e->b);
        return vkv_affine_div(ctx, &a, &b, 0);
    case VKV_E_FADD:
        b = vkv_eval(ctx, k, st, e->b);
        return vkv_affine_add(ctx, &a, &b, 1);
    case VKV_E_FSUB:
        b = vkv_eval(ctx, k, st, e->b);
        return vkv_affine_sub(ctx, &a, &b, 1);
    case VKV_E_FMUL:
        b = vkv_eval(ctx, k, st, e->b);
        return vkv_affine_mul(ctx, &a, &b, 1);
    case VKV_E_FDIV:
        b = vkv_eval(ctx, k, st, e->b);
        return vkv_affine_div(ctx, &a, &b, 1);
    case VKV_E_NEG:
        return vkv_affine_neg(ctx, &a);
    case VKV_E_CMP_LT:
    case VKV_E_CMP_LE:
    case VKV_E_CMP_EQ:
    case VKV_E_CMP_GT:
    case VKV_E_CMP_GE: {
        b = vkv_eval(ctx, k, st, e->b);
        vkv_affine d = vkv_affine_sub(ctx, &a, &b, 0);
        /* Decide the comparison from the difference interval. */
        int decided = -1; /* -1 unknown, 0 false, 1 true */
        switch (e->kind) {
        case VKV_E_CMP_LT: if (d.hi < 0.0) decided = 1; else if (d.lo >= 0.0) decided = 0; break;
        case VKV_E_CMP_LE: if (d.hi <= 0.0) decided = 1; else if (d.lo > 0.0) decided = 0; break;
        case VKV_E_CMP_EQ: if (d.lo == 0.0 && d.hi == 0.0) decided = 1; else if (d.hi < 0.0 || d.lo > 0.0) decided = 0; break;
        case VKV_E_CMP_GT: if (d.lo > 0.0) decided = 1; else if (d.hi <= 0.0) decided = 0; break;
        case VKV_E_CMP_GE: if (d.lo >= 0.0) decided = 1; else if (d.hi < 0.0) decided = 0; break;
        default: break;
        }
        if (decided >= 0)
            return vkv_affine_const((double)decided);
        return vkv_affine_interval_only(0.0, 1.0);
    }
    default:
        return vkv_affine_interval_only(-INFINITY, INFINITY);
    }
}

/* ------------------------------------------------------------------ */
/* Bounds and divergence recording                                     */
/* ------------------------------------------------------------------ */

static void vkv_check_access(vkv_ctx *ctx, const vkv_kernel *k,
                             int inst_idx, int buf, const vkv_affine *idx)
{
    vkv_verdict *rep = ctx->rep;
    rep->n_accesses++;
    double lo = idx->lo;
    double hi = idx->hi;
    long long size = k->bufs[buf].size;
    int safe = (lo >= 0.0) && (hi <= (double)(size - 1) + 1e-9) &&
               (lo != -INFINITY) && (hi != INFINITY);
    if (safe) {
        rep->n_safe++;
        return;
    }
    if (rep->n_cex < VKV_MAX_CEX) {
        vkv_cex *c = &rep->cex[rep->n_cex++];
        c->inst = inst_idx;
        c->buf = buf;
        c->idx_lo = lo;
        c->idx_hi = hi;
        c->buf_size = size;
        snprintf(c->msg, sizeof(c->msg),
                 "instruction %d: access to buffer '%s' with index "
                 "in [%.0f, %.0f] exceeds bounds [0, %lld]",
                 inst_idx, k->bufs[buf].name, lo, hi, size - 1);
    } else {
        rep->n_cex++;
    }
    rep->bounds_ok = 0;
}

/* ------------------------------------------------------------------ */
/* Abstract interpreter                                                */
/* ------------------------------------------------------------------ */

static void vkv_state_join(vkv_state *dst, const vkv_state *a,
                           const vkv_state *b)
{
    for (int i = 0; i < VKV_MAX_TMPS; i++) {
        if (!a->defined[i] || !b->defined[i]) {
            dst->defined[i] = 0;
            dst->dep_tid[i] = 0;
            dst->dep_load[i] = 0;
            continue;
        }
        dst->defined[i] = 1;
        dst->dep_tid[i] = a->dep_tid[i] || b->dep_tid[i];
        dst->dep_load[i] = a->dep_load[i] || b->dep_load[i];
        const vkv_affine *x = &a->tmps[i];
        const vkv_affine *y = &b->tmps[i];
        if (x->valid && y->valid) {
            int same = (x->c0 == y->c0);
            for (int s = 0; same && s < VKV_MAX_SYMS; s++)
                same = (x->c[s] == y->c[s]);
            if (same) {
                vkv_affine r = *x;
                r.lo = fmin(x->lo, y->lo);
                r.hi = fmax(x->hi, y->hi);
                r.err = fmax(x->err, y->err);
                dst->tmps[i] = r;
                continue;
            }
        }
        /* Different shapes: keep the joined interval only. */
        dst->tmps[i] = vkv_affine_interval_only(
            fmin(x->lo, y->lo), fmax(x->hi, y->hi));
    }
}

static void vkv_exec_range(vkv_ctx *ctx, const vkv_kernel *k,
                           vkv_state *st, int from, int to)
{
    for (int pc = from; pc < to && pc < k->ninsts; pc++) {
        const vkv_inst *in = &k->insts[pc];
        switch (in->kind) {
        case VKV_LOAD: {
            vkv_affine idx = vkv_eval(ctx, k, st, in->idx);
            vkv_check_access(ctx, k, pc, in->buf, &idx);
            int dep_tid = 0, dep_load = 0;
            vkv_expr_deps(k, st, in->idx, &dep_tid, &dep_load);
            int sym = vkv_load_symbol(ctx, k, in->buf, in->idx);
            vkv_affine v;
            if (sym >= 0) {
                v = vkv_affine_symbol(ctx, sym);
            } else {
                v = vkv_affine_interval_only(k->bufs[in->buf].val_lo,
                                             k->bufs[in->buf].val_hi);
            }
            st->tmps[in->dst] = v;
            st->defined[in->dst] = 1;
            st->dep_tid[in->dst] = dep_tid;
            st->dep_load[in->dst] = 1;
            break;
        }
        case VKV_STORE: {
            vkv_affine idx = vkv_eval(ctx, k, st, in->idx);
            vkv_check_access(ctx, k, pc, in->buf, &idx);
            (void)vkv_eval(ctx, k, st, in->val);
            break;
        }
        case VKV_COMPUTE: {
            vkv_affine v = vkv_eval(ctx, k, st, in->val);
            int dep_tid = 0, dep_load = 0;
            vkv_expr_deps(k, st, in->val, &dep_tid, &dep_load);
            st->tmps[in->dst] = v;
            st->defined[in->dst] = 1;
            st->dep_tid[in->dst] = dep_tid;
            st->dep_load[in->dst] = dep_load;
            break;
        }
        case VKV_IF: {
            ctx->rep->n_branches++;
            vkv_affine c = vkv_eval(ctx, k, st, in->cond);
            int dep_tid = 0, dep_load = 0;
            vkv_expr_deps(k, st, in->cond, &dep_tid, &dep_load);
            int can_true = (c.hi >= 1.0);
            int can_false = (c.lo <= 0.0);
            if (can_true && can_false && (dep_tid || dep_load)) {
                /* Both outcomes possible and the condition varies
                 * across threads (or with loaded data): divergent. */
                ctx->rep->n_divergent++;
                ctx->rep->divergence_ok = 0;
                if (ctx->rep->div_inst < 0)
                    ctx->rep->div_inst = pc;
            }
            if (can_true && can_false) {
                vkv_state saved = *st;
                vkv_exec_range(ctx, k, st, pc + 1, pc + 1 + in->count);
                vkv_state joined;
                vkv_state_join(&joined, &saved, st);
                *st = joined;
                pc += in->count;
            } else if (can_true) {
                vkv_exec_range(ctx, k, st, pc + 1, pc + 1 + in->count);
                pc += in->count;
            } else {
                pc += in->count; /* condition is always false */
            }
            break;
        }
        case VKV_LOOP: {
            /* Widening: interpret the body once with the induction
             * variable set to its full range. Sound for affine
             * bodies, constant time regardless of trip count. */
            vkv_affine iv = vkv_affine_interval_only(
                (double)in->lo, (double)(in->hi - 1));
            st->tmps[in->ivar] = iv;
            st->defined[in->ivar] = 1;
            st->dep_tid[in->ivar] = 0;
            st->dep_load[in->ivar] = 0;
            vkv_exec_range(ctx, k, st, pc + 1, pc + 1 + in->count);
            pc += in->count;
            break;
        }
        case VKV_BARRIER:
            break;
        }
    }
}

/* Interpret a whole kernel into a fresh state, filling the report. */
void vkv_interpret(const vkv_kernel *k, vkv_ctx *ctx, vkv_state *st,
                   vkv_verdict *rep)
{
    memset(st, 0, sizeof(*st));
    vkv_ctx_init(ctx, k, rep);
    vkv_exec_range(ctx, k, st, 0, k->ninsts);
}

void vkv_exec(vkv_ctx *ctx, const vkv_kernel *k, vkv_state *st)
{
    vkv_exec_range(ctx, k, st, 0, k->ninsts);
}

vkv_affine vkv_affine_diff(vkv_ctx *ctx, const vkv_affine *x,
                          const vkv_affine *y)
{
    return vkv_affine_sub(ctx, x, y, 0);
}
