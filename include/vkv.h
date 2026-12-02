/*
 * vkv.h — Verum Kernel Verifier public interface.
 *
 * A lock-free, sub-millisecond formal equivalence verifier for
 * self-modifying GPU kernels. Pure C11, zero dependencies.
 *
 * The verifier consumes a small kernel IR, runs an abstract
 * interpretation over an affine interval domain, and proves:
 *   (1) memory-bounds safety — every load/store is in-bounds for
 *       all executions, or a precise counterexample is reported;
 *   (2) bounded numerical equivalence — two kernels' outputs agree
 *       within a stated epsilon, or the worst-case drift is reported;
 *   (3) warp uniformity — branches are proven uniform across a
 *       warp, or flagged divergent.
 *
 * Everything in this file and the matching sources is written from
 * scratch for this project. No borrowed code, no third-party names.
 */

#ifndef VKV_H
#define VKV_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* Limits                                                              */
/* ------------------------------------------------------------------ */

#define VKV_MAX_BUFS   8
#define VKV_MAX_PARAMS 8
#define VKV_MAX_EXPRS  256
#define VKV_MAX_INSTS  128
#define VKV_MAX_TMPS   64
#define VKV_MAX_SYMS   24

/* Variable ids used by VKV_E_VAR. */
#define VKV_VAR_TID    0   /* thread id within the block */
#define VKV_VAR_BID    1   /* block id */
#define VKV_VAR_PARAM0 2   /* parameters live at 2 .. 2+nparams-1 */

/* ------------------------------------------------------------------ */
/* Kernel IR                                                           */
/* ------------------------------------------------------------------ */

typedef enum {
    VKV_E_CONST,    /* literal double in .c */
    VKV_E_VAR,      /* .var is a variable id (tid/bid/param) */
    VKV_E_TMP,      /* .var is a tmp id defined by an earlier instruction */
    VKV_E_ADD,      /* integer add */
    VKV_E_SUB,      /* integer subtract */
    VKV_E_MUL,      /* integer multiply */
    VKV_E_DIV,      /* integer divide (truncating, divisor must be nonzero) */
    VKV_E_FADD,     /* floating add (accumulates rounding error) */
    VKV_E_FSUB,     /* floating subtract */
    VKV_E_FMUL,     /* floating multiply */
    VKV_E_FDIV,     /* floating divide */
    VKV_E_NEG,      /* unary negate of .a */
    VKV_E_CMP_LT,   /* a < b  -> 0 or 1 */
    VKV_E_CMP_LE,   /* a <= b -> 0 or 1 */
    VKV_E_CMP_EQ,   /* a == b -> 0 or 1 */
    VKV_E_CMP_GT,   /* a > b  -> 0 or 1 */
    VKV_E_CMP_GE    /* a >= b -> 0 or 1 */
} vkv_ekind;

typedef struct {
    vkv_ekind kind;
    double    c;    /* literal for VKV_E_CONST */
    int       var;  /* variable/tmp id for VKV_E_VAR / VKV_E_TMP */
    int       a;    /* left operand expr index, or operand for NEG */
    int       b;    /* right operand expr index */
} vkv_expr;

typedef struct {
    const char *name;
    long long   size;    /* element count */
    double      val_lo;  /* known value range of elements (default -inf/+inf) */
    double      val_hi;
} vkv_buf;

typedef enum {
    VKV_LOAD,     /* dst = buf[idx] */
    VKV_STORE,    /* buf[idx] = val */
    VKV_COMPUTE,  /* dst = val */
    VKV_IF,       /* if (cond) execute next .count instructions */
    VKV_LOOP,     /* ivar in [lo,hi) step .step; execute next .count instructions */
    VKV_BARRIER   /* block-wide synchronization point (informational) */
} vkv_ikind;

typedef struct {
    vkv_ikind kind;
    int       dst;    /* tmp id written by LOAD / COMPUTE */
    int       buf;    /* buffer id for LOAD / STORE */
    int       idx;    /* index expression for LOAD / STORE */
    int       val;    /* value expression for STORE / COMPUTE */
    int       cond;   /* condition expression for IF */
    int       count;  /* IF/LOOP: number of following instructions in the block */
    int       ivar;   /* LOOP: induction tmp id */
    long long lo;     /* LOOP: first induction value */
    long long hi;     /* LOOP: one past the last induction value */
    long long step;   /* LOOP: induction step (must be > 0) */
} vkv_inst;

typedef struct {
    const char *name;
    vkv_buf     bufs[VKV_MAX_BUFS];
    int         nbufs;
    int         nparams;
    double      param_lo[VKV_MAX_PARAMS];
    double      param_hi[VKV_MAX_PARAMS];
    vkv_expr    exprs[VKV_MAX_EXPRS];
    int         nexprs;
    vkv_inst    insts[VKV_MAX_INSTS];
    int         ninsts;
    int         out;        /* tmp id holding the kernel output, or -1 */
    long long   nthreads;   /* threads per block */
} vkv_kernel;

/* ------------------------------------------------------------------ */
/* Results                                                             */
/* ------------------------------------------------------------------ */

typedef struct {
    double lo;
    double hi;
} vkv_ivl;

typedef struct {
    int    inst;        /* instruction index of the offending access */
    int    buf;         /* buffer id */
    double idx_lo;      /* proven index interval */
    double idx_hi;
    long long buf_size;
    char   msg[256];
} vkv_cex;

typedef struct {
    int       bounds_ok;      /* 1 when every access is proven in-bounds */
    int       n_accesses;     /* loads + stores examined */
    int       n_safe;         /* accesses proven in-bounds */
    int       n_cex;          /* counterexamples recorded (<= VKV_MAX_CEX) */
    vkv_cex   cex[8];         /* first counterexamples, in program order */
    int       divergence_ok;  /* 1 when no branch can diverge within a warp */
    int       n_branches;     /* IF instructions examined */
    int       n_divergent;    /* branches flagged divergent */
    int       div_inst;       /* first divergent branch, or -1 */
    double    verify_ms;      /* wall time of the whole verification */
} vkv_verdict;

#define VKV_MAX_CEX 8

typedef struct {
    int    equivalent;   /* 1 when worst drift is within epsilon */
    double worst_drift;  /* largest provable |out_a - out_b| */
    double epsilon;
    double verify_ms;
    char   msg[256];
} vkv_equiv;

/* ------------------------------------------------------------------ */
/* Kernel builders (fill a vkv_kernel in memory)                       */
/* ------------------------------------------------------------------ */

void vkv_kernel_init(vkv_kernel *k, const char *name, long long nthreads);
int  vkv_add_buf(vkv_kernel *k, const char *name, long long size,
                 double val_lo, double val_hi);
int  vkv_add_param(vkv_kernel *k, double lo, double hi);

int  vkv_c(vkv_kernel *k, double v);
int  vkv_var(vkv_kernel *k, int var);
int  vkv_tmp(vkv_kernel *k, int tmp);
int  vkv_bin(vkv_kernel *k, vkv_ekind kind, int a, int b);
int  vkv_cmp(vkv_kernel *k, vkv_ekind kind, int a, int b);
int  vkv_neg(vkv_kernel *k, int a);

void vkv_inst_load(vkv_kernel *k, int dst, int buf, int idx);
void vkv_inst_store(vkv_kernel *k, int buf, int idx, int val);
void vkv_inst_compute(vkv_kernel *k, int dst, int val);
void vkv_inst_if(vkv_kernel *k, int cond, int count);
void vkv_inst_loop(vkv_kernel *k, int ivar, long long lo, long long hi,
                   long long step, int count);
void vkv_inst_barrier(vkv_kernel *k);

/* ------------------------------------------------------------------ */
/* Verification                                                        */
/* ------------------------------------------------------------------ */

/* Prove bounds safety and warp uniformity for one kernel. */
vkv_verdict vkv_verify_kernel(const vkv_kernel *k);

/* Prove bounded numerical equivalence of two kernels' outputs.
 * Both kernels must declare the same number of parameters.
 * Returns equivalent=1 when the provable worst-case drift is <= epsilon.
 */
vkv_equiv vkv_check_equivalence(const vkv_kernel *a, const vkv_kernel *b,
                                double epsilon);

#ifdef __cplusplus
}
#endif

#endif /* VKV_H */
