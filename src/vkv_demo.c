/*
 * vkv_demo.c — demo kernels shared by the driver and the test suite.
 *
 * Each builder constructs one small kernel from the library API.
 * The vec_add family shares one setup (three 1024-wide buffers and
 * a tid variable); each builder adds its own computation on top.
 */

#include "vkv_demo.h"

/* Buffers shared by the vec_add family. `b` is -1 when the kernel
 * has no second input buffer. */
typedef struct {
    int a, b, c, tid;
} VecAddBufs;

static VecAddBufs vec_add_setup(vkv_kernel *k, const char *name, int with_b)
{
    VecAddBufs bufs;
    vkv_kernel_init(k, name, 1024);
    bufs.a = vkv_add_buf(k, "a", 1024, -1.0, 1.0);
    bufs.b = with_b ? vkv_add_buf(k, "b", 1024, -1.0, 1.0) : -1;
    bufs.c = vkv_add_buf(k, "c", 1024, -1.0, 1.0);
    bufs.tid = vkv_var(k, VKV_VAR_TID);
    return bufs;
}

/* The two-operand add body: load a and b into tmps 0 and 1, add them
 * into tmp 2. `swap` exchanges the addends. */
static void vec_add_sum(vkv_kernel *k, VecAddBufs bufs, int swap)
{
    vkv_inst_load(k, 0, bufs.a, bufs.tid);
    vkv_inst_load(k, 1, bufs.b, bufs.tid);
    int sum = swap ? vkv_bin(k, VKV_E_FADD, vkv_tmp(k, 1), vkv_tmp(k, 0))
                   : vkv_bin(k, VKV_E_FADD, vkv_tmp(k, 0), vkv_tmp(k, 1));
    vkv_inst_compute(k, 2, sum);
}

/* The scale body: load a, multiply by a constant, store to c. The
 * constant is the only difference between the reference and the
 * drifted kernel. */
static void vec_add_scaled_body(vkv_kernel *k, VecAddBufs bufs, double scale)
{
    vkv_inst_load(k, 0, bufs.a, bufs.tid);
    int scaled = vkv_bin(k, VKV_E_FMUL, vkv_tmp(k, 0), vkv_c(k, scale));
    vkv_inst_compute(k, 2, scaled);
    vkv_inst_store(k, bufs.c, bufs.tid, vkv_tmp(k, 2));
    k->out = 2;
}

void build_vec_add(vkv_kernel *k)
{
    VecAddBufs bufs = vec_add_setup(k, "vec_add", 1);
    vec_add_sum(k, bufs, 0);
    vkv_inst_store(k, bufs.c, bufs.tid, vkv_tmp(k, 2));
    k->out = 2;
}

void build_vec_add_swapped(vkv_kernel *k)
{
    /* Same computation, operands swapped: provably equivalent. */
    VecAddBufs bufs = vec_add_setup(k, "vec_add_swapped", 1);
    vec_add_sum(k, bufs, 1);
    vkv_inst_store(k, bufs.c, bufs.tid, vkv_tmp(k, 2));
    k->out = 2;
}

void build_vec_add_oob(vkv_kernel *k)
{
    /* Store one past the end: index tid+1 reaches 1024. */
    VecAddBufs bufs = vec_add_setup(k, "vec_add_oob", 1);
    vec_add_sum(k, bufs, 0);
    int idx = vkv_bin(k, VKV_E_ADD, bufs.tid, vkv_c(k, 1.0));
    vkv_inst_store(k, bufs.c, idx, vkv_tmp(k, 2));
    k->out = 2;
}

void build_vec_add_scaled(vkv_kernel *k)
{
    vec_add_scaled_body(k, vec_add_setup(k, "vec_add_scaled", 0), 2.0);
}

void build_vec_add_drifted(vkv_kernel *k)
{
    /* Same shape, but the scale factor drifted by 1e-5: caught. */
    vec_add_scaled_body(k, vec_add_setup(k, "vec_add_drifted", 0), 2.00001);
}

void build_divergent(vkv_kernel *k)
{
    /* Branch on thread id: divergent within a warp. */
    VecAddBufs bufs = vec_add_setup(k, "divergent", 0);
    int cond = vkv_cmp(k, VKV_E_CMP_LT, bufs.tid, vkv_c(k, 16.0));
    vkv_inst_if(k, cond, 2);
    vkv_inst_load(k, 0, bufs.a, bufs.tid);
    vkv_inst_store(k, bufs.c, bufs.tid, vkv_tmp(k, 0));
    k->out = 0;
}

void build_uniform_branch(vkv_kernel *k)
{
    /* Branch on a uniform parameter: every thread takes the same path. */
    vkv_kernel_init(k, "uniform_branch", 1024);
    int p = vkv_add_param(k, 1.0, 10.0);
    VecAddBufs bufs;
    bufs.a = vkv_add_buf(k, "a", 1024, -1.0, 1.0);
    bufs.b = -1;
    bufs.c = vkv_add_buf(k, "c", 1024, -1.0, 1.0);
    bufs.tid = vkv_var(k, VKV_VAR_TID);
    int cond = vkv_cmp(k, VKV_E_CMP_GT, vkv_var(k, VKV_VAR_PARAM0 + p),
                       vkv_c(k, 0.0));
    vkv_inst_if(k, cond, 2);
    vkv_inst_load(k, 0, bufs.a, bufs.tid);
    vkv_inst_store(k, bufs.c, bufs.tid, vkv_tmp(k, 0));
    k->out = 0;
}

void build_tiled_copy(vkv_kernel *k)
{
    /* 16 threads, each copies a 16-element tile: 256 elements total.
     * Exercises the loop widening path. */
    vkv_kernel_init(k, "tiled_copy", 16);
    int a = vkv_add_buf(k, "a", 256, -1.0, 1.0);
    int b = vkv_add_buf(k, "b", 256, -1.0, 1.0);
    int tid = vkv_var(k, VKV_VAR_TID);
    int ivar = 3;
    int base = vkv_bin(k, VKV_E_MUL, tid, vkv_c(k, 16.0));
    int idx = vkv_bin(k, VKV_E_ADD, base, vkv_tmp(k, ivar));
    vkv_inst_loop(k, ivar, 0, 16, 1, 2);
    vkv_inst_load(k, 0, a, idx);
    vkv_inst_store(k, b, idx, vkv_tmp(k, 0));
    k->out = 0;
}
