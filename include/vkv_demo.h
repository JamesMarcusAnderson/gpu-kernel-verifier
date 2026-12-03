/* vkv_demo.h — demo kernels shared by the driver and the test suite.
 *
 * The builders below construct the small kernels the demo harness
 * verifies and the test suite proves things about. They live here so
 * both programs build the same kernels from one definition, instead
 * of each keeping its own copy.
 */
#ifndef VKV_DEMO_H
#define VKV_DEMO_H

#include "vkv.h"

void build_vec_add(vkv_kernel *k);
void build_vec_add_swapped(vkv_kernel *k);
void build_vec_add_oob(vkv_kernel *k);
void build_vec_add_scaled(vkv_kernel *k);
void build_vec_add_drifted(vkv_kernel *k);
void build_divergent(vkv_kernel *k);
void build_uniform_branch(vkv_kernel *k);
void build_tiled_copy(vkv_kernel *k);

#endif /* VKV_DEMO_H */
