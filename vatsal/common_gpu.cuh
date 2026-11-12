/*
 * common_gpu.cuh - Shared CUDA utilities for GPU tensor redistribution benchmarks
 *
 * Provides:
 *   - CUDA_CHECK macro for error checking
 *   - gpu_pack_kernel:   packs src_slab -> send_buf on GPU
 *   - gpu_unpack_kernel: unpacks recv_buf -> dst_slab on GPU
 *
 * Include this header in all G01-G04 .cu files.
 * It pulls in common.h for compute_median, expected_val, etc.
 */

#ifndef COMMON_GPU_CUH
#define COMMON_GPU_CUH

#include "common.h"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

/* ---------------------------------------------------------------------------
 * CUDA error-checking macro
 * ---------------------------------------------------------------------------*/
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            fprintf(stderr, "[CUDA ERROR] %s:%d  %s: %s\n",                   \
                    __FILE__, __LINE__, #call, cudaGetErrorString(_err));       \
            MPI_Abort(MPI_COMM_WORLD, 1);                                      \
        }                                                                       \
    } while (0)

/* ---------------------------------------------------------------------------
 * gpu_pack_kernel
 *
 * Packs src_slab (z-slab layout) into send_buf (blocked by destination rank).
 *
 * Launch configuration:
 *   dim3 grid(size, Z_local)   -- blockIdx.x = d (dest rank), blockIdx.y = zl
 *   dim3 block(min(N, 256))    -- threads cover x-dimension with stride
 *
 * Index arithmetic (matches CPU reference):
 *   src_idx = zl*N*N + (d*Y_local + yl)*N + x
 *   dst_idx = d*block_vol + (zl*Y_local + yl)*N + x
 *     where block_vol = Z_local * Y_local * N
 * ---------------------------------------------------------------------------*/
__global__ void gpu_pack_kernel(const double *src_slab, double *send_buf,
                                int N, int Z_local, int Y_local, int size)
{
    int d  = blockIdx.x;   /* destination rank index */
    int zl = blockIdx.y;   /* local z index          */

    /* block_vol = Z_local * Y_local * N  (precomputed implicitly) */
    size_t block_vol = (size_t)Z_local * Y_local * N;

    for (int yl = 0; yl < Y_local; yl++) {
        for (int x = threadIdx.x; x < N; x += blockDim.x) {
            size_t src_idx = (size_t)zl * N * N + ((size_t)d * Y_local + yl) * N + x;
            size_t dst_idx = (size_t)d * block_vol + ((size_t)zl * Y_local + yl) * N + x;
            send_buf[dst_idx] = src_slab[src_idx];
        }
    }
}

/* ---------------------------------------------------------------------------
 * gpu_unpack_kernel
 *
 * Unpacks recv_buf (blocked by source rank) into dst_slab (y-slab layout).
 *
 * Launch configuration:
 *   dim3 grid(size, Z_local)   -- blockIdx.x = s (source rank), blockIdx.y = zl
 *   dim3 block(min(N, 256))    -- threads cover x-dimension with stride
 *
 * Index arithmetic (matches CPU reference):
 *   src_idx = s*block_vol + (zl*Y_local + yl)*N + x
 *   dst_idx = (s*Z_local + zl)*Y_local*N + yl*N + x
 *           = ((s*Z_local + zl)*Y_local + yl)*N + x
 * ---------------------------------------------------------------------------*/
__global__ void gpu_unpack_kernel(const double *recv_buf, double *dst_slab,
                                  int N, int Z_local, int Y_local, int size)
{
    int s  = blockIdx.x;   /* source rank index */
    int zl = blockIdx.y;   /* local z index     */

    size_t block_vol = (size_t)Z_local * Y_local * N;

    for (int yl = 0; yl < Y_local; yl++) {
        for (int x = threadIdx.x; x < N; x += blockDim.x) {
            size_t src_idx = (size_t)s * block_vol + ((size_t)zl * Y_local + yl) * N + x;
            size_t dst_idx = ((size_t)(s * Z_local + zl) * Y_local + yl) * N + x;
            dst_slab[dst_idx] = recv_buf[src_idx];
        }
    }
}

#endif /* COMMON_GPU_CUH */
