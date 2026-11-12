/**
 * exp_slab_zy_m3.c - core of S11/S12
 *
 *   Family      Slab (1D cut), grid 1 x P
 *   Transition  z-slabs -> x-slabs, all P ranks exchange with all others
 *   Method      M3 = derived MPI datatypes + MPI_Alltoallw
 *   S11 / S12 = whether it runs on one node or on several is decided
 *   only by how it is started (Makefile: mpirun/srun), not by this code.
 *
 * This file contains only
 *   (1) the communication (plan + exchange) and
 *   (2) the cache-line-aligned memory allocation.
 */

#include "exp_slab.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

