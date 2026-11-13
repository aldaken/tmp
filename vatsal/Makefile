CC      = mpicc
CFLAGS  ?= -O3 -std=c99 -Wall -Wextra
LDFLAGS ?= -lm

NVCC      ?= nvcc
NVCCFLAGS ?= -O3 -std=c++11 -Xcompiler -Wall

# Automatically detect MPI compiler include paths and link flags
MPI_INC   ?= $(shell mpicc --showme:compile 2>/dev/null || mpicc -show 2>/dev/null | tr ' ' '\n' | grep '^-I' | tr '\n' ' ')
MPI_LIBS  ?= $(shell mpicc --showme:link 2>/dev/null || mpicc -show 2>/dev/null | tr ' ' '\n' | grep -E '^-[lL]' | tr '\n' ' ' || echo "-lmpi")

SRC = src
BIN = bin

CPU_NAMES = s01_slab_z_to_y s02_slab_z_to_y s03_slab_z_to_y s04_slab_z_to_y
GPU_NAMES = g01_slab_z_to_y g02_slab_z_to_y g03_slab_z_to_y g04_slab_z_to_y

TARGETS     = $(addprefix $(BIN)/,$(CPU_NAMES))
GPU_TARGETS = $(addprefix $(BIN)/,$(GPU_NAMES))

all: $(TARGETS) $(GPU_TARGETS)
cpu: $(TARGETS)
gpu: $(GPU_TARGETS)

# Shorthand: `make s01_slab_z_to_y` builds bin/s01_slab_z_to_y
$(CPU_NAMES) $(GPU_NAMES): %: $(BIN)/%

$(BIN):
	mkdir -p $@

$(BIN)/s%: $(SRC)/s%.c $(SRC)/common.h | $(BIN)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(BIN)/g%: $(SRC)/g%.cu $(SRC)/common_gpu.cuh $(SRC)/common.h | $(BIN)
	$(NVCC) $(NVCCFLAGS) $(MPI_INC) $< -o $@ $(MPI_LIBS)

clean:
	rm -rf $(BIN)

.PHONY: all cpu gpu clean $(CPU_NAMES) $(GPU_NAMES)
