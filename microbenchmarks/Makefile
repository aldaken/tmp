# Microbenchmarks for the model (T6). Build on the cluster after `source tools/env.sh`:
#   make -C microbenchmarks
include ../flags.mk
CFLAGS = $(OPTFLAGS) -std=c11 -Wall -Wextra
DEFS = -DDPHP_BUILD_INFO='"$(BUILD_INFO)"'

all: pingpong copy_bw

pingpong: pingpong.c ../common.h
	$(MPICC) $(CFLAGS) $(DEFS) $< -o $@ -lm

copy_bw: copy_bw.c ../common.h
	$(MPICC) $(CFLAGS) $(DEFS) $< -o $@ -lm

clean:
	rm -f pingpong copy_bw

.PHONY: all clean
