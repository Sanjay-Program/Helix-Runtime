# BDNA AI Runtime - Makefile
CC ?= gcc
CFLAGS = -std=c17 -Wall -Wextra -O3 -fPIC -ffast-math -Iinclude
LDFLAGS = -lm -lpthread

# Detect host SIMD
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
    CFLAGS += -march=native -mtune=native
endif
ifeq ($(UNAME_M),aarch64)
    CFLAGS += -march=armv8.2-a+fp16+dotprod
endif

SRCS = src/core/tensor.c src/core/arena.c src/core/math.c src/core/fp16.c \
       src/simd/detect.c src/simd/simd_avx2.c src/simd/simd_neon.c \
       src/simd/simd_scalar.c src/simd/simd_dispatch.c \
       src/ops/blas.c src/nn/layers.c src/nn/activations.c \
       src/graph/graph_ir.c src/quant/quantize.c \
       src/tree/isolation_forest.c src/graphml/tgn.c \
       src/cv/image.c src/pipeline/pipeline.c

OBJS = $(SRCS:.c=.o)

.PHONY: all clean test benchmark install

all: libbdna.a libbdna.so

libbdna.a: $(OBJS)
	ar rcs $@ $^

libbdna.so: $(OBJS)
	$(CC) -shared -o $@ $^ $(LDFLAGS)

%.o: %.c include/bdna.h
	$(CC) $(CFLAGS) -c $< -o $@

test: all
	$(CC) $(CFLAGS) tests/test_tensor.c -L. -lbdna $(LDFLAGS) -o test_tensor
	$(CC) $(CFLAGS) tests/test_gemm.c -L. -lbdna $(LDFLAGS) -o test_gemm
	$(CC) $(CFLAGS) tests/test_graph.c -L. -lbdna $(LDFLAGS) -o test_graph
	$(CC) $(CFLAGS) tests/test_quant.c -L. -lbdna $(LDFLAGS) -o test_quant
	$(CC) $(CFLAGS) tests/test_tree.c -L. -lbdna $(LDFLAGS) -o test_tree
	$(CC) $(CFLAGS) tests/test_cv.c -L. -lbdna $(LDFLAGS) -o test_cv
	./test_tensor && ./test_gemm && ./test_graph && ./test_quant && ./test_tree && ./test_cv

benchmark: all
	$(CC) $(CFLAGS) benchmarks/bench_gemm.c -L. -lbdna $(LDFLAGS) -o bench_gemm
	./bench_gemm

install: all
	install -d /usr/local/lib /usr/local/include
	install -m 644 libbdna.a /usr/local/lib/
	install -m 755 libbdna.so /usr/local/lib/
	install -m 644 include/bdna.h /usr/local/include/

clean:
	rm -f $(OBJS) libbdna.a libbdna.so test_* bench_* example_*
