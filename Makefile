# BDNA AI Runtime - Makefile
CC ?= gcc
CFLAGS = -std=c17 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -O3 -fPIC -ffast-math -Iinclude
LDFLAGS = -lm -lpthread

# Detect host SIMD
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
    CFLAGS += -march=native -mtune=native
endif
ifeq ($(UNAME_M),aarch64)
    CFLAGS += -march=armv8.2-a+fp16+dotprod
endif

SRCS = src/core/tensor.c src/core/arena.c src/core/memory.c src/core/thread.c src/core/math.c src/core/fp16.c \
       src/simd/detect.c src/simd/simd_avx2.c src/simd/simd_neon.c \
       src/simd/simd_scalar.c src/simd/simd_dispatch.c src/simd/generated_kernels.c \
       src/ops/blas.c src/nn/layers.c src/nn/activations.c \
       src/graph/graph_ir.c src/quant/quantize.c \
       src/tree/isolation_forest.c src/graphml/tgn.c \
       src/cv/image.c src/pipeline/pipeline.c src/model/model.c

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
	$(CC) $(CFLAGS) tests/test_model.c -L. -lbdna $(LDFLAGS) -o test_model
	$(CC) $(CFLAGS) tests/test_safetensors.c -L. -lbdna $(LDFLAGS) -o test_safetensors
	LD_LIBRARY_PATH=. ./test_tensor && LD_LIBRARY_PATH=. ./test_gemm && LD_LIBRARY_PATH=. ./test_graph && LD_LIBRARY_PATH=. ./test_quant && LD_LIBRARY_PATH=. ./test_tree && LD_LIBRARY_PATH=. ./test_cv && LD_LIBRARY_PATH=. ./test_model && LD_LIBRARY_PATH=. ./test_safetensors
	@if [ -n "$(BDNA_TINYSTORIES_MODEL)" ]; then \
		$(CC) $(CFLAGS) tests/test_external_model.c -L. -lbdna $(LDFLAGS) -o test_external_model && \
		result_file=$$(mktemp) && \
		trap 'rm -f "$$result_file"' EXIT && \
		LD_LIBRARY_PATH=. ./test_external_model "$(BDNA_TINYSTORIES_MODEL)" "$$result_file" "Once upon a time" "Tamil: தமிழ்; emoji: 😀" && \
		if [ -n "$(BDNA_TINYSTORIES_REFERENCE_DIR)" ]; then \
			LD_LIBRARY_PATH=. python3 tests/reference_tinystories.py \
				--binary ./test_external_model \
				--weights "$(BDNA_TINYSTORIES_MODEL)" \
				--reference-dir "$(BDNA_TINYSTORIES_REFERENCE_DIR)"; \
		fi; \
	fi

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
