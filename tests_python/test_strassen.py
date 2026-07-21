import sys
import os
import ctypes
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def benchmark_gemm(size, use_strassen):
    if not use_strassen:
        os.environ["BDNA_DISABLE_STRASSEN"] = "1"
    else:
        if "BDNA_DISABLE_STRASSEN" in os.environ:
            del os.environ["BDNA_DISABLE_STRASSEN"]
            
    bdna.init_runtime(num_threads=1) # force single thread to measure pure algorithmic scaling
    allocator = bdna.BDNAAllocator(100 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    A = g.value([size, size], "A")
    B = g.value([size, size], "B")
    
    # In graph_ir, BDNA_OP_MATMUL is added by bdna_graph_matmul which is not fully exposed to python
    # Wait, the python wrapper exposes g.matmul? No, we have linear but maybe not matmul.
    # Let's check bdna.py: `g.linear(x, w, b)` -> BDNA_OP_LINEAR, which does gemv or gemm?
    # BDNA_OP_LINEAR does gemm if batch > 1. Let's see if graph_ir.c BDNA_OP_LINEAR calls bdna_gemm_strassen_f32?
    # No, I intercepted BDNA_OP_MATMUL at line 486!
    # Does BDNA_OP_MATMUL have a python wrapper?
    pass

# We will just write a C integration test for absolute control and accuracy.
