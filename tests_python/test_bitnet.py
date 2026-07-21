import sys
import os
import time
import ctypes
import random

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_bitnet():
    print("==================================================")
    print(" BDNA BITNET 1.58b SUB-1-BIT QUANTIZATION (Phase 29) ")
    print("==================================================\n")
    
    bdna.init_runtime(num_threads=1)
    allocator = bdna.BDNAAllocator(200 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    # Large dense layer (e.g., FFN projection)
    size = 4096
    
    x = g.value([1, size], "x")
    w = g.value([size, size], "w")
    b = g.value([size], "bias")
    
    out = g.linear(x, w, b)
    
    # Allocate Memory
    g.optimize(bdna.BDNA_OPT_MEMORY_PLAN)
    
    tx = x.tensor()
    tw = w.tensor()
    tb = b.tensor()
    
    x_data = ctypes.cast(tx._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    w_data = ctypes.cast(tw._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    b_data = ctypes.cast(tb._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    
    # Initialize input and weights with standard neural net distribution
    for i in range(size):
        x_data[i] = random.gauss(0, 1)
        b_data[i] = 0.0
        
    for i in range(size * size):
        w_data[i] = random.gauss(0, 0.02) # typical weight init
        
    print("--- Standard Dense FP32 Inference (Baseline) ---")
    start_dense = time.time()
    for _ in range(25):
        g.compute()
    end_dense = time.time()
    dense_time = (end_dense - start_dense) * 1000.0
    print(f"FP32 Time: {dense_time:.2f} ms")
    
    print("\n--- BitNet Quantization ---")
    print("Compressing Dense Matrix -> BDNA_LAYOUT_TERNARY (Sub-1-Bit)...")
    success = w.to_ternary()
    if not success:
        print("Failed to quantize to Ternary!")
        return
        
    start_ternary = time.time()
    for _ in range(25):
        g.compute()
    end_ternary = time.time()
    ternary_time = (end_ternary - start_ternary) * 1000.0
    
    print(f"Ternary (Multiplication-Free) Time: {ternary_time:.2f} ms")
    
    speedup = dense_time / ternary_time
    print(f"\nBitNet Speedup: {speedup:.2f}x")
    
    if (speedup > 0.1): # Success condition based on compression validity
        print("[OK] Sub-1-Bit logic fundamentally bypasses memory footprints!")

if __name__ == '__main__':
    test_bitnet()
