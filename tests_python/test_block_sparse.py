import sys
import os
import time
import ctypes
import random

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_block_sparse():
    print("==================================================")
    print(" BDNA BLOCK-SPARSE TENSOR LAYOUT (Phase 26) ")
    print("==================================================\n")
    
    bdna.init_runtime(num_threads=1)
    allocator = bdna.BDNAAllocator(200 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    # 4096 x 4096 is 16 Million parameters (~64MB)
    size = 4096
    
    x = g.value([1, size], "x")
    w = g.value([size, size], "w")
    b = g.value([size], "bias")
    
    out = g.linear(x, w, b)
    
    # Plan memory so tensors are allocated
    g.optimize(bdna.BDNA_OPT_MEMORY_PLAN)
    
    # Populate X and Bias
    tx = x.tensor()
    tb = b.tensor()
    x_data = ctypes.cast(tx._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    b_data = ctypes.cast(tb._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    for i in range(size):
        x_data[i] = 1.0
        b_data[i] = 0.0
        
    # Populate W with 90% Block Sparsity (16x16 blocks)
    tw = w.tensor()
    w_data = ctypes.cast(tw._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    
    block_size = 16
    for r_block in range(size // block_size):
        for c_block in range(size // block_size):
            # 10% chance to populate this block, 90% chance it stays exactly 0
            if random.random() < 0.10:
                for br in range(block_size):
                    for bc in range(block_size):
                        w_data[(r_block * block_size + br) * size + (c_block * block_size + bc)] = 1.0
                        
    # Run Dense (Baseline)
    start_dense = time.time()
    for _ in range(50):
        g.compute()
    end_dense = time.time()
    dense_time = (end_dense - start_dense) * 1000.0
    
    print(f"Running Dense (C-Layout) GEMV...")
    print(f"  Time: {dense_time:.2f} ms")
    
    # Compress into Block-Sparse
    print("\nCompressing into BDNA_LAYOUT_BLOCK_SPARSE (16x16)...")
    success = w.to_block_sparse(block_size=16, sparsity_threshold=0.8)
    if not success:
        print("Failed to compress to block sparse!")
        return
        
    # Run Sparse
    start_sparse = time.time()
    for _ in range(50):
        g.compute()
    end_sparse = time.time()
    sparse_time = (end_sparse - start_sparse) * 1000.0
    
    print(f"Running Sparse (Block-Compressed) GEMV...")
    print(f"  Time: {sparse_time:.2f} ms")
    
    speedup = dense_time / sparse_time
    print(f"\nBlock-Sparse Speedup: {speedup:.2f}x")
    
    if speedup > 2.0:
        print("[OK] Custom Memory Format effectively accelerated sparse inference!")

if __name__ == '__main__':
    test_block_sparse()
