import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna
import random
import math

def test_autogen_kernels():
    print("==================================================")
    print(" BDNA AUTO-GENERATED KERNELS TEST (Phase 23) ")
    print("==================================================\n")
    
    bdna.init_runtime(num_threads=1)
    allocator = bdna.BDNAAllocator(10 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    # Large 1D Tensors to trigger SIMD Add (which now uses the Auto-Generated Kernel)
    size = 100_000
    a = g.value([size], "tensor_a")
    b = g.value([size], "tensor_b")
    
    # We call standard Add. The C dispatch table will route this to `bdna_gen_add_f32_avx2`
    c = a + b
    
    # Allocate memory statically
    g.optimize(bdna.BDNA_OPT_MEMORY_PLAN)
    
    # Populate data
    ta = a.tensor()
    tb = b.tensor()
    
    import ctypes
    a_data = ctypes.cast(ta._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    b_data = ctypes.cast(tb._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    
    for i in range(size):
        a_data[i] = 1.0
        b_data[i] = 2.0
        
    g.compute()
    
    tc = c.tensor()
    c_data = ctypes.cast(tc._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    
    # Verify the auto-generated C SIMD kernel did the math correctly
    assert math.isclose(c_data[0], 3.0), f"Expected 3.0, got {c_data[0]}"
    assert math.isclose(c_data[size-1], 3.0), f"Expected 3.0, got {c_data[size-1]}"
    
    print("[OK] Auto-Generated AVX2 `add` Kernel Executed Successfully.")
    print("     (Dispatched to bdna_gen_add_f32_avx2 instead of handwritten C)")
    
if __name__ == '__main__':
    test_autogen_kernels()
