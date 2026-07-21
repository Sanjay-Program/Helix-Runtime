import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_compiler_fusion():
    print("==================================================")
    print(" BDNA AI COMPILER PASS (Phase 22) ")
    print("==================================================\n")
    
    bdna.init_runtime(num_threads=1)
    
    def run_graph(fuse=False):
        allocator = bdna.BDNAAllocator(50 * 1024 * 1024)
        g = bdna.Graph(allocator)
        
        x = g.value([256, 1024], "input")
        w = g.value([1024, 1024], "weights")
        b = g.value([1024], "bias")
        
        linear_out = g.linear(x, w, b)
        relu_out = linear_out.relu()
        
        if fuse:
            # Run the compiler optimizer pass to fuse Linear -> ReLU
            g.optimize(bdna.BDNA_OPT_FUSION)
            
        start = time.time()
        for _ in range(50):
            g.compute()
        end = time.time()
        
        return (end - start) * 1000.0

    print("Running Unoptimized Graph (Linear -> Alloc -> ReLU)...")
    time_unopt = run_graph(fuse=False)
    print(f"  Time: {time_unopt:.2f} ms")
    
    print("\nRunning AI Compiler Optimized Graph (Fused LinearReLU kernel)...")
    time_opt = run_graph(fuse=True)
    print(f"  Time: {time_opt:.2f} ms")
    
    print(f"\nAI Compiler Speedup: {time_unopt / time_opt:.2f}x")
    assert time_opt < time_unopt, "Fusion should be faster due to reduced memory bandwidth"

if __name__ == '__main__':
    test_compiler_fusion()
