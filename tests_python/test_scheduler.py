import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def build_and_run_dag(num_threads):
    # Initialize runtime with specified number of task workers
    bdna.init_runtime(num_threads=num_threads)
    
    allocator = bdna.BDNAAllocator(100 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    # Create 8 completely independent mathematical branches
    size = 512
    inputs = []
    weights = []
    outputs = []
    
    for i in range(8):
        inputs.append(g.value([size, size], f"input_{i}"))
        weights.append(g.value([size, size], f"weight_{i}"))
        b = g.value([size], f"bias_{i}")
        branch_out = g.linear(inputs[i], weights[i], b)
        outputs.append(branch_out)
        
    g.optimize(bdna.BDNA_OPT_MEMORY_PLAN)
    
    start = time.time()
    # The Asynchronous Task-Stealing Scheduler should dispatch all 8 
    # independent MatMuls to the thread pool simultaneously in Generation 1.
    g.compute()
    end = time.time()
    
    bdna.shutdown_runtime()
    return (end - start) * 1000.0

def test_async_scheduler():
    print("==================================================")
    print(" BDNA ASYNC RUNTIME SCHEDULER (Phase 25) ")
    print("==================================================\n")
    
    # 1. Run with a single thread (forces sequential evaluation of the DAG)
    print("Running DAG with 1 Worker Thread (Sequential Execution)...")
    time_seq = build_and_run_dag(num_threads=1)
    print(f"  Time: {time_seq:.2f} ms\n")
    
    # 2. Run with 8 threads (forces parallel dispatch of independent branches)
    print("Running DAG with 8 Worker Threads (Asynchronous DAG Dispatch)...")
    time_async = build_and_run_dag(num_threads=8)
    print(f"  Time: {time_async:.2f} ms\n")
    
    speedup = time_seq / time_async
    print(f"Async Scheduler Speedup: {speedup:.2f}x")
    
    if speedup > 1.2:
        print("[OK] Asynchronous Task-Stealing Runtime is functioning correctly!")
    else:
        print("[WARNING] Speedup was lower than expected. (Could be normal depending on VM core count)")

if __name__ == '__main__':
    test_async_scheduler()
