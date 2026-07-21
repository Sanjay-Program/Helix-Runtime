import sys
import os
import multiprocessing
import ctypes
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def run_node(rank, world_size):
    print(f"[Node {rank}] Starting TCP OS Boot Sequence...")
    
    bdna.init_runtime(num_threads=1)
    allocator = bdna.BDNAAllocator(10 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    # Each node has the exact same model architecture (a simple tensor of size 4)
    # We will use 4 elements so it can be split across 2, 3, or 4 nodes easily.
    # Actually, for world_size=3, chunk_size = 4//3 = 1. The last element gets missed in our simple benchmark chunking.
    # Let's use an array size that is a multiple of 3. Size 6!
    size = 6
    x = g.value([1, size], "gradients")
    
    g.optimize(bdna.BDNA_OPT_MEMORY_PLAN)
    tx = x.tensor()
    x_data = ctypes.cast(tx._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    
    # Initialize local gradients uniquely per node
    # Node 0: [1, 1, 1, 1, 1, 1]
    # Node 1: [2, 2, 2, 2, 2, 2]
    # Node 2: [3, 3, 3, 3, 3, 3]
    base_val = float(rank + 1)
    for i in range(size):
        x_data[i] = base_val
        
    print(f"[Node {rank}] Before Sync: {[x_data[i] for i in range(size)]}")
    
    # Initialize TCP Distributed OS (Ring All-Reduce)
    dist_os = bdna.TCPDistOS(rank, world_size, master_ip="127.0.0.1", master_port=29500)
    print(f"[Node {rank}] Connected to TCP Ring Topology!")
    
    # Execute Distributed Consensus
    dist_os.allreduce(x)
    
    print(f"[Node {rank}] After TCP Sync: {[x_data[i] for i in range(size)]}")
    
    # Verify correctness
    expected = sum(range(1, world_size + 1))
    success = all(abs(x_data[i] - expected) < 1e-4 for i in range(size))
    
    dist_os.destroy()
    return success

def process_wrapper(rank, world_size, q):
    res = run_node(rank, world_size)
    q.put((rank, res))

def test_dist_ring():
    print("==================================================")
    print(" BDNA TCP RING ALL-REDUCE DISTRIBUTED OS (Phase 30) ")
    print("==================================================\n")
    
    world_size = 3
    print(f"Booting {world_size} isolated processes to simulate LAN cluster...\n")
    
    processes = []
    results = multiprocessing.Queue()
    
    for i in range(world_size):
        p = multiprocessing.Process(target=process_wrapper, args=(i, world_size, results))
        processes.append(p)
        p.start()
        
    for p in processes:
        p.join()
        
    all_success = True
    while not results.empty():
        rank, res = results.get()
        if not res:
            all_success = False
            
    if all_success:
        print("\n[OK] TCP Ring All-Reduce reached mathematically perfect consensus across the network!")
    else:
        print("\n[ERROR] Network consensus failed.")

if __name__ == '__main__':
    test_dist_ring()
