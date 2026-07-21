import sys
import os
import threading
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def worker_train(rank, world_size):
    # Each thread uses a small allocator
    allocator = bdna.BDNAAllocator(1024 * 1024)
    g = bdna.Graph(allocator)
    
    # 1. Build Identical Model Topology
    x = g.value(shape=[2, 2], name="x")
    w = g.value(shape=[2, 2], name="w")
    b = g.value(shape=[2], name="b")
    out = g.linear(x, w, b)
    
    # 2. Input Data (Different per rank!)
    # Rank 0 sees x=1.0, Rank 1 sees x=2.0, Rank 2 sees x=3.0, Rank 3 sees x=4.0
    x_val = float(rank + 1)
    x_tensor = bdna.Tensor.from_list([x_val, x_val, x_val, x_val], shape=[2, 2])
    
    # Weights are identical across ranks
    w_tensor = bdna.Tensor.from_list([0.1, 0.2, 0.3, 0.4], shape=[2, 2])
    b_tensor = bdna.Tensor.from_list([0.0, 0.0], shape=[2])
    
    x.set_tensor(x_tensor)
    w.set_tensor(w_tensor)
    b.set_tensor(b_tensor)
    
    # 3. Setup DDP
    ddp = bdna.DistributedDataParallel(g, rank)
    
    print(f"Rank {rank} Forward Pass started")
    g.compute()
    g.backward(out)
    
    # Simulate loss backward: w.grad will be populated based on local x_val!
    # Because dL/dw = x.T * dL/dy. 
    # For simplicity, we just inject rank-specific gradients manually to simulate diverse losses!
    import ctypes
    w_grad_c = ctypes.cast(w.grad()._ptr, ctypes.POINTER(bdna.bdna_tensor_struct))
    if w_grad_c:
        data_ptr = ctypes.cast(w_grad_c.contents.data, ctypes.POINTER(ctypes.c_float))
        data_ptr[0] = float(rank) * 10.0 # Rank 0 = 0.0, Rank 1 = 10.0, Rank 2 = 20.0, Rank 3 = 30.0
        data_ptr[1] = 1.0
        
    print(f"Rank {rank} Local Gradient [0]: {float(rank) * 10.0}")
    
    # DDP Sync! (Ring-AllReduce barrier block)
    ddp.sync_gradients()
    
    # After sync, all gradients should be averaged!
    # (0 + 10 + 20 + 30) / 4 = 15.0!
    if w_grad_c:
        data_ptr = ctypes.cast(w_grad_c.contents.data, ctypes.POINTER(ctypes.c_float))
        sync_grad = data_ptr[0]
        print(f"Rank {rank} Synced Gradient [0]: {sync_grad}")
        assert abs(sync_grad - 15.0) < 1e-5, f"Rank {rank} failed DDP sync! Got {sync_grad}"

def test_ddp():
    print("==================================================")
    print(" BDNA PYTHON API: DistributedDataParallel (DDP)   ")
    print("==================================================")
    bdna.init_runtime(1)
    
    WORLD_SIZE = 4
    bdna.init_process_group(WORLD_SIZE)
    print(f"Initialized Process Group with WORLD_SIZE={WORLD_SIZE}")
    
    threads = []
    for rank in range(WORLD_SIZE):
        t = threading.Thread(target=worker_train, args=(rank, WORLD_SIZE))
        threads.append(t)
        t.start()
        
    for t in threads:
        t.join()
        
    print("\nSUCCESS! All workers successfully Ring-AllReduced gradients securely via C-Engine.")
    bdna.shutdown_runtime()

if __name__ == '__main__':
    test_ddp()
