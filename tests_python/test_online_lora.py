import sys
import os
import ctypes

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_online_lora():
    print("==================================================")
    print(" BDNA ONLINE LORA ADAPTATION (Phase 28) ")
    print("==================================================\n")
    
    bdna.init_runtime()
    allocator = bdna.BDNAAllocator(10 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    in_f = 16
    out_f = 4
    rank = 4
    
    # 1. Base Model Components
    x = g.value([1, in_f], "x")
    w_frozen = g.value([out_f, in_f], "w_frozen")
    
    # 2. LoRA Adapters
    lora_a = g.value([rank, in_f], "lora_a")
    lora_b = g.value([out_f, rank], "lora_b")
    
    # 3. Model Output
    y_pred = g.lora_linear(x, w_frozen, lora_a, lora_b, scaling=1.0)
    
    # 4. Error Signal (Temporal Difference, streaming in from RL environment)
    dy = g.value([1, out_f], "dy")
    
    g.optimize(bdna.BDNA_OPT_MEMORY_PLAN)
    
    # Initialize Memory
    tx = x.tensor()
    tw = w_frozen.tensor()
    ta = lora_a.tensor()
    tb = lora_b.tensor()
    tdy = dy.tensor()
    ty_pred = y_pred.tensor()
    
    x_data = ctypes.cast(tx._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    w_data = ctypes.cast(tw._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    a_data = ctypes.cast(ta._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    b_data = ctypes.cast(tb._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    dy_data = ctypes.cast(tdy._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    y_pred_data = ctypes.cast(ty_pred._ptr.contents.data, ctypes.POINTER(ctypes.c_float))
    
    # Set input X to 1s
    for i in range(in_f): x_data[i] = 1.0
        
    # Frozen weights are all 0s (for easy math verification)
    for i in range(in_f * out_f): w_data[i] = 0.0
        
    # Initialize LoRA Adapters arbitrarily (A=0.1, B=0.1)
    for i in range(rank * in_f): a_data[i] = 0.1
    for i in range(out_f * rank): b_data[i] = 0.1
        
    # Target value we WANT the network to predict
    target_y = [2.0, 2.0, 2.0, 2.0]
    
    print("--- Before Online Adaptation ---")
    g.compute()
    pred = [y_pred_data[i] for i in range(out_f)]
    print(f"Prediction: {pred}")
    print(f"Target:     {target_y}")
    
    # Streaming Adaptation Loop (No Autograd Backward Pass!)
    print("\n--- Streaming RL Adaptation (50 steps) ---")
    for step in range(50):
        # Forward Pass
        g.compute()
        
        # Calculate instantaneous error signal (dy)
        error_sum = 0
        for i in range(out_f):
            dy_data[i] = y_pred_data[i] - target_y[i] # MSE derivative
            error_sum += abs(dy_data[i])
            
        # The magic step: Update LoRA parameters directly in C memory via streaming error!
        bdna.online_lora_step(x, dy, lora_a, lora_b, lr=0.01)
        
        if (step+1) % 5 == 0:
            print(f"Step {step+1}: Error = {error_sum:.4f}, Pred = {y_pred_data[0]:.4f}")
        
    print("\n--- After Online Adaptation ---")
    g.compute()
    pred = [y_pred_data[i] for i in range(out_f)]
    print(f"Prediction: {pred}")
    
    if error_sum < 0.5:
        print("\n[OK] Model successfully adapted in real-time bypassing Autograd!")
    else:
        print("\n[WARNING] Adaptation did not converge correctly.")

if __name__ == '__main__':
    test_online_lora()
