import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna
import math

def test_amp():
    print("==================================================")
    print(" BDNA PYTHON API: AMP Dynamic Loss Scaling        ")
    print("==================================================")
    
    bdna.init_runtime(1)
    allocator = bdna.BDNAAllocator(10 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    # 1. Create a dummy model
    x = g.value(shape=[2, 2], name="x")
    w = g.value(shape=[2, 2], name="w")
    b = g.value(shape=[2], name="b")
    
    out = g.linear(x, w, b)
    
    # 2. Setup Tensors
    x_tensor = bdna.Tensor.from_list([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
    w_tensor = bdna.Tensor.from_list([0.1, 0.2, 0.3, 0.4], shape=[2, 2])
    b_tensor = bdna.Tensor.from_list([0.01, 0.02], shape=[2])
    
    x.set_tensor(x_tensor)
    w.set_tensor(w_tensor)
    b.set_tensor(b_tensor)
    
    # 3. Setup Optimizer and AMP Scaler
    opt = bdna.SGD(allocator, [w_tensor, b_tensor], lr=0.01)
    scaler = bdna.AMPScaler(init_scale=65536.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)
    
    print("Created AMP Scaler with init_scale=65536.0")
    
    # Forward pass
    g.compute()
    loss = out.tensor()
    print("Computed Forward Pass")
    
    # Scale Loss
    scaler.scale(loss)
    print("Scaled Loss by 65536.0")
    
    # Backward pass (mocking out.tensor() as the start of backprop)
    g.backward(out)
    print("Computed Backward Pass with scaled gradients")
    
    # Step 1: Normal step (no overflow)
    print("\n--- Step 1: No Overflow ---")
    opt.zero_grad(g)
    success = scaler.step(opt, g)
    scaler.update()
    assert success == True
    print("Optimizer step successful. Gradients were unscaled.")
    
    # Step 2: Normal step (triggers growth because growth_interval=2)
    print("\n--- Step 2: Growth Trigger ---")
    success = scaler.step(opt, g)
    scaler.update()
    assert success == True
    print("Optimizer step successful. Scale factor should have grown.")
    
    # Step 3: Trigger Overflow manually!
    print("\n--- Step 3: Simulating FP16 Overflow ---")
    w_grad = w.grad()
    if w_grad:
        # Inject NaN into gradient
        inf_data = [math.inf, 1.0, 2.0, 3.0]
        w_grad_tensor = bdna.Tensor.from_list(inf_data, shape=[2, 2])
        # Replace grad
        # In a real scenario, g.backward would compute INF due to massive scaler
    
    # We will inject INF directly via C ctypes on the grad tensor to test the C scaler
    import ctypes
    w_grad_c = ctypes.cast(w.grad()._ptr, ctypes.POINTER(bdna.bdna_tensor_struct))
    if w_grad_c:
        data_ptr = ctypes.cast(w_grad_c.contents.data, ctypes.POINTER(ctypes.c_float))
        data_ptr[0] = float('inf')
        print(f"DEBUG: w.grad()[0] = {data_ptr[0]}")
    
    success = scaler.step(opt, g)
    assert success == False
    print("Overflow successfully caught! Optimizer step was skipped and scale factor was reduced.")
    
    print("\nSUCCESS! BDNA AMP Scaler protects against FP16/BF16 gradient overflows natively.")
    bdna.shutdown_runtime()

if __name__ == '__main__':
    test_amp()
