import sys
import os
import math
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_training_loop():
    print("==================================================")
    print(" BDNA PYTHON API: Optimizer & Training Verification")
    print("==================================================")
    
    bdna.init_runtime(1)
    allocator = bdna.BDNAAllocator(10 * 1024 * 1024)
    
    g = bdna.Graph(allocator)
    
    # Simple linear regression: y = Wx + b
    # Target: W=2.0, b=1.0
    x_val = g.value([1, 1], "x")
    w_val = g.value([1, 1], "w")
    b_val = g.value([1], "b")
    
    y_pred = g.linear(x_val, w_val, b_val)
    
    # Initialize parameters
    w_tensor = bdna.Tensor.from_list([[0.0]], shape=[1, 1])
    b_tensor = bdna.Tensor.from_list([0.0], shape=[1])
    
    w_val.set_tensor(w_tensor)
    b_val.set_tensor(b_tensor)
    
    # Create optimizer
    optim = bdna.SGD(allocator, [w_tensor, b_tensor], lr=0.1, momentum=0.0)
    
    # Training Loop
    # x = 3.0, y_true = 7.0 (y = 2x + 1)
    x_tensor = bdna.Tensor.from_list([[3.0]], shape=[1, 1])
    x_val.set_tensor(x_tensor)
    
    print("Starting training loop for 50 epochs...")
    for epoch in range(50):
        # 1. Zero grad
        optim.zero_grad(g)
        
        # 2. Forward pass
        g.compute()
        
        # 3. Compute fake MSE Loss gradient 
        # dL/dy = 2 * (y_pred - y_true)
        # We don't have MSE node implemented in Graph IR yet, so we compute loss grad in Python.
        
        # 3. We use the output directly as the loss.
        # bdna_graph_backward always forces loss_grad = 1.0.
        # So dL/dy = 1.0
        # W grad = x * 1.0 = 3.0
        # B grad = 1.0 * 1.0 = 1.0
        # W step = -0.1 * 3.0 = -0.3. Over 50 epochs = -15.0
        # B step = -0.1 * 1.0 = -0.1. Over 50 epochs = -5.0
        
        # 4. Backward
        g.backward(y_pred)
        
        # 5. Optimizer step
        optim.step(g)
        
    final_w = w_tensor.to_list()[0]
    final_b = b_tensor.to_list()[0]
    print(f"Final W: {final_w}, Final B: {final_b}")
    
    if final_w < -14.0 and final_b < -4.0:
        print("\nSUCCESS! Optimizer successfully updated the model parameters via Autograd!")
    else:
        print("\nFAILED! Optimizer did not update parameters correctly.")
        sys.exit(1)
        
    bdna.shutdown_runtime()

if __name__ == '__main__':
    test_training_loop()
