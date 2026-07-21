import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_autograd_graph():
    print("==================================================")
    print(" BDNA PYTHON API: Autograd & Graph Verification")
    print("==================================================")
    
    bdna.init_runtime(4)
    allocator = bdna.BDNAAllocator(10 * 1024 * 1024) # 10MB arena
    
    g = bdna.Graph(allocator)
    
    # Create computational nodes
    x_val = g.value([1, 4], "x")
    w_val = g.value([16, 4], "w")
    b_val = g.value([16], "b")
    
    # Graph: h = relu(x @ w.T + b)
    h_val = g.linear(x_val, w_val, b_val)
    out_val = h_val.relu()
    
    # Initialize real data using python lists
    x_list = [[2.0, 2.0, 2.0, 2.0]]
    w_list = [[0.5, 0.5, 0.5, 0.5] for _ in range(16)]
    b_list = [0.0] * 16
    
    # Bind tensors to graph
    x_val.set_tensor(bdna.Tensor.from_list(x_list, shape=[1, 4]))
    w_val.set_tensor(bdna.Tensor.from_list(w_list, shape=[16, 4]))
    b_val.set_tensor(bdna.Tensor.from_list(b_list, shape=[16]))
    
    print("Running Forward Pass (bdna_graph_compute)...")
    g.compute()
    
    # Fake loss gradient (ones)
    loss_grad = [[1.0] * 16]
    loss_tensor = bdna.Tensor.from_list(loss_grad, shape=[1, 16])
    
    print("Running Backward Pass (bdna_graph_backward)...")
    out_val.set_tensor(loss_tensor) # Temporary setup for backward
    g.backward(out_val)
    
    print("Fetching Gradients...")
    grad_w = w_val.grad()
    
    if grad_w is None:
        print("ERROR: grad_w is None! Autograd failed.")
        sys.exit(1)
        
    grad_w_list = grad_w.to_list()
    
    print(f"Gradient W num elements: {len(grad_w_list)}")
    print(f"Gradient W[0]: {grad_w_list[0]}")
    
    print("\nSUCCESS! Python bindings constructed graph and executed Autograd natively in C.")
    
    bdna.shutdown_runtime()

if __name__ == '__main__':
    test_autograd_graph()
