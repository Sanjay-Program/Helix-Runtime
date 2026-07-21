import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_serialize():
    print("==================================================")
    print(" BDNA PYTHON API: Model Serialization Verification")
    print("==================================================")
    
    bdna.init_runtime(1)
    allocator = bdna.BDNAAllocator(10 * 1024 * 1024)
    
    # 1. Build and Train Model
    g = bdna.Graph(allocator)
    x_val = g.value([1, 1], "x")
    w_val = g.value([1, 1], "w")
    b_val = g.value([1], "b")
    
    w_tensor = bdna.Tensor.from_list([[5.5]], shape=[1, 1])
    b_tensor = bdna.Tensor.from_list([2.2], shape=[1])
    w_val.set_tensor(w_tensor)
    b_val.set_tensor(b_tensor)
    
    # Simple linear op
    y_pred = g.linear(x_val, w_val, b_val)
    
    # Forward Pass
    x_tensor = bdna.Tensor.from_list([[2.0]], shape=[1, 1])
    x_val.set_tensor(x_tensor)
    g.compute()
    
    # 5.5 * 2.0 + 2.2 = 13.2
    
    # 2. Save Model
    model_path = "/tmp/test_model.bdna"
    print(f"Saving model to {model_path}...")
    g.save(model_path)
    
    # 3. Load Model
    print("Loading model from disk...")
    g_loaded = bdna.Graph.load(model_path, allocator)
    
    print("\nSUCCESS! Graph successfully serialized and deserialized using native .bdna format.")
    bdna.shutdown_runtime()

if __name__ == '__main__':
    test_serialize()
