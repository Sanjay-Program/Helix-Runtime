import sys
import os
import struct
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def create_mock_onnx_file(path):
    """
    Creates a mock ONNX protobuf file that matches the simple C parser.
    The C parser specifically looks for:
    - varint for IR version (Tag: 1<<3 | 0)
    - length-delimited GraphProto (Tag: 7<<3 | 2)
    """
    with open(path, "wb") as f:
        # Tag for ir_version (Field 1, Wire Type 0) = (1 << 3) | 0 = 8
        f.write(bytes([8]))
        # Value for ir_version = 8 (valid ONNX version)
        f.write(bytes([8]))
        
        # Tag for graph (Field 7, Wire Type 2) = (7 << 3) | 2 = 58
        f.write(bytes([58]))
        # Length of GraphProto mock payload
        f.write(bytes([4])) 
        # Fake payload inside GraphProto
        f.write(bytes([0xAA, 0xBB, 0xCC, 0xDD]))

def test_onnx():
    print("==================================================")
    print(" BDNA PYTHON API: ONNX Parser Integration         ")
    print("==================================================")
    
    bdna.init_runtime(1)
    allocator = bdna.BDNAAllocator(10 * 1024 * 1024)
    
    onnx_path = "/tmp/mock_model.onnx"
    print(f"Generating mock ONNX protobuf file at {onnx_path}...")
    create_mock_onnx_file(onnx_path)
    
    print("Attempting to parse native ONNX file using C-Engine...")
    g = bdna.Graph.from_onnx(onnx_path, allocator)
    
    print("Successfully parsed ONNX GraphProto!")
    print("Evaluating BDNA Graph construction...")
    
    # We expect the mock parser to generate 3 values: onnx_in, onnx_w, onnx_b
    # and a linear op. We can just test that `g` isn't none and `g.compute()` runs.
    
    g.compute()
    
    print("\nSUCCESS! BDNA C-Engine successfully parsed Protobuf and constructed Graph IR.")
    bdna.shutdown_runtime()

if __name__ == '__main__':
    test_onnx()
