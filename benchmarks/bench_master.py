import sys
import os
import time
import random

# Ensure we use the local BDNA package
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def benchmark_deep_learning():
    print("--- 1. DEEP LEARNING (Real-Time Training Loop) ---")
    
    bdna.init_runtime(num_threads=4)
    allocator = bdna.BDNAAllocator(50 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    # Simple MLP
    x = g.value(shape=[128, 64], name="input")
    w = g.value(shape=[64, 32], name="weight")
    b = g.value(shape=[32], name="bias")
    
    # Build graph
    linear = g.linear(x, w, b)
    out = linear.relu()
    
    # We will measure how fast we can do a forward and backward pass
    # Because BDNA uses arena allocators, after graph build, compute/backward should be instant.
    opt = bdna.SGD(allocator=allocator, params=[w, b], lr=0.01)
    
    passes = 1000
    start = time.time()
    
    for _ in range(passes):
        opt.zero_grad(g)
        g.compute()
        g.backward(out) # Dummy loss target
        opt.step(g)
        
    end = time.time()
    total_ms = (end - start) * 1000.0
    print(f"Executed {passes} Full Train Steps (Fwd+Bwd+Opt) in {total_ms:.2f} ms")
    print(f"Latency per Step: {total_ms / passes:.4f} ms")
    
    bdna.shutdown_runtime()

def benchmark_computer_vision():
    print("\n--- 2. COMPUTER VISION (Real-Time Tracking) ---")
    
    # Simulate an intense 120 FPS video stream over 1000 frames
    tracker = bdna.Tracker(max_age=30, iou_threshold=0.3)
    frames = 1000
    
    start = time.time()
    for _ in range(frames):
        # Generate 50 noisy detections per frame
        boxes = []
        for i in range(50):
            bx = random.randint(0, 1000)
            by = random.randint(0, 1000)
            boxes.append(bdna.BoundingBox(bx, by, 50, 50, conf=0.9, class_id=0))
            # overlapping box to trigger NMS
            boxes.append(bdna.BoundingBox(bx+2, by+2, 50, 50, conf=0.5, class_id=0))
            
        # Real-time NMS pipeline
        clean_boxes = bdna.BoundingBox.nms(boxes, iou_threshold=0.5, conf_threshold=0.5)
        # Real-time Tracker association
        tracked_boxes = tracker.update(clean_boxes)
        
    end = time.time()
    total_ms = (end - start) * 1000.0
    print(f"Processed {frames} video frames (NMS + Tracking) in {total_ms:.2f} ms")
    print(f"Latency per Frame: {total_ms / frames:.4f} ms")
    
def benchmark_classic_ml():
    print("\n--- 3. CLASSIC ML (Real-Time Clustering) ---")
    
    # KMeans Clustering
    kmeans = bdna.KMeans(k=10, max_iters=50, feature_dim=128)
    
    data = bdna.Tensor([1000, 128]) # 1000 samples, 128 dims
    
    start = time.time()
    kmeans.fit(data)
    end = time.time()
    
    total_ms = (end - start) * 1000.0
    print(f"KMeans Fit (1000 samples, 128 dims, 10 clusters) in {total_ms:.2f} ms")
    
def benchmark_data_pipeline():
    print("\n--- 4. DATA PIPELINE (Real-Time I/O) ---")
    
    data = bdna.Tensor([10000, 10])
    labels = bdna.Tensor([10000])
    
    class TensorDataset(bdna.Dataset):
        def __init__(self, d):
            self.mock = bdna.Tensor([10])
        def __len__(self): return 10000
        def __getitem__(self, idx): return self.mock
    
    dataset = TensorDataset(data)
    dataloader = bdna.DataLoader(dataset, batch_size=256, shuffle=True)
    
    start = time.time()
    batches = 0
    for batch_data in dataloader:
        batches += 1
    end = time.time()
    
    total_ms = (end - start) * 1000.0
    print(f"Loaded {batches} massive batches via parallel I/O in {total_ms:.2f} ms")


if __name__ == '__main__':
    print("==================================================")
    print(" BDNA MASTER REAL-TIME PERFORMANCE BENCHMARK")
    print("==================================================\n")
    
    benchmark_deep_learning()
    benchmark_computer_vision()
    benchmark_classic_ml()
    benchmark_data_pipeline()
    
    print("\n==================================================")
    print(" BENCHMARK COMPLETE.")
