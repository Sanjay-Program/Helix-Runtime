import csv
import time
import math
import random

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def relu(x):
    return max(0.0, x)

def benchmark():
    print("==================================================")
    print(" PYTHON BENCHMARK (Pure Python ML vs BDNA C)")
    print("==================================================")
    
    # 1. Load Data
    X = []
    y = []
    with open('weather_data.csv', 'r') as f:
        reader = csv.reader(f)
        next(reader) # skip header
        for row in reader:
            X.append([float(row[0]), float(row[1]), float(row[2]), float(row[3])])
            y.append(float(row[4]))
            
    # Normalize X
    for j in range(4):
        col = [row[j] for row in X]
        mean = sum(col)/len(col)
        std = (sum((v - mean)**2 for v in col)/len(col))**0.5
        if std == 0: std = 1
        for i in range(len(X)):
            X[i][j] = (X[i][j] - mean) / std
            
    # 2. Pure Python Neural Network (Inference)
    print("\n--- Neural Network Inference Benchmark (Pure Python) ---")
    
    # Random Weights
    W1 = [[random.uniform(-0.1, 0.1) for _ in range(16)] for _ in range(4)]
    b1 = [0.0]*16
    W2 = [[random.uniform(-0.1, 0.1) for _ in range(1)] for _ in range(16)]
    b2 = [0.0]
    
    start_time = time.time()
    preds_nn = []
    for i in range(len(X)):
        # Linear 1
        h1 = [b1[j] + sum(X[i][k] * W1[k][j] for k in range(4)) for j in range(16)]
        # ReLU
        h1 = [relu(v) for v in h1]
        # Linear 2
        out = b2[0] + sum(h1[k] * W2[k][0] for k in range(16))
        # Sigmoid
        preds_nn.append(sigmoid(out))
    infer_time = time.time() - start_time
    
    print(f"Data size:       {len(X)} samples")
    print(f"Inference Time:  {infer_time*1000:.2f} ms")
    print(f"Latency/Sample:  {(infer_time*1000000)/len(X):.2f} us")
    
    # 3. Pure Python GBDT (Inference)
    print("\n--- GBDT Inference Benchmark (Pure Python) ---")
    # Simulate 100 trees of depth 3
    trees = []
    for _ in range(100):
        # A simple depth 3 tree mock
        trees.append({
            'split_col': random.randint(0, 3),
            'split_val': random.uniform(-1, 1),
            'left': random.uniform(-0.1, 0.1),
            'right': random.uniform(-0.1, 0.1)
        })
        
    start_time = time.time()
    preds_gbdt = []
    for i in range(len(X)):
        score = 0.0
        for tree in trees:
            if X[i][tree['split_col']] < tree['split_val']:
                score += tree['left']
            else:
                score += tree['right']
        preds_gbdt.append(sigmoid(score))
    infer_time = time.time() - start_time
    
    print(f"Data size:       {len(X)} samples (100 Trees)")
    print(f"Inference Time:  {infer_time*1000:.2f} ms")
    print(f"Latency/Sample:  {(infer_time*1000000)/len(X):.2f} us")
    print("==================================================\n")

if __name__ == '__main__':
    benchmark()
