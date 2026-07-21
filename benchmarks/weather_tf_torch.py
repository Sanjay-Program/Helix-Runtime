"""
Weather Prediction Baseline (TensorFlow & PyTorch)
Parses data/weather_data.csv, executes an MLP (4->16->8->1) with constant weights (0.1),
and calculates MSE Loss against target.
"""
import csv

def load_data(filepath):
    features = []
    targets = []
    try:
        with open(filepath, 'r') as f:
            reader = csv.reader(f)
            next(reader) # skip header
            for row in reader:
                features.append([float(x) for x in row[:4]])
                targets.append([float(row[4])])
    except FileNotFoundError:
        print(f"Error: {filepath} not found.")
    return features, targets

def run_pytorch():
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("[PyTorch] Not installed. Please run `pip install torch`")
        return

    print("Running PyTorch Weather Benchmark...")
    features_list, targets_list = load_data('../data/weather_data.csv')
    if not features_list: return
    
    features = torch.tensor(features_list, dtype=torch.float32)
    targets = torch.tensor(targets_list, dtype=torch.float32)
    
    # 3-Layer MLP (4 -> 16 -> 8 -> 1)
    model = nn.Sequential(
        nn.Linear(4, 16, bias=False),
        nn.ReLU(),
        nn.Linear(16, 8, bias=False),
        nn.ReLU(),
        nn.Linear(8, 1, bias=False)
    )
    
    # Initialize all weights to 0.1 for parity with C runtime
    with torch.no_grad():
        for param in model.parameters():
            nn.init.constant_(param, 0.1)
    
    # Forward pass
    with torch.no_grad():
        pred = model(features)
        
    mse = torch.mean((pred - targets) ** 2).item()
    print(f"  -> PyTorch Prediction [Row 0]: {pred[0].item():.4f} (Target: {targets[0].item():.4f})")
    print(f"  -> PyTorch Mean Squared Error: {mse:.6f}")


def run_tensorflow():
    try:
        import tensorflow as tf
    except ImportError:
        print("[TensorFlow] Not installed. Please run `pip install tensorflow`")
        return

    print("\nRunning TensorFlow Weather Benchmark...")
    features_list, targets_list = load_data('../data/weather_data.csv')
    if not features_list: return
    
    features = tf.constant(features_list, dtype=tf.float32)
    targets = tf.constant(targets_list, dtype=tf.float32)
    
    # 3-Layer MLP
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation='relu', input_shape=(4,), use_bias=False,
                              kernel_initializer=tf.keras.initializers.Constant(0.1)),
        tf.keras.layers.Dense(8, activation='relu', use_bias=False,
                              kernel_initializer=tf.keras.initializers.Constant(0.1)),
        tf.keras.layers.Dense(1, use_bias=False,
                              kernel_initializer=tf.keras.initializers.Constant(0.1))
    ])
    
    # Forward pass
    pred = model(features)
    mse = tf.reduce_mean(tf.square(pred - targets)).numpy()
    
    print(f"  -> TF Prediction [Row 0]: {pred[0][0].numpy():.4f} (Target: {targets[0][0].numpy():.4f})")
    print(f"  -> TF Mean Squared Error: {mse:.6f}")


if __name__ == "__main__":
    print("==============================================")
    print(" WEATHER PREDICTION BENCHMARK (PYTHON)        ")
    print("==============================================")
    run_pytorch()
    run_tensorflow()
