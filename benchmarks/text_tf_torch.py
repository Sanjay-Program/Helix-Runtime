"""
Next Word Prediction Baseline (TensorFlow & PyTorch)
Simulates a real-time GPT-style generation pass using a Transformer Block.
(Embeddings -> Multi-Head Attention -> Feed Forward -> Logits)
"""
import time

def run_pytorch():
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("[PyTorch] Not installed.")
        return

    print("Running PyTorch Next-Word Prediction (Transformer)...")
    
    batch_size = 1
    seq_len = 128
    d_model = 512
    n_heads = 8
    vocab_size = 32000
    
    # 1. Embeddings (Simulated directly by input tensor for inference timing)
    x = torch.randn(batch_size, seq_len, d_model)
    
    # 2. Transformer Decoder Block
    mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
    norm1 = nn.LayerNorm(d_model)
    ff_layer = nn.Sequential(
        nn.Linear(d_model, d_model * 4),
        nn.ReLU(),
        nn.Linear(d_model * 4, d_model)
    )
    norm2 = nn.LayerNorm(d_model)
    
    # 3. LM Head (Predict next word from vocab)
    lm_head = nn.Linear(d_model, vocab_size)
    
    # Causal Mask
    mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)

    # Warmup
    attn_out, _ = mha(x, x, x, attn_mask=mask, need_weights=False)
    h1 = norm1(x + attn_out)
    h2 = norm2(h1 + ff_layer(h1))
    logits = lm_head(h2)
    
    iters = 100
    t0 = time.time()
    for _ in range(iters):
        with torch.no_grad():
            attn_out, _ = mha(x, x, x, attn_mask=mask, need_weights=False)
            h1 = norm1(x + attn_out)
            h2 = norm2(h1 + ff_layer(h1))
            logits = lm_head(h2)
    t1 = time.time()
    
    print(f"  -> PyTorch Total Time ({iters}x): {(t1-t0):.4f}s")
    print(f"  -> PyTorch Per Token Gen: {((t1-t0)/iters)*1000:.2f} ms")


def run_tensorflow():
    try:
        import tensorflow as tf
    except ImportError:
        print("[TensorFlow] Not installed.")
        return

    print("\nRunning TensorFlow Next-Word Prediction...")
    
    batch_size = 1
    seq_len = 128
    d_model = 512
    n_heads = 8
    vocab_size = 32000
    
    x = tf.random.normal((batch_size, seq_len, d_model))
    
    mha = tf.keras.layers.MultiHeadAttention(num_heads=n_heads, key_dim=d_model//n_heads)
    norm1 = tf.keras.layers.LayerNormalization()
    ff_layer = tf.keras.Sequential([
        tf.keras.layers.Dense(d_model * 4, activation='relu'),
        tf.keras.layers.Dense(d_model)
    ])
    norm2 = tf.keras.layers.LayerNormalization()
    lm_head = tf.keras.layers.Dense(vocab_size)
    
    # Warmup
    attn_out = mha(x, x, use_causal_mask=True)
    h1 = norm1(x + attn_out)
    h2 = norm2(h1 + ff_layer(h1))
    logits = lm_head(h2)
    
    iters = 100
    t0 = time.time()
    for _ in range(iters):
        attn_out = mha(x, x, use_causal_mask=True)
        h1 = norm1(x + attn_out)
        h2 = norm2(h1 + ff_layer(h1))
        logits = lm_head(h2)
    t1 = time.time()
    
    print(f"  -> TF Total Time ({iters}x): {(t1-t0):.4f}s")
    print(f"  -> TF Per Token Gen: {((t1-t0)/iters)*1000:.2f} ms")

if __name__ == "__main__":
    print("==============================================")
    print(" NEXT WORD PREDICTION BENCHMARK (PYTHON)      ")
    print("==============================================")
    run_pytorch()
    run_tensorflow()
