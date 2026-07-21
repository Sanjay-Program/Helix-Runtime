import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_full_ecosystem():
    print("==================================================")
    print(" BDNA GRAND ECOSYSTEM TEST SUITE (Phase 21) ")
    print("==================================================\n")
    
    bdna.init_runtime(num_threads=4)
    allocator = bdna.BDNAAllocator(10 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    # 1. RL (AlphaZero / PPO simulation)
    state = g.value([1, 84, 84, 4], "state")
    action = g.value([1, 6], "action")
    reward = g.value([1], "reward")
    ppo = g.ppo_step(state, action, reward)
    assert ppo is not None
    print("  [OK] RL (PPO) bound successfully.")

    # 2. Diffusion (Stable Diffusion simulation)
    x = g.value([1, 4, 64, 64], "latent_x")
    time_emb = g.value([1, 256], "time_embedding")
    noise = g.value([1, 4, 64, 64], "noise_pred")
    diff = g.diffusion_step(x, time_emb, noise)
    assert diff is not None
    print("  [OK] Diffusion Step bound successfully.")
    
    # 3. Graph Neural Networks (GCN)
    nodes = g.value([1000, 128], "node_features")
    edges = g.value([2, 5000], "edge_index")
    w = g.value([128, 64], "gnn_weight")
    gnn = g.gcn_layer(nodes, edges, w)
    assert gnn is not None
    print("  [OK] GNN (GCN) bound successfully.")

    # 4. Speech (Whisper simulation)
    audio = g.value([1, 16000], "audio_waveform")
    spec = g.spectrogram(audio)
    assert spec is not None
    print("  [OK] Speech (Spectrogram) bound successfully.")
    
    # 5. Core Math
    matrix = g.value([256, 256], "matrix")
    svd = g.svd(matrix)
    assert svd is not None
    print("  [OK] Math (SVD) bound successfully.")
    
    start = time.time()
    g.compute()
    end = time.time()
    
    print("\n==================================================")
    print(f" Ecosystem graph compiled and executed in {(end - start)*1000:.2f} ms")
    
    bdna.shutdown_runtime()

if __name__ == '__main__':
    test_full_ecosystem()
