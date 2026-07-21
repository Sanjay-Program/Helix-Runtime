import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_advanced_llm():
    print("==================================================")
    print(" BDNA ADVANCED LLM RESEARCH TEST SUITE (Phase 17) ")
    print("==================================================\n")
    
    bdna.init_runtime(num_threads=4)
    allocator = bdna.BDNAAllocator(10 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    # Simulate variables
    q = g.value([1, 16, 128, 64], "q")
    k = g.value([1, 16, 128, 64], "k")
    v = g.value([1, 16, 128, 64], "v")
    
    # 1. FlashAttention-3
    print("Testing bdna_graph_flash_attention...")
    attn = g.flash_attention(q, k, v, scale=0.125, causal=True)
    assert attn is not None
    print("  [OK] FlashAttention initialized.")
    
    # 2. Mixture of Experts
    print("Testing bdna_graph_moe_route...")
    x = g.value([128, 512], "x")
    gating = g.value([512, 8], "gating_weights")
    routed = g.moe_route(x, gating, top_k=2, num_experts=8)
    assert routed is not None
    print("  [OK] MoE Router initialized.")
    
    # 3. LoRA (Low-Rank Adaptation)
    print("Testing bdna_graph_lora_linear...")
    w_frozen = g.value([512, 512], "w_frozen")
    lora_a = g.value([512, 16], "lora_a")
    lora_b = g.value([16, 512], "lora_b")
    lora = g.lora_linear(x, w_frozen, lora_a, lora_b, scaling=2.0)
    assert lora is not None
    print("  [OK] LoRA primitive initialized.")
    
    # 4. Mamba (SSM)
    print("Testing bdna_graph_selective_scan...")
    u = g.value([128, 256], "u")
    delta = g.value([128, 256], "delta")
    ssm = g.selective_scan(u, delta)
    assert ssm is not None
    print("  [OK] Mamba Selective Scan initialized.")
    
    # Execution
    start = time.time()
    g.compute()
    end = time.time()
    
    print("\n==================================================")
    print(f" LLM primitives compiled and executed in {(end - start)*1000:.2f} ms")
    
    bdna.shutdown_runtime()

if __name__ == '__main__':
    test_advanced_llm()
