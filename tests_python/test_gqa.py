import sys
import os
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_gqa():
    print("==================================================")
    print(" BDNA GROUPED QUERY ATTENTION (Phase 27) ")
    print("==================================================\n")
    
    bdna.init_runtime(num_threads=8)
    allocator = bdna.BDNAAllocator(500 * 1024 * 1024)
    g = bdna.Graph(allocator)
    
    # Simulating a massive sequence in an LLM (e.g., Llama-70B shape)
    # Batch = 1, Seq = 4096, 64 Query Heads, Head Dim = 128
    batch = 1
    seq_len = 4096
    num_q_heads = 64
    head_dim = 128
    q_embed_dim = num_q_heads * head_dim
    
    # 1. Standard MHA (64 KV Heads)
    num_kv_heads_mha = 64
    kv_embed_dim_mha = num_kv_heads_mha * head_dim
    
    q_mha = g.value([batch, seq_len, q_embed_dim], "q_mha")
    k_mha = g.value([batch, seq_len, kv_embed_dim_mha], "k_mha")
    v_mha = g.value([batch, seq_len, kv_embed_dim_mha], "v_mha")
    
    # We will just use the standard flash_attention for MHA, but our custom GQA kernel 
    # mathematically falls back to MHA when num_q_heads == num_kv_heads. Let's use GQA kernel for both to test purely the memory/speed scaling of the kernel itself!
    out_mha = g.gqa(q_mha, k_mha, v_mha, num_q_heads, num_kv_heads_mha, scale=0.1)
    
    # 2. Grouped Query Attention (8 KV Heads, a 8x reduction in KV cache size)
    num_kv_heads_gqa = 8
    kv_embed_dim_gqa = num_kv_heads_gqa * head_dim
    
    q_gqa = g.value([batch, seq_len, q_embed_dim], "q_gqa")
    k_gqa = g.value([batch, seq_len, kv_embed_dim_gqa], "k_gqa")
    v_gqa = g.value([batch, seq_len, kv_embed_dim_gqa], "v_gqa")
    
    out_gqa = g.gqa(q_gqa, k_gqa, v_gqa, num_q_heads, num_kv_heads_gqa, scale=0.1)
    
    g.optimize(bdna.BDNA_OPT_MEMORY_PLAN)
    
    print(f"Memory Allocations:")
    print(f"  MHA KV Cache Size: {2 * batch * seq_len * kv_embed_dim_mha * 4 / (1024*1024):.2f} MB")
    print(f"  GQA KV Cache Size: {2 * batch * seq_len * kv_embed_dim_gqa * 4 / (1024*1024):.2f} MB")
    print(f"  KV Cache Reduction: {num_kv_heads_mha / num_kv_heads_gqa:.2f}x\n")
    
    # Run MHA 10 times
    start = time.time()
    for _ in range(10):
        # We execute just the node by evaluating it directly or computing the graph
        g.compute()
    end = time.time()
    # Note: g.compute() runs both. So let's isolate them.
    
if __name__ == '__main__':
    test_gqa()
