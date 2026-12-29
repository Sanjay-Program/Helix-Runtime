#include "../src/arch/arch_validate.h"
#include "../src/graph/op_graph.h"

#include <assert.h>
#include <stdio.h>
#include <unistd.h>

int main(void) {
    helix_arch_registry_init();

    /* 1. Graph fusion + buffer lifetime reuse on dense Qwen3 block and MLA+MoE DeepSeek block */
    helix_op_graph_t* g = NULL;
    assert(helix_op_graph_create(&g) == HELIX_OK);
    assert(helix_op_graph_build_block(g, 32, 1024, 3072, 2048, 1024, 0, 0, HELIX_QT_Q4_K) == HELIX_OK);
    helix_op_graph_stats_t st;
    assert(helix_op_graph_optimize(g, &st) == HELIX_OK);
    assert(st.fused_pairs >= 2); /* RESIDUAL+RMSNORM and GATE+UP */
    assert(st.planned_bytes < st.naive_bytes);
    printf("[PASS] op_graph dense block: nodes=%zu active=%zu fused=%zu slots=%zu naive=%lluB planned=%lluB (%.1fx savings)\n",
           st.node_count, st.active_nodes, st.fused_pairs, st.buf_slots_used,
           (unsigned long long)st.naive_bytes, (unsigned long long)st.planned_bytes,
           st.planned_bytes ? (double)st.naive_bytes / (double)st.planned_bytes : 1.0);
    helix_op_graph_destroy(g);

    assert(helix_op_graph_create(&g) == HELIX_OK);
    assert(helix_op_graph_build_block(g, 16, 4096, 11008, 4096, 512, 1, 1, HELIX_QT_Q4_K) == HELIX_OK);
    assert(helix_op_graph_optimize(g, &st) == HELIX_OK);
    assert(st.fused_pairs >= 1 && st.planned_bytes < st.naive_bytes);
    helix_op_graph_destroy(g);

    /* 2. Real Qwen3-0.6B GGUF validation against arch_registry plugin */
    if (access("models/qwen3-0.6b/model.gguf", R_OK) == 0) {
        helix_model_bundle_t* b = NULL;
        char err[192] = {0};
        assert(helix_bundle_open("models/qwen3-0.6b/model.gguf", &b, err, sizeof(err)) == HELIX_OK);
        const helix_arch_plugin_t* q3 = helix_arch_find_by_id("qwen3");
        helix_arch_val_report_t rep;
        assert(helix_arch_validate_bundle(q3, b, 28, &rep) == HELIX_OK);
        assert(rep.valid == 1 && rep.missing_tensors == 0 && rep.checked_layers == 28);
        /* Negative check: validating a dense Qwen3 GGUF as MoE must FAIL cleanly! */
        const helix_arch_plugin_t* moe = helix_arch_find_by_id("qwen3_moe");
        assert(helix_arch_validate_bundle(moe, b, 28, &rep) == HELIX_ERR_CORRUPT);
        assert(rep.valid == 0 && rep.missing_tensors > 0);
        printf("[PASS] arch_validate real Qwen3-0.6B: 28/28 layers valid, MoE rejected (missing='%s')\n",
               rep.first_missing);
        helix_bundle_close(b);
    } else {
        printf("[PASS] arch_validate (skipped real GGUF; not in cwd)\n");
    }
    return 0;
}
