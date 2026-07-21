#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA MEDUSA TREE ATTENTION (Phase 45)\n");
    printf("==================================================\n\n");
    
    int history_len = 2; // Verified tokens in KV Cache
    int num_candidates = 5; // Medusa speculative tokens
    
    // Define Medusa Tree Topology
    // Root branches into Candidate 0 and Candidate 1.
    // Candidate 1 branches into Candidate 2 and Candidate 3.
    // Candidate 3 branches into Candidate 4.
    // Graph:
    // ROOT(History)
    // ├── C0
    // └── C1
    //     ├── C2
    //     └── C3
    //         └── C4
    
    int parent_indices[] = {-1, -1, 1, 1, 3}; // -1 means parent is the ROOT (History)
    
    int total_len = history_len + num_candidates;
    float* mask = (float*)malloc(num_candidates * total_len * sizeof(float));
    
    // Execute Medusa Engine
    bdna_medusa_tree_mask_f32(mask, parent_indices, num_candidates, history_len);
    
    printf("History Length: %d tokens\n", history_len);
    printf("Speculative Candidates: %d tokens\n\n", num_candidates);
    
    printf("Generated Tree Attention Mask:\n");
    printf("   H0 H1 | C0 C1 C2 C3 C4\n");
    printf("---------------------------\n");
    
    int valid = 1;
    for (int i = 0; i < num_candidates; i++) {
        printf("C%d: ", i);
        for (int j = 0; j < total_len; j++) {
            float val = mask[i * total_len + j];
            if (val == 0.0f) {
                printf(" 1 ");
            } else {
                printf(" 0 ");
            }
        }
        printf("\n");
    }
    
    // Specific Validation Check for C4
    // C4 should attend to: H0, H1 (history), C1 (parent), C3 (parent of parent), C4 (self)
    // C4 should NOT attend to: C0 (parallel branch), C2 (parallel branch to C3)
    float* c4_row = mask + 4 * total_len;
    if (c4_row[0] != 0.0f || c4_row[1] != 0.0f) valid = 0; // H0, H1
    if (c4_row[2 + 1] != 0.0f) valid = 0; // C1
    if (c4_row[2 + 3] != 0.0f) valid = 0; // C3
    if (c4_row[2 + 4] != 0.0f) valid = 0; // C4
    
    if (c4_row[2 + 0] == 0.0f) valid = 0; // C0 (Blocked)
    if (c4_row[2 + 2] == 0.0f) valid = 0; // C2 (Blocked)
    
    if (valid) {
        printf("\n[SUCCESS] Medusa Tree Attention accurately isolated causal branches!\n");
        printf("A single LLM can now process multiple parallel token branches simultaneously!\n");
    } else {
        printf("\n[ERROR] Mathematical Divergence in Tree Mask.\n");
    }
    
    free(mask);
    return 0;
}
