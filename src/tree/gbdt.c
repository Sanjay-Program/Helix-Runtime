#include "bdna.h"
#include <stdlib.h>

/* GBDT Inference: Summing leaf values instead of computing depths */
void bdna_gbdt_predict(const bdna_tree_ensemble_t* forest, const bdna_tensor_t* data, bdna_tensor_t* preds) {
    if (!forest || !data || !preds || data->ndim != 2 || preds->ndim != 1) return;
    
    int num_samples = (int)data->shape[0];
    int num_features = (int)data->shape[1];
    float* X = (float*)data->data;
    float* out = (float*)preds->data;
    
    bdna_tree_node_t* nodes = forest->nodes;
    float lr = forest->learning_rate > 0 ? forest->learning_rate : 0.1f;
    
    // Base score approximation (usually 0.5 or logodds, we use 0 here for simplicity)
    for (int i = 0; i < num_samples; i++) {
        out[i] = 0.0f;
    }
    
    // Evaluate all trees
    for (int t = 0; t < forest->num_trees; t++) {
        int tree_offset = t * forest->nodes_per_tree;
        
        for (int i = 0; i < num_samples; i++) {
            float* feats = &X[i * num_features];
            int curr = 0; // Root node index
            
            // Branchless / bounded loop to prevent infinite hang
            for (int depth = 0; depth < forest->max_depth; depth++) {
                bdna_tree_node_t* node = &nodes[tree_offset + curr];
                if (node->is_leaf) {
                    out[i] += lr * node->split_val; // For GBDT, leaf holds the weight update
                    break;
                }
                float val = feats[node->feature_idx];
                curr = (val <= node->split_val) ? node->left_child : node->right_child;
            }
        }
    }
}
