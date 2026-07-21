/*
 * BDNA Tree Ensemble Core - Isolation Forest, Decision Trees
 * Branchless traversal for cache efficiency
 */
#include "bdna.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

bdna_tree_ensemble_t* bdna_tree_ensemble_create(int num_trees, int max_depth, int num_features) {
    bdna_tree_ensemble_t* forest = (bdna_tree_ensemble_t*)calloc(1, sizeof(bdna_tree_ensemble_t));
    if (!forest) return NULL;
    forest->num_trees = num_trees;
    forest->max_depth = max_depth;
    forest->nodes_per_tree = (1 << (max_depth + 1)) - 1;
    forest->num_features = num_features;
    int total_nodes = num_trees * forest->nodes_per_tree;
    forest->nodes = (bdna_tree_node_t*)calloc(total_nodes, sizeof(bdna_tree_node_t));
    forest->feature_min = (float*)calloc(num_features, sizeof(float));
    forest->feature_max = (float*)calloc(num_features, sizeof(float));
    if (!forest->nodes || !forest->feature_min || !forest->feature_max) {
        free(forest->nodes); free(forest->feature_min); free(forest->feature_max); free(forest);
        return NULL;
    }
    return forest;
}

void bdna_tree_ensemble_destroy(bdna_tree_ensemble_t* forest) {
    if (!forest) return;
    free(forest->nodes);
    free(forest->feature_min);
    free(forest->feature_max);
    free(forest);
}

/* Branchless tree evaluation using cmov-style logic */
float bdna_tree_evaluate_branchless(const bdna_tree_ensemble_t* forest, const float* sample, int tree_idx) {
    int base = tree_idx * forest->nodes_per_tree;
    int node_idx = 0;
    float depth = 0.0f;

    while (node_idx < forest->nodes_per_tree) {
        bdna_tree_node_t* node = &forest->nodes[base + node_idx];
        if (node->is_leaf) {
            depth = (float)node->depth;
            break;
        }
        /* Branchless: compute both children, select with conditional */
        int left = node->left_child;
        int right = node->right_child;
        float val = sample[node->feature_idx];
        int go_left = (val <= node->split_val) ? 1 : 0;
        node_idx = go_left ? left : right;
        depth += 1.0f;

        /* Safety: prevent infinite loop on corrupt data */
        if (node_idx == 0 || node_idx >= forest->nodes_per_tree) break;
    }
    return depth;
}

float bdna_tree_ensemble_evaluate(const bdna_tree_ensemble_t* forest, const float* sample) {
    float total_depth = 0.0f;
    for (int t = 0; t < forest->num_trees; t++) {
        total_depth += bdna_tree_evaluate_branchless(forest, sample, t);
    }
    return total_depth / forest->num_trees;
}

/* Isolation Forest anomaly score: 2^(-E[h]/c(n)) */
float bdna_isolation_forest_score(const bdna_tree_ensemble_t* forest, const float* sample) {
    float avg_depth = bdna_tree_ensemble_evaluate(forest, sample);
    /* c(n) = 2H(n-1) - (2(n-1)/n), approximated for large n */
    float n = (float)(forest->nodes_per_tree);
    float c = 2.0f * (logf(n - 1.0f) + 0.5772156649f) - (2.0f * (n - 1.0f) / n);
    if (c < 1.0f) c = 1.0f;
    float score = powf(2.0f, -avg_depth / c);
    return score;
}
