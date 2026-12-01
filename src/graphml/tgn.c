/*
 * BDNA Graph-ML Core - Sparse operations for TGN
 */
#include "bdna.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

bdna_sparse_graph_t* bdna_sparse_graph_create(int num_nodes, int num_edges) {
    bdna_sparse_graph_t* g = (bdna_sparse_graph_t*)calloc(1, sizeof(bdna_sparse_graph_t));
    if (!g) return NULL;
    g->num_nodes = num_nodes;
    g->num_edges = num_edges;
    g->row_ptr = (int*)calloc(num_nodes + 1, sizeof(int));
    g->col_idx = (int*)calloc(num_edges, sizeof(int));
    g->edge_weights = (float*)calloc(num_edges, sizeof(float));
    if (!g->row_ptr || !g->col_idx || !g->edge_weights) {
        free(g->row_ptr); free(g->col_idx); free(g->edge_weights); free(g);
        return NULL;
    }
    return g;
}

void bdna_sparse_graph_destroy(bdna_sparse_graph_t* g) {
    if (!g) return;
    free(g->row_ptr); free(g->col_idx); free(g->edge_weights); free(g);
}

/* Scatter-sum: aggregate messages from neighbors to nodes */
void bdna_graph_scatter_sum(const bdna_sparse_graph_t* graph, const float* node_features,
                             float* out_features, int feature_dim) {
    memset(out_features, 0, graph->num_nodes * feature_dim * sizeof(float));
    for (int src = 0; src < graph->num_nodes; src++) {
        for (int e = graph->row_ptr[src]; e < graph->row_ptr[src + 1]; e++) {
            int dst = graph->col_idx[e];
            float w = graph->edge_weights[e];
            for (int f = 0; f < feature_dim; f++) {
                out_features[dst * feature_dim + f] += w * node_features[src * feature_dim + f];
            }
        }
    }
}

/* Gather-mean: compute mean of neighbor features */
void bdna_graph_gather_mean(const bdna_sparse_graph_t* graph, const float* node_features,
                               float* out_features, int feature_dim) {
    memset(out_features, 0, graph->num_nodes * feature_dim * sizeof(float));
    int* counts = (int*)calloc(graph->num_nodes, sizeof(int));
    for (int src = 0; src < graph->num_nodes; src++) {
        for (int e = graph->row_ptr[src]; e < graph->row_ptr[src + 1]; e++) {
            int dst = graph->col_idx[e];
            for (int f = 0; f < feature_dim; f++) {
                out_features[dst * feature_dim + f] += node_features[src * feature_dim + f];
            }
            counts[dst]++;
        }
    }
    for (int n = 0; n < graph->num_nodes; n++) {
        if (counts[n] > 0) {
            float inv = 1.0f / counts[n];
            for (int f = 0; f < feature_dim; f++) out_features[n * feature_dim + f] *= inv;
        }
    }
    free(counts);
}

/* Temporal k-NN sampling */
void bdna_temporal_knn_sample(const bdna_sparse_graph_t* graph, const float* timestamps,
                               int node_id, int k, int* neighbors, float* neighbor_times) {
    /* Naive: sort all neighbors by time difference */
    int start = graph->row_ptr[node_id];
    int end = graph->row_ptr[node_id + 1];
    int deg = end - start;
    if (deg == 0) return;

    /* Simple bubble sort for small k (k << deg typically) */
    typedef struct { int idx; float dt; } pair_t;
    pair_t* pairs = (pair_t*)malloc((size_t)deg * sizeof(pair_t));
    if (!pairs) return;
    float t0 = timestamps[node_id];
    for (int i = 0; i < deg; i++) {
        pairs[i].idx = graph->col_idx[start + i];
        pairs[i].dt = fabsf(timestamps[pairs[i].idx] - t0);
    }
    for (int i = 0; i < deg && i < k; i++) {
        int min_j = i;
        for (int j = i + 1; j < deg; j++) {
            if (pairs[j].dt < pairs[min_j].dt) min_j = j;
        }
        pair_t tmp = pairs[i]; pairs[i] = pairs[min_j]; pairs[min_j] = tmp;
    }
    int kk = (k < deg) ? k : deg;
    for (int i = 0; i < kk; i++) {
        neighbors[i] = pairs[i].idx;
        if (neighbor_times) neighbor_times[i] = pairs[i].dt;
    }
    free(pairs);
}
