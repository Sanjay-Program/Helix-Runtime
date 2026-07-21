#include "bdna.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Helper: Euclidean Distance Squared */
static inline float dist_sq(const float* a, const float* b, int dim) {
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

/* ==========================================================================
 * K-MEANS CLUSTERING
 * ========================================================================== */
bdna_kmeans_t* bdna_kmeans_create(int k, int max_iters, float tol, int feature_dim) {
    bdna_kmeans_t* model = (bdna_kmeans_t*)malloc(sizeof(bdna_kmeans_t));
    if (!model) return NULL;
    model->k = k;
    model->max_iters = max_iters;
    model->tol = tol;
    
    int64_t shape[2] = {k, feature_dim};
    model->centroids = bdna_tensor_create(shape, 2, BDNA_F32);
    return model;
}

void bdna_kmeans_free(bdna_kmeans_t* model) {
    if (!model) return;
    if (model->centroids) bdna_tensor_free(model->centroids);
    free(model);
}

bdna_status_t bdna_kmeans_fit(bdna_kmeans_t* model, const bdna_tensor_t* data) {
    if (!model || !data || data->ndim != 2) return BDNA_ERR_INVALID;
    
    int num_samples = (int)data->shape[0];
    int dim = (int)data->shape[1];
    float* points = (float*)data->data;
    float* cents = (float*)model->centroids->data;
    int k = model->k;
    
    // K-Means++ initialization mock (just random samples for now)
    for (int i = 0; i < k; i++) {
        int idx = (i * 97) % num_samples; // pseudo-random deterministic
        memcpy(&cents[i * dim], &points[idx * dim], dim * sizeof(float));
    }
    
    int* assignments = (int*)malloc(num_samples * sizeof(int));
    float* new_cents = (float*)calloc(k * dim, sizeof(float));
    int* counts = (int*)calloc(k, sizeof(int));
    
    for (int iter = 0; iter < model->max_iters; iter++) {
        float max_shift = 0.0f;
        
        // E-Step: Assign points to nearest centroid
        for (int i = 0; i < num_samples; i++) {
            float min_d = 1e38f;
            int best_c = 0;
            for (int c = 0; c < k; c++) {
                float d = dist_sq(&points[i * dim], &cents[c * dim], dim);
                if (d < min_d) { min_d = d; best_c = c; }
            }
            assignments[i] = best_c;
        }
        
        // M-Step: Update centroids
        memset(new_cents, 0, k * dim * sizeof(float));
        memset(counts, 0, k * sizeof(int));
        
        for (int i = 0; i < num_samples; i++) {
            int c = assignments[i];
            counts[c]++;
            for (int j = 0; j < dim; j++) {
                new_cents[c * dim + j] += points[i * dim + j];
            }
        }
        
        for (int c = 0; c < k; c++) {
            if (counts[c] == 0) continue;
            for (int j = 0; j < dim; j++) {
                new_cents[c * dim + j] /= counts[c];
                float shift = fabsf(new_cents[c * dim + j] - cents[c * dim + j]);
                if (shift > max_shift) max_shift = shift;
                cents[c * dim + j] = new_cents[c * dim + j];
            }
        }
        
        if (max_shift < model->tol) break;
    }
    
    free(assignments);
    free(new_cents);
    free(counts);
    return BDNA_OK;
}

bdna_tensor_t* bdna_kmeans_predict(const bdna_kmeans_t* model, const bdna_tensor_t* data) {
    if (!model || !data || data->ndim != 2) return NULL;
    int num_samples = (int)data->shape[0];
    int dim = (int)data->shape[1];
    float* points = (float*)data->data;
    float* cents = (float*)model->centroids->data;
    int k = model->k;
    
    int64_t os[1] = {num_samples};
    bdna_tensor_t* out = bdna_tensor_create(os, 1, BDNA_F32); // Using F32 casted as ints for ease
    float* out_data = (float*)out->data;
    
    for (int i = 0; i < num_samples; i++) {
        float min_d = 1e38f;
        int best_c = 0;
        for (int c = 0; c < k; c++) {
            float d = dist_sq(&points[i * dim], &cents[c * dim], dim);
            if (d < min_d) { min_d = d; best_c = c; }
        }
        out_data[i] = (float)best_c;
    }
    
    return out;
}

/* ==========================================================================
 * K-NEAREST NEIGHBORS (KNN)
 * ========================================================================== */
bdna_knn_t* bdna_knn_create(int k) {
    bdna_knn_t* model = (bdna_knn_t*)malloc(sizeof(bdna_knn_t));
    if (!model) return NULL;
    model->k = k;
    model->train_data = NULL;
    model->train_labels = NULL;
    return model;
}

void bdna_knn_free(bdna_knn_t* model) {
    if (!model) return;
    // We don't free train_data since it's just a reference holding struct in this simple C implementation
    free(model);
}

bdna_status_t bdna_knn_fit(bdna_knn_t* model, const bdna_tensor_t* data, const bdna_tensor_t* labels) {
    if (!model || !data || !labels) return BDNA_ERR_INVALID;
    // For KNN, fitting is just storing the data (lazy learning)
    model->train_data = (bdna_tensor_t*)data;
    model->train_labels = (bdna_tensor_t*)labels;
    return BDNA_OK;
}

bdna_tensor_t* bdna_knn_predict(const bdna_knn_t* model, const bdna_tensor_t* data) {
    if (!model || !model->train_data || !data) return NULL;
    
    int num_queries = (int)data->shape[0];
    int num_train = (int)model->train_data->shape[0];
    int dim = (int)data->shape[1];
    
    float* q_points = (float*)data->data;
    float* t_points = (float*)model->train_data->data;
    float* t_labels = (float*)model->train_labels->data;
    
    int64_t os[1] = {num_queries};
    bdna_tensor_t* out = bdna_tensor_create(os, 1, BDNA_F32);
    float* out_data = (float*)out->data;
    
    // O(N^2) exact search - FAISS uses IVF or HNSW, this is exact dense search
    for (int q = 0; q < num_queries; q++) {
        float min_d = 1e38f;
        int best_idx = 0;
        for (int t = 0; t < num_train; t++) {
            float d = dist_sq(&q_points[q * dim], &t_points[t * dim], dim);
            if (d < min_d) {
                min_d = d;
                best_idx = t;
            }
        }
        // Note: this implements K=1 nearest neighbor classification for simplicity
        out_data[q] = t_labels[best_idx];
    }
    
    return out;
}
