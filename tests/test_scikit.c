#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>

int main() {
    bdna_init();
    
    printf("==============================================\n");
    printf(" BDNA CLASSIC ML (Scikit-Learn Replication)   \n");
    printf("==============================================\n");

    // 1. Generate Fake Data for K-Means
    int num_samples = 1000;
    int dim = 2;
    bdna_tensor_t* data = bdna_tensor_create((int64_t[]){num_samples, dim}, 2, BDNA_F32);
    bdna_tensor_randn(data, 0.0f, 1.0f); // Random blob

    // K-Means Clustering Test
    printf("Training K-Means (K=3)...\n");
    bdna_kmeans_t* kmeans = bdna_kmeans_create(3, 100, 1e-4f, dim);
    bdna_kmeans_fit(kmeans, data);
    
    bdna_tensor_t* k_preds = bdna_kmeans_predict(kmeans, data);
    float* kp = (float*)k_preds->data;
    printf("K-Means Centroid Assignments [First 5]: %.0f, %.0f, %.0f, %.0f, %.0f\n", kp[0], kp[1], kp[2], kp[3], kp[4]);
    printf("K-Means successfully trained and predicted!\n\n");

    // 2. KNN Classification Test
    printf("Training K-Nearest Neighbors (KNN)...\n");
    // Generate dummy labels
    bdna_tensor_t* labels = bdna_tensor_create((int64_t[]){num_samples}, 1, BDNA_F32);
    float* lbl = (float*)labels->data;
    for (int i = 0; i < num_samples; i++) lbl[i] = (float)(i % 3); // 3 classes

    // Queries
    int num_queries = 5;
    bdna_tensor_t* queries = bdna_tensor_create((int64_t[]){num_queries, dim}, 2, BDNA_F32);
    bdna_tensor_randn(queries, 0.0f, 1.0f);

    bdna_knn_t* knn = bdna_knn_create(1);
    bdna_knn_fit(knn, data, labels);
    
    bdna_tensor_t* knn_preds = bdna_knn_predict(knn, queries);
    float* knn_p = (float*)knn_preds->data;
    printf("KNN Classification [Queries 1-5]: %.0f, %.0f, %.0f, %.0f, %.0f\n", knn_p[0], knn_p[1], knn_p[2], knn_p[3], knn_p[4]);
    printf("KNN successfully searched space and classified!\n");

    bdna_kmeans_free(kmeans);
    bdna_knn_free(knn);
    return 0;
}
