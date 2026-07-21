import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../python')))
import bdna

def test_classic_ml():
    print("==================================================")
    print(" BDNA PYTHON API: Classic ML (scikit-learn parity)")
    print("==================================================")
    
    bdna.init_runtime(1)
    
    # 1. K-Means
    print("Testing KMeans...")
    kmeans = bdna.KMeans(k=2, feature_dim=2)
    # 4 points, 2 clusters: (0,0), (0.1,0.1) and (10,10), (10.1,10.1)
    data = bdna.Tensor.from_list([
        [0.0, 0.0],
        [0.1, 0.1],
        [10.0, 10.0],
        [10.1, 10.1]
    ], shape=[4, 2])
    
    kmeans.fit(data)
    preds = kmeans.predict(data)
    pred_list = preds.to_list()
    print("KMeans Predictions:", pred_list)
    # The first two should have the same label, and the last two should have the other label.
    assert pred_list[0] == pred_list[1], "KMeans failed to cluster 1"
    assert pred_list[2] == pred_list[3], "KMeans failed to cluster 2"
    assert pred_list[0] != pred_list[2], "KMeans put all in same cluster"
    
    # 2. KNN
    print("Testing KNeighborsClassifier...")
    knn = bdna.KNeighborsClassifier(k=1)
    labels = bdna.Tensor.from_list([0.0, 0.0, 1.0, 1.0], shape=[4])
    knn.fit(data, labels)
    
    test_data = bdna.Tensor.from_list([
        [-0.5, -0.5],
        [11.0, 11.0]
    ], shape=[2, 2])
    
    knn_preds = knn.predict(test_data)
    knn_pred_list = knn_preds.to_list()
    print("KNN Predictions:", knn_pred_list)
    assert knn_pred_list[0] == 0.0, "KNN failed 0"
    assert knn_pred_list[1] == 1.0, "KNN failed 1"
    
    # 3. GBDT & Isolation Forest (Dummy Tests since training is not exposed/implemented in C fully)
    print("Testing GBDT Predict (Uninitialized)...")
    gbdt = bdna.GradientBoostingClassifier(num_trees=10, max_depth=3, num_features=2)
    gbdt_out = bdna.Tensor.from_list([0.0, 0.0], shape=[2])
    gbdt.predict(test_data, gbdt_out)
    print("GBDT Outputs:", gbdt_out.to_list())
    
    print("Testing Isolation Forest Score (Uninitialized)...")
    iso = bdna.IsolationForest(num_trees=10, max_depth=3, num_features=2)
    score = iso.score_sample([5.0, 5.0])
    print("Isolation Forest Score:", score)

    print("\nSUCCESS! Classic ML APIs execute successfully from Python to C.")
    bdna.shutdown_runtime()

if __name__ == '__main__':
    test_classic_ml()
