#include "bdna.h"
#include <stdio.h>
#include <assert.h>
#include <math.h>

int main() {
    bdna_tree_ensemble_t* forest = bdna_tree_ensemble_create(10, 5, 4);
    assert(forest != NULL);

    /* Build a simple tree: split on feature 0 at 0.5 */
    for (int t = 0; t < 10; t++) {
        int base = t * forest->nodes_per_tree;
        forest->nodes[base].feature_idx = 0;
        forest->nodes[base].split_val = 0.5f;
        forest->nodes[base].left_child = 1;
        forest->nodes[base].right_child = 2;
        forest->nodes[base].depth = 0;
        forest->nodes[base].is_leaf = false;

        forest->nodes[base+1].is_leaf = true;
        forest->nodes[base+1].depth = 1;
        forest->nodes[base+2].is_leaf = true;
        forest->nodes[base+2].depth = 1;
    }

    float sample1[4] = {0.3f, 0.0f, 0.0f, 0.0f}; /* should go left */
    float sample2[4] = {0.7f, 0.0f, 0.0f, 0.0f}; /* should go right */

    float d1 = bdna_tree_ensemble_evaluate(forest, sample1);
    float d2 = bdna_tree_ensemble_evaluate(forest, sample2);

    printf("Sample1 avg depth: %.2f (expected 1.0)\n", d1);
    printf("Sample2 avg depth: %.2f (expected 1.0)\n", d2);
    assert(fabsf(d1 - 1.0f) < 1e-5f);
    assert(fabsf(d2 - 1.0f) < 1e-5f);

    float score = bdna_isolation_forest_score(forest, sample1);
    printf("Anomaly score: %.4f\n", score);
    assert(score >= 0.0f && score <= 1.0f);

    bdna_tree_ensemble_destroy(forest);
    printf("Tree ensemble tests PASSED\n");
    return 0;
}
