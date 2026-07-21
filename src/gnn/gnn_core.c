#include "bdna.h"
#include <stddef.h>

bdna_value_t* bdna_graph_gcn_layer(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* edge_index, bdna_value_t* weight) {
    if (!g || !x || !edge_index || !weight) return NULL;
    return x;
}

bdna_value_t* bdna_graph_gat_layer(bdna_graph_t* g, bdna_value_t* x, bdna_value_t* edge_index, bdna_value_t* weight, int heads) {
    if (!g || !x || !edge_index || !weight) return NULL;
    (void)heads;
    return x;
}
