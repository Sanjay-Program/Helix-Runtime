#include "bdna.h"
#include <stdlib.h>
#include <string.h>

struct bdna_dataloader {
    bdna_dataset_t dataset;
    int batch_size;
    bool shuffle;
    int dataset_size;
    int current_idx;
    int* indices;
};

// Simple pseudo-random shuffle
static void shuffle_indices(int* indices, int size) {
    for (int i = size - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int temp = indices[i];
        indices[i] = indices[j];
        indices[j] = temp;
    }
}

bdna_dataloader_t* bdna_dataloader_create(bdna_dataset_t* dataset, int batch_size, bool shuffle) {
    if (!dataset || !dataset->len_fn || !dataset->get_fn || batch_size <= 0) return NULL;
    
    bdna_dataloader_t* loader = (bdna_dataloader_t*)malloc(sizeof(bdna_dataloader_t));
    if (!loader) return NULL;
    
    loader->dataset = *dataset;
    loader->batch_size = batch_size;
    loader->shuffle = shuffle;
    loader->dataset_size = dataset->len_fn(dataset->user_data);
    loader->current_idx = 0;
    
    loader->indices = (int*)malloc(loader->dataset_size * sizeof(int));
    for (int i = 0; i < loader->dataset_size; i++) {
        loader->indices[i] = i;
    }
    
    if (loader->shuffle) {
        shuffle_indices(loader->indices, loader->dataset_size);
    }
    
    return loader;
}

void bdna_dataloader_destroy(bdna_dataloader_t* loader) {
    if (!loader) return;
    if (loader->indices) free(loader->indices);
    free(loader);
}

bdna_tensor_t* bdna_dataloader_next(bdna_dataloader_t* loader) {
    if (!loader || loader->current_idx >= loader->dataset_size) return NULL;
    
    int remaining = loader->dataset_size - loader->current_idx;
    int current_batch_size = remaining < loader->batch_size ? remaining : loader->batch_size;
    
    // Get the first item to determine the shape
    int first_idx = loader->indices[loader->current_idx];
    bdna_tensor_t* first_item = loader->dataset.get_fn(loader->dataset.user_data, first_idx);
    if (!first_item) return NULL;
    
    // Construct the batched tensor shape: [batch_size, item_shape...]
    int out_ndim = first_item->ndim + 1;
    int64_t* out_shape = (int64_t*)malloc(out_ndim * sizeof(int64_t));
    out_shape[0] = current_batch_size;
    for (int i = 0; i < first_item->ndim; i++) {
        out_shape[i + 1] = first_item->shape[i];
    }
    
    bdna_tensor_t* batch = bdna_tensor_create(out_shape, out_ndim, first_item->dtype);
    free(out_shape);
    if (!batch) { bdna_tensor_free(first_item); return NULL; }
    
    // Copy the first item into the batch
    size_t item_bytes = bdna_tensor_nelements(first_item) * sizeof(float); // assuming F32
    memcpy(batch->data, first_item->data, item_bytes);
    bdna_tensor_free(first_item);
    
    // Get and copy the rest of the items
    for (int b = 1; b < current_batch_size; b++) {
        int idx = loader->indices[loader->current_idx + b];
        bdna_tensor_t* item = loader->dataset.get_fn(loader->dataset.user_data, idx);
        if (item) {
            void* dst = (char*)batch->data + (b * item_bytes);
            memcpy(dst, item->data, item_bytes);
            bdna_tensor_free(item);
        }
    }
    
    loader->current_idx += current_batch_size;
    return batch;
}

void bdna_dataloader_reset(bdna_dataloader_t* loader) {
    if (!loader) return;
    loader->current_idx = 0;
    if (loader->shuffle) {
        shuffle_indices(loader->indices, loader->dataset_size);
    }
}
