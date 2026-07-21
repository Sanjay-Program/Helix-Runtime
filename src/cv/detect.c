#include "bdna.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Computes Intersection over Union (IoU) between two bounding boxes.
   Format: (x, y, w, h) where x, y is the top-left corner.
   Note: Some systems use center x,y, but for NMS Top-Left is easier. 
   We will assume (x, y) is Top-Left. */
float bdna_cv_iou(const bdna_bbox_t* a, const bdna_bbox_t* b) {
    if (!a || !b) return 0.0f;
    
    float x1 = a->x > b->x ? a->x : b->x;
    float y1 = a->y > b->y ? a->y : b->y;
    float x2 = (a->x + a->w) < (b->x + b->w) ? (a->x + a->w) : (b->x + b->w);
    float y2 = (a->y + a->h) < (b->y + b->h) ? (a->y + a->h) : (b->y + b->h);

    float intersection_w = x2 - x1;
    float intersection_h = y2 - y1;

    if (intersection_w <= 0 || intersection_h <= 0) return 0.0f;

    float intersection_area = intersection_w * intersection_h;
    float area_a = a->w * a->h;
    float area_b = b->w * b->h;
    
    return intersection_area / (area_a + area_b - intersection_area + 1e-6f);
}

// Helper for qsort (descending confidence)
static int compare_bbox(const void* a, const void* b) {
    const bdna_bbox_t* boxA = (const bdna_bbox_t*)a;
    const bdna_bbox_t* boxB = (const bdna_bbox_t*)b;
    if (boxA->conf < boxB->conf) return 1;
    if (boxA->conf > boxB->conf) return -1;
    return 0;
}

/* Performs Non-Maximum Suppression */
int bdna_cv_nms(bdna_bbox_t* boxes, int count, float iou_threshold, float conf_threshold) {
    if (!boxes || count <= 0) return 0;
    
    // 1. Filter by confidence
    int valid_count = 0;
    for (int i = 0; i < count; i++) {
        if (boxes[i].conf >= conf_threshold) {
            boxes[valid_count++] = boxes[i];
        }
    }
    
    if (valid_count == 0) return 0;

    // 2. Sort by confidence (highest first)
    qsort(boxes, valid_count, sizeof(bdna_bbox_t), compare_bbox);

    // 3. NMS
    int kept_count = 0;
    int* keep = (int*)calloc(valid_count, sizeof(int));
    for (int i = 0; i < valid_count; i++) keep[i] = 1;

    for (int i = 0; i < valid_count; i++) {
        if (!keep[i]) continue;
        
        // This box is kept
        boxes[kept_count++] = boxes[i];
        
        // Suppress overlapping boxes of the SAME class
        for (int j = i + 1; j < valid_count; j++) {
            if (keep[j] && boxes[i].class_id == boxes[j].class_id) {
                float iou = bdna_cv_iou(&boxes[i], &boxes[j]);
                if (iou > iou_threshold) {
                    keep[j] = 0;
                }
            }
        }
    }

    free(keep);
    return kept_count;
}
