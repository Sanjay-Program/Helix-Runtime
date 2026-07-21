#include "bdna.h"
#include <stdlib.h>
#include <string.h>

#define MAX_TRACKS 1000

typedef struct {
    bdna_bbox_t bbox;
    int track_id;
    int time_since_update;
    int hits;
    int active;
} track_state_t;

struct bdna_tracker {
    int max_age;
    float iou_threshold;
    int next_id;
    track_state_t tracks[MAX_TRACKS];
};

bdna_tracker_t* bdna_tracker_create(int max_age, float iou_threshold) {
    bdna_tracker_t* trk = (bdna_tracker_t*)malloc(sizeof(bdna_tracker_t));
    if (!trk) return NULL;
    trk->max_age = max_age;
    trk->iou_threshold = iou_threshold;
    trk->next_id = 1;
    memset(trk->tracks, 0, sizeof(trk->tracks));
    return trk;
}

void bdna_tracker_destroy(bdna_tracker_t* tracker) {
    if (tracker) free(tracker);
}

// Simple greedy bipartite matching (ByteTrack-lite)
// 1. Matches highest IoU boxes first.
// 2. Unmatched detections become new tracks.
// 3. Unmatched tracks increase age, die if age > max_age.
void bdna_tracker_update(bdna_tracker_t* trk, bdna_bbox_t* dets, int count) {
    if (!trk || !dets || count <= 0) return;

    int* det_matched = (int*)calloc(count, sizeof(int));
    
    // Increase age of all active tracks
    for (int i = 0; i < MAX_TRACKS; i++) {
        if (trk->tracks[i].active) {
            trk->tracks[i].time_since_update++;
        }
    }

    // Greedy matching
    for (int d = 0; d < count; d++) {
        float best_iou = 0.0f;
        int best_track_idx = -1;
        
        for (int t = 0; t < MAX_TRACKS; t++) {
            if (trk->tracks[t].active && trk->tracks[t].time_since_update > 0) {
                // Must be same class to associate
                if (trk->tracks[t].bbox.class_id != dets[d].class_id) continue;
                
                float iou = bdna_cv_iou(&trk->tracks[t].bbox, &dets[d]);
                if (iou > best_iou && iou > trk->iou_threshold) {
                    best_iou = iou;
                    best_track_idx = t;
                }
            }
        }
        
        if (best_track_idx != -1) {
            // Match found!
            trk->tracks[best_track_idx].bbox = dets[d];
            trk->tracks[best_track_idx].time_since_update = 0;
            trk->tracks[best_track_idx].hits++;
            dets[d].track_id = trk->tracks[best_track_idx].track_id;
            det_matched[d] = 1;
        }
    }

    // Create new tracks for unmatched detections
    for (int d = 0; d < count; d++) {
        if (!det_matched[d]) {
            for (int t = 0; t < MAX_TRACKS; t++) {
                if (!trk->tracks[t].active) {
                    trk->tracks[t].bbox = dets[d];
                    trk->tracks[t].track_id = trk->next_id++;
                    trk->tracks[t].time_since_update = 0;
                    trk->tracks[t].hits = 1;
                    trk->tracks[t].active = 1;
                    dets[d].track_id = trk->tracks[t].track_id;
                    break;
                }
            }
        }
    }

    // Kill old tracks
    for (int t = 0; t < MAX_TRACKS; t++) {
        if (trk->tracks[t].active && trk->tracks[t].time_since_update > trk->max_age) {
            trk->tracks[t].active = 0;
        }
    }

    free(det_matched);
}
