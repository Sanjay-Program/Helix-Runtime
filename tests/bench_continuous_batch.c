#include "bdna.h"
#include <stdio.h>
#include <stdlib.h>

int main() {
    printf("==================================================\n");
    printf(" BDNA CONTINUOUS BATCHING ENGINE (Phase 49)\n");
    printf("==================================================\n\n");
    
    int total_requests = 6;
    int batch_size = 3;
    
    printf("Total Inference Requests: %d\n", total_requests);
    printf("Hardware GPU Batch Size: %d\n\n", batch_size);
    
    bdna_request_t pool[6];
    
    // R0 needs 3 tokens (Fast)
    pool[0].id = 0; pool[0].max_tokens = 3; pool[0].generated_tokens = 0; pool[0].state = BDNA_REQ_PENDING;
    // R1 needs 6 tokens (Slow)
    pool[1].id = 1; pool[1].max_tokens = 6; pool[1].generated_tokens = 0; pool[1].state = BDNA_REQ_PENDING;
    // R2 needs 2 tokens (Very Fast)
    pool[2].id = 2; pool[2].max_tokens = 2; pool[2].generated_tokens = 0; pool[2].state = BDNA_REQ_PENDING;
    // R3 needs 4 tokens
    pool[3].id = 3; pool[3].max_tokens = 4; pool[3].generated_tokens = 0; pool[3].state = BDNA_REQ_PENDING;
    // R4 needs 3 tokens
    pool[4].id = 4; pool[4].max_tokens = 3; pool[4].generated_tokens = 0; pool[4].state = BDNA_REQ_PENDING;
    // R5 needs 5 tokens
    pool[5].id = 5; pool[5].max_tokens = 5; pool[5].generated_tokens = 0; pool[5].state = BDNA_REQ_PENDING;
    
    bdna_request_t* active_batch[3] = {NULL, NULL, NULL};
    
    // Initial load
    bdna_continuous_batching_step(pool, total_requests, active_batch, batch_size);
    
    int step = 0;
    int finished = 0;
    int perfect_utilization = 1;
    
    while (finished < total_requests) {
        step++;
        printf("--- Tick %d ---\n", step);
        
        // Execute the engine tick
        bdna_continuous_batching_step(pool, total_requests, active_batch, batch_size);
        
        // Log state
        int active_count = 0;
        printf("Active Batch Slots:\n");
        for (int i = 0; i < batch_size; i++) {
            if (active_batch[i] != NULL) {
                printf("  Slot %d: Processing R%d (Token %d / %d)\n", 
                       i, active_batch[i]->id, active_batch[i]->generated_tokens, active_batch[i]->max_tokens);
                active_count++;
            } else {
                printf("  Slot %d: [IDLE]\n", i);
                
                // If there are still pending requests, a slot should NEVER be idle!
                int has_pending = 0;
                for (int r = 0; r < total_requests; r++) if (pool[r].state == BDNA_REQ_PENDING) has_pending = 1;
                
                if (has_pending) {
                    perfect_utilization = 0;
                    printf("  [ERROR] SLOT IS IDLE BUT REQUESTS ARE PENDING!\n");
                }
            }
        }
        
        // Count finished
        finished = 0;
        for (int r = 0; r < total_requests; r++) {
            if (pool[r].state == BDNA_REQ_FINISHED) finished++;
        }
        printf("Global Finished: %d / %d\n\n", finished, total_requests);
        
        if (step > 20) break; // Infinite loop safety
    }
    
    if (perfect_utilization && finished == total_requests) {
        printf("[SUCCESS] Continuous Batching Engine mathematically maintained 100%% utilization!\n");
        printf("Pending requests were instantly hot-swapped into the batch with zero GPU idle time!\n");
    } else {
        printf("[ERROR] Scheduling diverged or GPU stalled.\n");
    }
    
    return 0;
}
