#ifndef HELIX_ARCH_VALIDATE_H
#define HELIX_ARCH_VALIDATE_H

#include "arch_registry.h"
#include "../format/model_format.h"
#include "helix/runtime.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int valid;
    int checked_layers;
    int found_tensors;
    int missing_tensors;
    int tied_lm_head;
    char first_missing[128];
} helix_arch_val_report_t;

/* Validates that `bundle` contains every tensor required by `plugin` for `n_layers`. */
helix_status_t helix_arch_validate_bundle(const helix_arch_plugin_t* plugin,
                                          const helix_model_bundle_t* bundle,
                                          int n_layers,
                                          helix_arch_val_report_t* out);

#ifdef __cplusplus
}
#endif

#endif /* HELIX_ARCH_VALIDATE_H */
