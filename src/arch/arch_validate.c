#include "arch_validate.h"

#include <stdio.h>
#include <string.h>

static void check_one(const helix_model_bundle_t* b, const char* name,
                      helix_arch_val_report_t* r) {
    if (!name || !name[0]) return;
    if (helix_bundle_find_tensor(b, name) != NULL) {
        r->found_tensors++;
    } else {
        r->missing_tensors++;
        if (!r->first_missing[0]) snprintf(r->first_missing, sizeof(r->first_missing), "%s", name);
    }
}

static void check_layer_tpl(const helix_model_bundle_t* b, const char* tpl, int layer,
                            helix_arch_val_report_t* r) {
    if (!tpl || !tpl[0]) return;
    char name[128];
    snprintf(name, sizeof(name), tpl, layer);
    check_one(b, name, r);
}

helix_status_t helix_arch_validate_bundle(const helix_arch_plugin_t* plugin,
                                          const helix_model_bundle_t* bundle,
                                          int n_layers,
                                          helix_arch_val_report_t* out) {
    if (!plugin || !bundle || !out || n_layers <= 0) return HELIX_ERR_INVALID;
    memset(out, 0, sizeof(*out));
    out->checked_layers = n_layers;

    const helix_tensor_map_t* tm = &plugin->gguf_tensors;
    check_one(bundle, tm->token_embed, out);
    check_one(bundle, tm->final_norm, out);
    if (tm->lm_head) {
        if (helix_bundle_find_tensor(bundle, tm->lm_head) != NULL) {
            out->found_tensors++;
        } else if (helix_bundle_find_tensor(bundle, tm->token_embed) != NULL) {
            out->tied_lm_head = 1;
        } else {
            out->missing_tensors++;
            if (!out->first_missing[0])
                snprintf(out->first_missing, sizeof(out->first_missing), "%s", tm->lm_head);
        }
    }

    for (int l = 0; l < n_layers; l++) {
        check_layer_tpl(bundle, tm->attn_norm, l, out);
        check_layer_tpl(bundle, tm->q_proj, l, out);
        check_layer_tpl(bundle, tm->k_proj, l, out);
        check_layer_tpl(bundle, tm->v_proj, l, out);
        if (plugin->has_qk_norm) {
            check_layer_tpl(bundle, tm->q_norm, l, out);
            check_layer_tpl(bundle, tm->k_norm, l, out);
        }
        check_layer_tpl(bundle, tm->o_proj, l, out);
        check_layer_tpl(bundle, tm->ffn_norm, l, out);
        check_layer_tpl(bundle, tm->ffn_gate, l, out);
        check_layer_tpl(bundle, tm->ffn_up, l, out);
        check_layer_tpl(bundle, tm->ffn_down, l, out);
        if (plugin->is_moe) check_layer_tpl(bundle, tm->moe_router, l, out);
    }

    out->valid = (out->missing_tensors == 0);
    return out->valid ? HELIX_OK : HELIX_ERR_CORRUPT;
}
