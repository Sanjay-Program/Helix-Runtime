# Helix Runtime 5.0 — Model Architecture Plugin System

**Header:** `src/arch/arch_registry.h`  
**Implementation:** `src/arch/arch_registry.c`

## Purpose

Decouples model-family definitions (attention variant, normalization, RoPE style, FFN/MoE structure, KV cache representation, GGUF tensor naming, multimodal flags, and verified support stage) from the core execution engine and hardware backends.

## Plugin Descriptor (`helix_arch_plugin_t`)

Each registered architecture declares:
- Canonical `id`, `display_name`, `gguf_arch_key`, and Hugging Face `hf_model_type`.
- Execution topology enums:
  - `attn`: `MHA`, `GQA`, `MQA`, `MLA`, `LINEAR_HYBRID`
  - `norm`: `RMSNORM`, `LAYERNORM`
  - `rope`: `NONE`, `NORM`, `NEOX`, `MLA_DECOUPLED`, `YARN`
  - `ffn`: `GELU`, `SWIGLU`, `GEGLU`, `MOE_TOPK`, `DEEPSEEK_MOE`
  - `kv_kind`: `STANDARD`, `GQA_PAGED`, `MLA_LATENT`, `RECURRENT_STATE`
- `modalities`: bitmask of `TEXT`, `IMAGE`, `AUDIO`, `VIDEO`.
- `max_stage`: honest verification level (`PLANNED` through `PROD_SERVING`).
- `gguf_tensors`: template tensor name map (`blk.%d.*`, `output.weight`, optional `q_norm`/`k_norm`/`moe_router`).

## Key APIs

- `helix_arch_register(const helix_arch_plugin_t*)` — registers external model plugins at runtime (returns `HELIX_ERR_BUSY` on duplicate ID, `HELIX_ERR_NOMEM` if table is full).
- `helix_arch_detect_gguf(gguf, &plugin, raw_arch, cap)` — reads `general.architecture` safely from an opened `bdna_gguf_t`.
- `helix_arch_parse_hf_config_json(json, len, &cfg, &plugin, err, cap)` — strictly parses top-level Hugging Face `config.json` fields (`model_type`, layer/head/vocab/context sizes, `kv_lora_rank`, `q_lora_rank`, `n_routed_experts`/`num_local_experts`, `n_shared_experts`, `tie_word_embeddings`), rejecting non-JSON or missing `model_type`.

## Extension Rule

Registering a plugin descriptor or passing `config.json` parsing classifies a model as **`config_detected`**, NOT supported for inference. Full support requires complete weight loading, execution path, and numerical validation tests.
