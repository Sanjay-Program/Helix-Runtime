# IP Ownership & Provenance Ledger

## 1. Git Authorship Evidence
Result of `git log --format='%an <%ae>' | sort -u` on `main` @ `7304449`:

| Author | Email | Scope |
|---|---|---|
| `Sanjay-Program` | `sanjaymurugadosscsbs02@gmail.com` | **100% of Git commits** in repository history |

## 2. Identified Ownership Clarification Item (Open)
- `LICENSE` states: `Copyright (c) 2026 BehaviorDNA`.
- `AUTHORS.md`, `CITATION.cff`, and Git commit history identify **Sanjay Murugadoss** (`Sanjay-Program`).
- **Status:** **OPEN — REQUIRES WRITTEN CLARIFICATION.** Before any commercial licensing or acquisition, confirm whether `BehaviorDNA` is a sole proprietorship / unregistered brand / legal entity owned by Sanjay Murugadoss, and execute a formal written copyright confirmation or assignment if required by an acquirer.

## 3. Clean-Room & Algorithmic Provenance
- GGUF v2/v3 parsing (`src/gguf/gguf.c`) and K-quant codecs (`src/gguf/qwen_quant*.c`, `qwen_quant_p16.c`) implement **publicly documented binary layouts** (`Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`) independently in C17.
- Neither `llama.cpp` nor `ggml` source files are copied, vendored, or linked into Helix Runtime.
- **Note:** Prior to acquisition, an acquirer's technical diligence team may independently review `src/gguf/` for code provenance alongside a signed developer provenance attestation.

## 4. Third-Party & Model Separation
- No third-party source trees are vendored.
- External pretrained model weights (`models/`) are gitignored, never redistributed, and retain their upstream licenses (independent from Helix Runtime's MIT license).

## 5. Future External Contributors
See [CONTRIBUTOR_POLICY.md](CONTRIBUTOR_POLICY.md) — adopt DCO or a signed CLA **before** merging substantial external pull requests if retaining sole commercial/acquisition assignment rights is desired.
