#define _POSIX_C_SOURCE 200809L
#include "bdna_qwen3.h"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char* ptr;
    uint32_t len;
    int id;
    int next;
} str_slot_t;

typedef struct {
    const char* a_ptr;
    uint32_t a_len;
    const char* b_ptr;
    uint32_t b_len;
    int rank;
    int next;
} merge_slot_t;

typedef struct {
    int id;
    const char* ptr;
    uint32_t len;
} special_tok_t;

struct bdna_qwen3_tokenizer {
    int vocab_size;
    int bos_id;
    int eos_id;
    int pad_id;
    int im_start_id;
    int im_end_id;
    int eot_id;

    bdna_gguf_str_t* tokens;
    int32_t* token_types;

    /* Vocab hash table: token string -> id */
    str_slot_t* vocab_slots;
    uint32_t vocab_cap;
    int* vocab_buckets;

    /* Merge rank hash table: (a, b) -> rank */
    merge_slot_t* merge_slots;
    uint32_t merge_cap;
    int* merge_buckets;

    /* Sorted longest-first special/control tokens */
    special_tok_t* specials;
    size_t n_specials;

    /* GPT-2 byte <-> unicode maps */
    char byte_to_utf8[256][4];
    uint8_t byte_to_utf8_len[256];
    int cp_to_byte[512]; /* all GPT-2 mapped codepoints are < 324 */

    pcre2_code* pre_re;
};

static void set_err(char* err, size_t cap, const char* fmt, ...) {
    if (!err || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static uint64_t fnv1a(const char* p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint8_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t fnv1a_pair(const char* a, size_t alen, const char* b, size_t blen) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < alen; i++) { h ^= (uint8_t)a[i]; h *= 1099511628211ULL; }
    h ^= 0xFFu; h *= 1099511628211ULL;
    for (size_t i = 0; i < blen; i++) { h ^= (uint8_t)b[i]; h *= 1099511628211ULL; }
    return h;
}

static int encode_utf8_cp(uint32_t cp, char out[4]) {
    if (cp < 0x80u) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800u) {
        out[0] = (char)(0xC0u | (cp >> 6));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    out[0] = (char)(0xE0u | (cp >> 12));
    out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
    out[2] = (char)(0x80u | (cp & 0x3Fu));
    return 3;
}

static void init_gpt2_byte_tables(bdna_qwen3_tokenizer_t* t) {
    int is_direct[256] = {0};
    for (int b = 33; b <= 126; b++) is_direct[b] = 1;
    for (int b = 161; b <= 172; b++) is_direct[b] = 1;
    for (int b = 174; b <= 255; b++) is_direct[b] = 1;
    for (int i = 0; i < 512; i++) t->cp_to_byte[i] = -1;

    uint32_t next_cp = 256;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = is_direct[b] ? (uint32_t)b : next_cp++;
        t->byte_to_utf8_len[b] = (uint8_t)encode_utf8_cp(cp, t->byte_to_utf8[b]);
        if (cp < 512) t->cp_to_byte[cp] = b;
    }
}

static int cmp_special_desc(const void* a, const void* b) {
    const special_tok_t* sa = (const special_tok_t*)a;
    const special_tok_t* sb = (const special_tok_t*)b;
    if (sb->len > sa->len) return 1;
    if (sb->len < sa->len) return -1;
    return 0;
}

static int vocab_lookup(const bdna_qwen3_tokenizer_t* t, const char* p, size_t len) {
    uint64_t h = fnv1a(p, len);
    uint32_t b = (uint32_t)(h & (t->vocab_cap - 1));
    int idx = t->vocab_buckets[b];
    while (idx >= 0) {
        const str_slot_t* s = &t->vocab_slots[idx];
        if (s->len == len && (len == 0 || memcmp(s->ptr, p, len) == 0)) return s->id;
        idx = s->next;
    }
    return -1;
}

static int merge_lookup(const bdna_qwen3_tokenizer_t* t,
                        const char* a, size_t alen,
                        const char* b, size_t blen) {
    uint64_t h = fnv1a_pair(a, alen, b, blen);
    uint32_t bucket = (uint32_t)(h & (t->merge_cap - 1));
    int idx = t->merge_buckets[bucket];
    while (idx >= 0) {
        const merge_slot_t* s = &t->merge_slots[idx];
        if (s->a_len == alen && s->b_len == blen &&
            memcmp(s->a_ptr, a, alen) == 0 && memcmp(s->b_ptr, b, blen) == 0) {
            return s->rank;
        }
        idx = s->next;
    }
    return -1;
}

bdna_status_t bdna_qwen3_tokenizer_load(const bdna_gguf_t* g,
                                        bdna_qwen3_tokenizer_t** out,
                                        char* err, size_t err_cap) {
    if (!g || !out) return BDNA_ERR_INVALID;
    *out = NULL;

    const bdna_gguf_kv_t* kv_toks = bdna_gguf_find_kv(g, "tokenizer.ggml.tokens");
    const bdna_gguf_kv_t* kv_merges = bdna_gguf_find_kv(g, "tokenizer.ggml.merges");
    const bdna_gguf_kv_t* kv_types = bdna_gguf_find_kv(g, "tokenizer.ggml.token_type");
    if (!kv_toks || kv_toks->type != BDNA_GGUF_TYPE_ARRAY ||
        kv_toks->elem_type != BDNA_GGUF_TYPE_STRING || kv_toks->array_len == 0) {
        set_err(err, err_cap, "missing or invalid tokenizer.ggml.tokens");
        return BDNA_ERR_CORRUPT;
    }
    if (!kv_merges || kv_merges->type != BDNA_GGUF_TYPE_ARRAY ||
        kv_merges->elem_type != BDNA_GGUF_TYPE_STRING) {
        set_err(err, err_cap, "missing or invalid tokenizer.ggml.merges");
        return BDNA_ERR_CORRUPT;
    }

    bdna_qwen3_tokenizer_t* t = (bdna_qwen3_tokenizer_t*)calloc(1, sizeof(*t));
    if (!t) return BDNA_ERR_NOMEM;
    t->vocab_size = (int)kv_toks->array_len;
    t->bos_id = -1; t->eos_id = -1; t->pad_id = -1;
    t->im_start_id = -1; t->im_end_id = -1; t->eot_id = -1;

    uint32_t u32 = 0;
    if (bdna_gguf_get_u32(g, "tokenizer.ggml.bos_token_id", &u32)) t->bos_id = (int)u32;
    if (bdna_gguf_get_u32(g, "tokenizer.ggml.eos_token_id", &u32)) t->eos_id = (int)u32;
    if (bdna_gguf_get_u32(g, "tokenizer.ggml.padding_token_id", &u32)) t->pad_id = (int)u32;
    init_gpt2_byte_tables(t);

    t->tokens = (bdna_gguf_str_t*)calloc((size_t)t->vocab_size, sizeof(*t->tokens));
    t->token_types = (int32_t*)calloc((size_t)t->vocab_size, sizeof(*t->token_types));
    if (!t->tokens || !t->token_types) {
        bdna_qwen3_tokenizer_destroy(t);
        return BDNA_ERR_NOMEM;
    }

    if (kv_types && kv_types->type == BDNA_GGUF_TYPE_ARRAY &&
        kv_types->elem_type == BDNA_GGUF_TYPE_INT32 &&
        kv_types->array_len == kv_toks->array_len) {
        memcpy(t->token_types, g->map + kv_types->value_offset,
               (size_t)t->vocab_size * sizeof(int32_t));
    }

    uint32_t vcap = 16;
    while (vcap < (uint32_t)t->vocab_size * 2u) vcap <<= 1;
    t->vocab_cap = vcap;
    t->vocab_buckets = (int*)malloc((size_t)vcap * sizeof(int));
    t->vocab_slots = (str_slot_t*)malloc((size_t)t->vocab_size * sizeof(str_slot_t));
    if (!t->vocab_buckets || !t->vocab_slots) {
        bdna_qwen3_tokenizer_destroy(t);
        return BDNA_ERR_NOMEM;
    }
    for (uint32_t i = 0; i < vcap; i++) t->vocab_buckets[i] = -1;

    uint64_t cursor = 0;
    size_t n_spec = 0;
    for (int i = 0; i < t->vocab_size; i++) {
        if (!bdna_gguf_get_str_array_elem(g, kv_toks, (uint64_t)i, &cursor, &t->tokens[i])) {
            set_err(err, err_cap, "failed reading token %d", i);
            bdna_qwen3_tokenizer_destroy(t);
            return BDNA_ERR_CORRUPT;
        }
        uint64_t h = fnv1a(t->tokens[i].ptr, (size_t)t->tokens[i].len);
        uint32_t b = (uint32_t)(h & (vcap - 1));
        t->vocab_slots[i].ptr = t->tokens[i].ptr;
        t->vocab_slots[i].len = (uint32_t)t->tokens[i].len;
        t->vocab_slots[i].id = i;
        t->vocab_slots[i].next = t->vocab_buckets[b];
        t->vocab_buckets[b] = i;

        /* Control (3) or user-defined (4) tokens */
        if ((t->token_types[i] == 3 || t->token_types[i] == 4) && t->tokens[i].len > 0) {
            n_spec++;
        }
    }

    t->im_start_id = vocab_lookup(t, "<|im_start|>", 12);
    t->im_end_id   = vocab_lookup(t, "<|im_end|>", 10);
    t->eot_id      = vocab_lookup(t, "<|endoftext|>", 13);

    if (n_spec > 0) {
        t->specials = (special_tok_t*)malloc(n_spec * sizeof(*t->specials));
        if (!t->specials) {
            bdna_qwen3_tokenizer_destroy(t);
            return BDNA_ERR_NOMEM;
        }
        size_t si = 0;
        for (int i = 0; i < t->vocab_size; i++) {
            if ((t->token_types[i] == 3 || t->token_types[i] == 4) && t->tokens[i].len > 0) {
                t->specials[si].id = i;
                t->specials[si].ptr = t->tokens[i].ptr;
                t->specials[si].len = (uint32_t)t->tokens[i].len;
                si++;
            }
        }
        t->n_specials = si;
        qsort(t->specials, t->n_specials, sizeof(*t->specials), cmp_special_desc);
    }

    /* Build BPE merge hash table */
    uint64_t n_merges = kv_merges->array_len;
    uint32_t mcap = 16;
    while (mcap < (uint32_t)(n_merges * 2u + 16u)) mcap <<= 1;
    t->merge_cap = mcap;
    t->merge_buckets = (int*)malloc((size_t)mcap * sizeof(int));
    t->merge_slots = (merge_slot_t*)malloc((size_t)(n_merges > 0 ? n_merges : 1) * sizeof(merge_slot_t));
    if (!t->merge_buckets || !t->merge_slots) {
        bdna_qwen3_tokenizer_destroy(t);
        return BDNA_ERR_NOMEM;
    }
    for (uint32_t i = 0; i < mcap; i++) t->merge_buckets[i] = -1;

    uint64_t mcursor = 0;
    int m_inserted = 0;
    for (uint64_t i = 0; i < n_merges; i++) {
        bdna_gguf_str_t ms;
        if (!bdna_gguf_get_str_array_elem(g, kv_merges, i, &mcursor, &ms)) {
            set_err(err, err_cap, "failed reading merge %llu", (unsigned long long)i);
            bdna_qwen3_tokenizer_destroy(t);
            return BDNA_ERR_CORRUPT;
        }
        const char* sp = (const char*)memchr(ms.ptr, ' ', (size_t)ms.len);
        if (!sp || sp == ms.ptr || sp + 1 >= ms.ptr + ms.len) continue;
        size_t alen = (size_t)(sp - ms.ptr);
        const char* bptr = sp + 1;
        size_t blen = (size_t)((ms.ptr + ms.len) - bptr);
        uint64_t h = fnv1a_pair(ms.ptr, alen, bptr, blen);
        uint32_t b = (uint32_t)(h & (mcap - 1));
        merge_slot_t* s = &t->merge_slots[m_inserted];
        s->a_ptr = ms.ptr;
        s->a_len = (uint32_t)alen;
        s->b_ptr = bptr;
        s->b_len = (uint32_t)blen;
        s->rank  = (int)i;
        s->next  = t->merge_buckets[b];
        t->merge_buckets[b] = m_inserted++;
    }

    /* Official Qwen2 / Qwen3 pre-tokenization regex (UTF-8 / Unicode properties). */
    const char* qwen_pattern =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}|"
        " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    t->pre_re = pcre2_compile((PCRE2_SPTR)qwen_pattern, PCRE2_ZERO_TERMINATED,
                              PCRE2_UTF | PCRE2_UCP, &errcode, &erroff, NULL);
    if (!t->pre_re) {
        set_err(err, err_cap, "PCRE2 compile failed (code %d at %zu)",
                errcode, (size_t)erroff);
        bdna_qwen3_tokenizer_destroy(t);
        return BDNA_ERR_INVALID;
    }

    *out = t;
    return BDNA_OK;
}

void bdna_qwen3_tokenizer_destroy(bdna_qwen3_tokenizer_t* t) {
    if (!t) return;
    if (t->pre_re) pcre2_code_free(t->pre_re);
    free(t->specials);
    free(t->merge_slots);
    free(t->merge_buckets);
    free(t->vocab_slots);
    free(t->vocab_buckets);
    free(t->token_types);
    free(t->tokens);
    free(t);
}

int bdna_qwen3_tokenizer_vocab_size(const bdna_qwen3_tokenizer_t* t) {
    return t ? t->vocab_size : 0;
}
int bdna_qwen3_tokenizer_eos_id(const bdna_qwen3_tokenizer_t* t) {
    return t ? t->eos_id : -1;
}
int bdna_qwen3_tokenizer_im_end_id(const bdna_qwen3_tokenizer_t* t) {
    return t ? t->im_end_id : -1;
}
int bdna_qwen3_tokenizer_is_special_stop(const bdna_qwen3_tokenizer_t* t, int id) {
    if (!t) return 0;
    return id == t->eos_id || id == t->im_end_id || id == t->eot_id;
}

/* BPE encode one pre-tokenized UTF-8 byte chunk into token IDs. */
static bdna_status_t bpe_encode_chunk(const bdna_qwen3_tokenizer_t* t,
                                      const uint8_t* raw, size_t raw_len,
                                      int* out_ids, size_t cap, size_t* n_out) {
    if (raw_len == 0) return BDNA_OK;

    /* Map raw bytes -> GPT-2 byte-unicode UTF-8 buffer */
    size_t max_buf = raw_len * 3 + 1;
    char* buf = (char*)malloc(max_buf);
    size_t* sym_off = (size_t*)malloc((raw_len + 1) * sizeof(size_t));
    size_t* sym_len = (size_t*)malloc((raw_len + 1) * sizeof(size_t));
    if (!buf || !sym_off || !sym_len) {
        free(buf); free(sym_off); free(sym_len);
        return BDNA_ERR_NOMEM;
    }

    size_t pos = 0;
    for (size_t i = 0; i < raw_len; i++) {
        uint8_t b = raw[i];
        uint8_t l = t->byte_to_utf8_len[b];
        sym_off[i] = pos;
        sym_len[i] = l;
        memcpy(buf + pos, t->byte_to_utf8[b], l);
        pos += l;
    }
    size_t n_syms = raw_len;

    while (n_syms >= 2) {
        int best_rank = 0x7FFFFFFF;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < n_syms; i++) {
            int r = merge_lookup(t,
                                 buf + sym_off[i], sym_len[i],
                                 buf + sym_off[i + 1], sym_len[i + 1]);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_idx = i;
            }
        }
        if (best_rank == 0x7FFFFFFF) break;
        sym_len[best_idx] += sym_len[best_idx + 1];
        for (size_t i = best_idx + 1; i + 1 < n_syms; i++) {
            sym_off[i] = sym_off[i + 1];
            sym_len[i] = sym_len[i + 1];
        }
        n_syms--;
    }

    bdna_status_t st = BDNA_OK;
    for (size_t i = 0; i < n_syms; i++) {
        int id = vocab_lookup(t, buf + sym_off[i], sym_len[i]);
        if (id < 0) {
            /* Fallback: emit individual raw bytes if merge token absent */
            st = BDNA_ERR_CORRUPT;
            break;
        }
        if (*n_out >= cap) {
            st = BDNA_ERR_NOMEM;
            break;
        }
        out_ids[(*n_out)++] = id;
    }

    free(buf);
    free(sym_off);
    free(sym_len);
    return st;
}

static bdna_status_t encode_plain_segment(const bdna_qwen3_tokenizer_t* t,
                                          const char* seg, size_t len,
                                          int* out_ids, size_t cap, size_t* n_out) {
    if (len == 0) return BDNA_OK;
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(t->pre_re, NULL);
    if (!md) return BDNA_ERR_NOMEM;

    size_t offset = 0;
    bdna_status_t st = BDNA_OK;
    while (offset < len) {
        int rc = pcre2_match(t->pre_re, (PCRE2_SPTR)seg, len, offset, 0, md, NULL);
        if (rc < 0) {
            if (rc == PCRE2_ERROR_NOMATCH) break;
            st = BDNA_ERR_INVALID;
            break;
        }
        PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
        size_t s = ov[0], e = ov[1];
        if (e <= s) { offset = s + 1; continue; }
        st = bpe_encode_chunk(t, (const uint8_t*)(seg + s), e - s, out_ids, cap, n_out);
        if (st != BDNA_OK) break;
        offset = e;
    }
    pcre2_match_data_free(md);
    return st;
}

bdna_status_t bdna_qwen3_tokenizer_encode(const bdna_qwen3_tokenizer_t* t,
                                          const char* text, int parse_special,
                                          int* out_ids, size_t cap, size_t* out_n) {
    if (!t || !text || !out_ids || !out_n) return BDNA_ERR_INVALID;
    *out_n = 0;
    size_t len = strlen(text);
    size_t pos = 0;

    while (pos < len) {
        if (parse_special && t->n_specials > 0) {
            /* Scan forward to earliest special token match (longest wins at same pos). */
            size_t best_pos = len;
            int best_id = -1;
            size_t best_len = 0;
            for (size_t i = 0; i < t->n_specials; i++) {
                const special_tok_t* sp = &t->specials[i];
                if (sp->len == 0 || pos + sp->len > best_pos + (best_len > 0 ? best_len : len)) continue;
                const char* found = NULL;
                size_t search_end = (best_pos < len) ? best_pos : len;
                for (size_t p = pos; p + sp->len <= search_end + (p == best_pos ? sp->len : 0) && p + sp->len <= len; p++) {
                    if (text[p] == sp->ptr[0] && memcmp(text + p, sp->ptr, sp->len) == 0) {
                        found = text + p;
                        break;
                    }
                }
                if (found) {
                    size_t fp = (size_t)(found - text);
                    if (fp < best_pos || (fp == best_pos && sp->len > best_len)) {
                        best_pos = fp;
                        best_id = sp->id;
                        best_len = sp->len;
                    }
                }
            }
            if (best_id >= 0) {
                if (best_pos > pos) {
                    bdna_status_t st = encode_plain_segment(t, text + pos, best_pos - pos,
                                                            out_ids, cap, out_n);
                    if (st != BDNA_OK) return st;
                }
                if (*out_n >= cap) return BDNA_ERR_NOMEM;
                out_ids[(*out_n)++] = best_id;
                pos = best_pos + best_len;
                continue;
            }
        }
        bdna_status_t st = encode_plain_segment(t, text + pos, len - pos,
                                                out_ids, cap, out_n);
        if (st != BDNA_OK) return st;
        break;
    }
    return BDNA_OK;
}

bdna_status_t bdna_qwen3_tokenizer_decode_piece(const bdna_qwen3_tokenizer_t* t,
                                                int token_id, char* out,
                                                size_t cap, size_t* out_len) {
    if (!t || !out || !out_len || token_id < 0 || token_id >= t->vocab_size) {
        return BDNA_ERR_INVALID;
    }
    *out_len = 0;
    const bdna_gguf_str_t s = t->tokens[token_id];
    /* Control/special tokens decode as their raw UTF-8 text (or caller skips stop tokens). */
    if (t->token_types[token_id] == 3 || t->token_types[token_id] == 4) {
        size_t n = (size_t)s.len;
        if (n + 1 > cap) return BDNA_ERR_NOMEM;
        if (n > 0) memcpy(out, s.ptr, n);
        out[n] = '\0';
        *out_len = n;
        return BDNA_OK;
    }
    /* Reverse GPT-2 byte-unicode encoding -> raw UTF-8 bytes */
    size_t i = 0, w = 0;
    while (i < (size_t)s.len) {
        uint8_t c0 = (uint8_t)s.ptr[i];
        uint32_t cp = 0;
        size_t adv = 1;
        if (c0 < 0x80u) {
            cp = c0;
            adv = 1;
        } else if ((c0 & 0xE0u) == 0xC0u && i + 1 < (size_t)s.len) {
            cp = ((uint32_t)(c0 & 0x1Fu) << 6) | (uint32_t)((uint8_t)s.ptr[i + 1] & 0x3Fu);
            adv = 2;
        } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < (size_t)s.len) {
            cp = ((uint32_t)(c0 & 0x0Fu) << 12) |
                 ((uint32_t)((uint8_t)s.ptr[i + 1] & 0x3Fu) << 6) |
                 (uint32_t)((uint8_t)s.ptr[i + 2] & 0x3Fu);
            adv = 3;
        } else {
            cp = 512;
        }
        if (cp < 512 && t->cp_to_byte[cp] >= 0) {
            if (w + 1 >= cap) return BDNA_ERR_NOMEM;
            out[w++] = (char)(uint8_t)t->cp_to_byte[cp];
        } else {
            if (w + adv >= cap) return BDNA_ERR_NOMEM;
            memcpy(out + w, s.ptr + i, adv);
            w += adv;
        }
        i += adv;
    }
    out[w] = '\0';
    *out_len = w;
    return BDNA_OK;
}

bdna_status_t bdna_qwen3_tokenizer_decode(const bdna_qwen3_tokenizer_t* t,
                                          const int* ids, size_t n,
                                          char* out, size_t cap, size_t* out_len) {
    if (!t || !out || !out_len || cap == 0) return BDNA_ERR_INVALID;
    *out_len = 0;
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        size_t plen = 0;
        bdna_status_t st = bdna_qwen3_tokenizer_decode_piece(
            t, ids[i], out + w, cap - w, &plen);
        if (st != BDNA_OK) return st;
        w += plen;
    }
    out[w] = '\0';
    *out_len = w;
    return BDNA_OK;
}
