/* SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0 */
#ifndef PTTS_G2P_INTERNAL_H
#define PTTS_G2P_INTERNAL_H

#include "prime_tts_v3.h"
#include "onnxruntime_c_api.h"

typedef struct {
    OrtSession *s;
    size_t ni, no;
    char **in, **out;
} ptts_ort_model_t;

typedef struct {
    const char *s;
    const char *e;
    float w;
} ptts_chunk_t;

typedef struct ptts_g2p_ctx ptts_g2p_ctx_t;

/* Callback into engine to run poly and oov ONNX sessions */
typedef int (*ptts_poly_fn)(void *ctx, const int64_t *ids, int n, float **logits_out, int *n_labels_out);
typedef int (*ptts_oov_fn)(void *ctx, const int64_t *ids, int n, int *pred_out, int max_pred);

ptts_g2p_ctx_t *ptts_g2p_load(const char *tsv_path);
void ptts_g2p_free(ptts_g2p_ctx_t *g);

int ptts_g2p_run(
    ptts_g2p_ctx_t *g,
    const char *utf8_text,
    ptts_poly_fn poly_fn,
    ptts_oov_fn oov_fn,
    void *fn_ctx,
    ptts_phones_t *out
);

int ptts_chunk_text(const char *text, int chunked, float first_w, float later_w, ptts_chunk_t *out, int max_chunks);

#endif /* PTTS_G2P_INTERNAL_H */
