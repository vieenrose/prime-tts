/* SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0 */
/* PrimeTTS v3 (PrimeCALM-16k) production C streaming engine using ONNX Runtime C API. */
#define _POSIX_C_SOURCE 200809L
#include "prime_tts_v3.h"
#include "g2p_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ORT_CHECK(A, expr) do { \
    OrtStatus *s_ = (expr); \
    if (s_) { \
        fprintf(stderr, "ORT %s:%d %s\n", __FILE__, __LINE__, (A)->GetErrorMessage(s_)); \
        (A)->ReleaseStatus(s_); \
        return -1; \
    } \
} while (0)

struct ptts_engine {
    const OrtApi *A;
    OrtEnv *env;
    OrtSessionOptions *so;
    OrtMemoryInfo *mem;
    ptts_ort_model_t poly, oov, penc, bb, lsd, dec;
    ptts_g2p_ctx_t *g2p;
    int d_model;
    int nstate;
    int sdim[PTTS_MAX_STATES][3];
};

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

static int load_ort_model(const OrtApi *A, OrtEnv *env, OrtSessionOptions *so, const char *path, ptts_ort_model_t *m) {
    memset(m, 0, sizeof *m);
    OrtAllocator *al = NULL;
    ORT_CHECK(A, A->CreateSession(env, path, so, &m->s));
    ORT_CHECK(A, A->GetAllocatorWithDefaultOptions(&al));
    ORT_CHECK(A, A->SessionGetInputCount(m->s, &m->ni));
    ORT_CHECK(A, A->SessionGetOutputCount(m->s, &m->no));
    m->in = (char **)calloc(m->ni, sizeof(char *));
    m->out = (char **)calloc(m->no, sizeof(char *));
    for (size_t i = 0; i < m->ni; i++) ORT_CHECK(A, A->SessionGetInputName(m->s, i, al, &m->in[i]));
    for (size_t i = 0; i < m->no; i++) ORT_CHECK(A, A->SessionGetOutputName(m->s, i, al, &m->out[i]));
    return 0;
}

static void free_ort_model(const OrtApi *A, ptts_ort_model_t *m) {
    if (!m->s) return;
    OrtAllocator *al = NULL;
    if (A->GetAllocatorWithDefaultOptions(&al) == NULL && al) {
        for (size_t i = 0; i < m->ni; i++) if (m->in[i]) al->Free(al, m->in[i]);
        for (size_t i = 0; i < m->no; i++) if (m->out[i]) al->Free(al, m->out[i]);
    }
    free(m->in);
    free(m->out);
    A->ReleaseSession(m->s);
    memset(m, 0, sizeof *m);
}

static int ort_run(const OrtApi *A, ptts_ort_model_t *m, OrtValue **in, OrtValue **out) {
    for (size_t i = 0; i < m->no; i++) out[i] = NULL;
    ORT_CHECK(A, A->Run(m->s, NULL, (const char *const *)m->in, (const OrtValue *const *)in, m->ni,
                        (const char *const *)m->out, m->no, out));
    return 0;
}

static OrtValue *make_tensor(const OrtApi *A, OrtMemoryInfo *mem, void *data, ONNXTensorElementDataType type,
                             int rank, int64_t a, int64_t b, int64_t c) {
    int64_t shape[3] = {a, b, c};
    size_t n = (size_t)a * (rank > 1 ? (size_t)b : 1u) * (rank > 2 ? (size_t)c : 1u);
    size_t elem = (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) ? 8 : 4;
    OrtValue *v = NULL;
    OrtStatus *s = A->CreateTensorWithDataAsOrtValue(mem, data, n * elem, shape, (size_t)rank, type, &v);
    if (s) {
        fprintf(stderr, "ORT tensor error: %s\n", A->GetErrorMessage(s));
        A->ReleaseStatus(s);
        return NULL;
    }
    return v;
}

static void *tensor_data(const OrtApi *A, OrtValue *v) {
    void *p = NULL;
    OrtStatus *s = A->GetTensorMutableData(v, &p);
    if (s) { A->ReleaseStatus(s); return NULL; }
    return p;
}

static void drop_vals(const OrtApi *A, OrtValue **v, int n) {
    for (int i = 0; i < n; i++) { if (v[i]) { A->ReleaseValue(v[i]); v[i] = NULL; } }
}

/* ---- G2P ONNX callbacks ---- */
static int cb_poly(void *ctx, const int64_t *ids, int n, float **logits_out, int *n_labels_out) {
    ptts_engine_t *e = (ptts_engine_t *)ctx;
    OrtValue *in[1] = { make_tensor(e->A, e->mem, (void *)ids, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 2, 1, n, 0) };
    OrtValue *out[1] = { NULL };
    if (!in[0] || ort_run(e->A, &e->poly, in, out) != 0) { drop_vals(e->A, in, 1); return -1; }
    OrtTensorTypeAndShapeInfo *info = NULL;
    ORT_CHECK(e->A, e->A->GetTensorTypeAndShape(out[0], &info));
    int64_t dims[4] = {0};
    ORT_CHECK(e->A, e->A->GetDimensions(info, dims, 3));
    e->A->ReleaseTensorTypeAndShapeInfo(info);
    int nlab = (int)dims[2];
    float *src = (float *)tensor_data(e->A, out[0]);
    float *dst = (float *)malloc((size_t)n * (size_t)nlab * sizeof(float));
    memcpy(dst, src, (size_t)n * (size_t)nlab * sizeof(float));
    drop_vals(e->A, in, 1);
    drop_vals(e->A, out, 1);
    *logits_out = dst;
    *n_labels_out = nlab;
    return 0;
}

static int cb_oov(void *ctx, const int64_t *ids, int n, int *pred_out, int max_pred) {
    ptts_engine_t *e = (ptts_engine_t *)ctx;
    OrtValue *in[1] = { make_tensor(e->A, e->mem, (void *)ids, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 2, 1, n, 0) };
    OrtValue *out[1] = { NULL };
    if (!in[0] || ort_run(e->A, &e->oov, in, out) != 0) { drop_vals(e->A, in, 1); return 0; }
    OrtTensorTypeAndShapeInfo *info = NULL;
    ORT_CHECK(e->A, e->A->GetTensorTypeAndShape(out[0], &info));
    int64_t dims[4] = {0};
    ORT_CHECK(e->A, e->A->GetDimensions(info, dims, 3));
    e->A->ReleaseTensorTypeAndShapeInfo(info);
    int T = (int)dims[1], C = (int)dims[2];
    if (T > max_pred) T = max_pred;
    const float *lg = (const float *)tensor_data(e->A, out[0]);
    for (int t = 0; t < T; t++) {
        int best = 0;
        float bv = lg[(size_t)t * C];
        for (int c = 1; c < C; c++) {
            float v = lg[(size_t)t * C + c];
            if (v > bv) { bv = v; best = c; }
        }
        pred_out[t] = best;
    }
    drop_vals(e->A, in, 1);
    drop_vals(e->A, out, 1);
    return T;
}

/* ---- RoPE, PRNG, backbone step ---- */
static void rope_fill(float *cs, float *sn, int pos) {
    static float inv[PTTS_HEAD_DIM / 2];
    static int init = 0;
    if (!init) {
        for (int i = 0; i < PTTS_HEAD_DIM / 2; i++)
            inv[i] = powf(10000.0f, -(float)i / (PTTS_HEAD_DIM / 2));
        init = 1;
    }
    for (int i = 0; i < PTTS_HEAD_DIM / 2; i++) {
        float ang = (float)pos * inv[i];
        cs[i] = cs[i + PTTS_HEAD_DIM / 2] = cosf(ang);
        sn[i] = sn[i + PTTS_HEAD_DIM / 2] = sinf(ang);
    }
}

static float xorshift_gauss(uint32_t *s) {
    float u[2];
    for (int i = 0; i < 2; i++) {
        *s ^= *s << 13;
        *s ^= *s >> 17;
        *s ^= *s << 5;
        u[i] = (float)(*s >> 8) * (1.0f / 16777216.0f) + 3e-8f;
    }
    return sqrtf(-2.0f * logf(u[0])) * cosf(6.283185307179586f * u[1]);
}

static int backbone_step(ptts_engine_t *e, float *x, float *z, int n, int start, int past,
                         OrtValue **kv, OrtValue **h_out, OrtValue **ptr_out) {
    float *cs = (float *)malloc((size_t)n * PTTS_HEAD_DIM * sizeof(float));
    float *sn = (float *)malloc((size_t)n * PTTS_HEAD_DIM * sizeof(float));
    float *mask = (float *)calloc((size_t)n * (size_t)(past + n), sizeof(float));
    for (int i = 0; i < n; i++) {
        rope_fill(cs + (size_t)i * PTTS_HEAD_DIM, sn + (size_t)i * PTTS_HEAD_DIM, start + i);
        for (int j = past + i + 1; j < past + n; j++) mask[(size_t)i * (past + n) + j] = -1e9f;
    }
    OrtValue *in[5 + 2 * PTTS_N_LAYERS];
    OrtValue *out[2 + 2 * PTTS_N_LAYERS];
    in[0] = make_tensor(e->A, e->mem, x, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 2, n, e->d_model, 0);
    in[1] = make_tensor(e->A, e->mem, z, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 2, n, PTTS_Z_DIM, 0);
    in[2] = make_tensor(e->A, e->mem, cs, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 2, n, PTTS_HEAD_DIM, 0);
    in[3] = make_tensor(e->A, e->mem, sn, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 2, n, PTTS_HEAD_DIM, 0);
    in[4] = make_tensor(e->A, e->mem, mask, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 2, n, past + n, 0);
    memcpy(in + 5, kv, sizeof(OrtValue *) * 2 * PTTS_N_LAYERS);

    int rc = ort_run(e->A, &e->bb, in, out);
    drop_vals(e->A, in, 5);
    free(cs); free(sn); free(mask);
    if (rc != 0) return -1;

    drop_vals(e->A, kv, 2 * PTTS_N_LAYERS);
    memcpy(kv, out + 2, sizeof(OrtValue *) * 2 * PTTS_N_LAYERS);
    *h_out = out[0];
    *ptr_out = out[1];
    return 0;
}

static void apply_fade(float *pcm, size_t n, int fade_samples, int fade_in, int fade_out) {
    if (fade_samples <= 0 || n == 0) return;
    size_t k = (size_t)fade_samples < n ? (size_t)fade_samples : n;
    for (size_t i = 0; i < k; i++) {
        float t = (k > 1) ? ((float)i / (float)(k - 1)) : 1.0f;
        float w = 0.5f * (1.0f - cosf(3.141592653589793f * t));
        if (fade_in) pcm[i] *= w;
        if (fade_out) pcm[n - 1 - i] *= w;
    }
}

/* ---- Loudness normalizer (port of StreamLoudnessNormalizer in python/engine.py) ----
 * Active-speech-gated RMS-power EMA gain + soft-knee peak limiter. Keep the
 * constants and the update order identical to the Python and web runtimes. */
#define NORM_TARGET_RMS    0.10
#define NORM_SILENCE_GATE  0.015
#define NORM_MIN_GAIN      0.20
#define NORM_MAX_GAIN      8.0
#define NORM_ALPHA         0.25
#define NORM_CLAUSE_ALPHA  0.50
#define NORM_WARMUP_FRAMES 4
#define NORM_ATTACK        128
#define NORM_KNEE          0.90f
#define NORM_CEILING       0.98f

typedef struct {
    int initialized;
    double env_power;
    double prev_gain;
    int clause_active_count;
} loudnorm_t;

static void loudnorm_init(loudnorm_t *n) {
    n->initialized = 0;
    n->env_power = NORM_TARGET_RMS * NORM_TARGET_RMS;
    n->prev_gain = 1.0;
    n->clause_active_count = 0;
}

static double loudnorm_gain(double env_power) {
    double rms = sqrt(env_power);
    double g = NORM_TARGET_RMS / (rms > 1e-6 ? rms : 1e-6);
    if (g < NORM_MIN_GAIN) g = NORM_MIN_GAIN;
    if (g > NORM_MAX_GAIN) g = NORM_MAX_GAIN;
    return g;
}

static void loudnorm_process(loudnorm_t *n, float *pcm, size_t len) {
    if (len == 0) return;
    double sum = 0.0;
    for (size_t i = 0; i < len; i++) {
        if (!isfinite(pcm[i])) pcm[i] = 0.0f;
        sum += (double)(pcm[i] * pcm[i]);
    }
    double raw_power = sum / (double)len;
    double start = n->prev_gain, end = n->prev_gain;
    if (sqrt(raw_power) >= NORM_SILENCE_GATE) {
        if (!n->initialized) {
            n->env_power = raw_power;
            n->initialized = 1;
            start = end = loudnorm_gain(n->env_power);
        } else {
            double a = n->clause_active_count < NORM_WARMUP_FRAMES ? NORM_CLAUSE_ALPHA : NORM_ALPHA;
            n->env_power = (1.0 - a) * n->env_power + a * raw_power;
            end = loudnorm_gain(n->env_power);
        }
        n->clause_active_count++;
    }

    size_t ramp = (end < start && len > NORM_ATTACK) ? NORM_ATTACK : len;
    float headroom = NORM_CEILING - NORM_KNEE;
    if (headroom < 1e-4f) headroom = 1e-4f;
    for (size_t i = 0; i < len; i++) {
        double g = end;
        if (ramp > 1 && i < ramp - 1) g = start + (end - start) * (double)i / (double)(ramp - 1);
        float y = pcm[i] * (float)g;
        float ay = fabsf(y);
        if (ay > NORM_KNEE) {
            float lim = NORM_KNEE + headroom * tanhf((ay - NORM_KNEE) / headroom);
            if (lim > NORM_CEILING) lim = NORM_CEILING;
            y = y < 0.0f ? -lim : lim;
        }
        pcm[i] = y;
    }
    n->prev_gain = end;
}

/* ---- Public API ---- */
ptts_synth_opts_t ptts_default_opts(void) {
    ptts_synth_opts_t o;
    o.steps = 1;
    o.temp = 0.45f;
    o.seed = 1234;
    o.chunked = 1;
    o.first_weight = 8.0f;
    o.later_weight = 24.0f;
    o.clause_pause_ms = 40.0f;
    o.fade_ms = 4.0f;
    o.max_frames = 250;
    o.normalize = 1;
    return o;
}

ptts_engine_t *ptts_create(const ptts_config_t *cfg) {
    if (!cfg || !cfg->bundle_dir) return NULL;
    ptts_engine_t *e = (ptts_engine_t *)calloc(1, sizeof *e);
    e->A = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!e->A) { free(e); return NULL; }

    int threads = cfg->threads > 0 ? cfg->threads : 4;
    OrtThreadingOptions *to = NULL;
    if (e->A->CreateThreadingOptions(&to) ||
        e->A->SetGlobalIntraOpNumThreads(to, threads) ||
        e->A->SetGlobalInterOpNumThreads(to, 1) ||
        e->A->CreateEnvWithGlobalThreadPools(ORT_LOGGING_LEVEL_ERROR, "primetts_v3", to, &e->env)) {
        free(e);
        return NULL;
    }
    e->A->ReleaseThreadingOptions(to);

    if (e->A->CreateSessionOptions(&e->so) ||
        e->A->DisablePerSessionThreads(e->so) ||
        e->A->DisableCpuMemArena(e->so) ||
        e->A->DisableMemPattern(e->so) ||
        e->A->SetSessionGraphOptimizationLevel(e->so, ORT_ENABLE_ALL) ||
        e->A->AddSessionConfigEntry(e->so, "session.set_denormal_as_zero", "1") ||
        e->A->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &e->mem)) {
        ptts_destroy(e);
        return NULL;
    }

    char path[1024];
    snprintf(path, sizeof path, "%s/g2p/g2p_c.tsv", cfg->bundle_dir);
    e->g2p = ptts_g2p_load(path);
    if (!e->g2p) { ptts_destroy(e); return NULL; }

    snprintf(path, sizeof path, "%s/models/dec_dims.txt", cfg->bundle_dir);
    FILE *df = fopen(path, "r");
    if (!df || fscanf(df, "%d %d", &e->d_model, &e->nstate) != 2 || e->nstate > PTTS_MAX_STATES) {
        fprintf(stderr, "primetts: bad %s\n", path);
        if (df) fclose(df);
        ptts_destroy(e);
        return NULL;
    }
    for (int i = 0; i < e->nstate; i++) {
        if (fscanf(df, "%d %d %d", &e->sdim[i][0], &e->sdim[i][1], &e->sdim[i][2]) != 3) {
            fclose(df); ptts_destroy(e); return NULL;
        }
    }
    fclose(df);

    const char *sfx = cfg->int8 ? "int8" : "fp32";
    snprintf(path, sizeof path, "%s/models/poly_%s.onnx", cfg->bundle_dir, sfx);
    if (load_ort_model(e->A, e->env, e->so, path, &e->poly) != 0) { ptts_destroy(e); return NULL; }
    snprintf(path, sizeof path, "%s/models/oov_%s.onnx", cfg->bundle_dir, sfx);
    if (load_ort_model(e->A, e->env, e->so, path, &e->oov) != 0) { ptts_destroy(e); return NULL; }
    snprintf(path, sizeof path, "%s/models/phone_enc.onnx", cfg->bundle_dir);
    if (load_ort_model(e->A, e->env, e->so, path, &e->penc) != 0) { ptts_destroy(e); return NULL; }
    snprintf(path, sizeof path, "%s/models/%s", cfg->bundle_dir, cfg->int8 ? "backbone.int8.onnx" : "backbone.onnx");
    if (load_ort_model(e->A, e->env, e->so, path, &e->bb) != 0) { ptts_destroy(e); return NULL; }
    snprintf(path, sizeof path, "%s/models/lsd.onnx", cfg->bundle_dir);
    if (load_ort_model(e->A, e->env, e->so, path, &e->lsd) != 0) { ptts_destroy(e); return NULL; }
    snprintf(path, sizeof path, "%s/models/primedec_16k.onnx", cfg->bundle_dir);
    if (load_ort_model(e->A, e->env, e->so, path, &e->dec) != 0) { ptts_destroy(e); return NULL; }
    return e;
}

void ptts_destroy(ptts_engine_t *e) {
    if (!e) return;
    free_ort_model(e->A, &e->poly);
    free_ort_model(e->A, &e->oov);
    free_ort_model(e->A, &e->penc);
    free_ort_model(e->A, &e->bb);
    free_ort_model(e->A, &e->lsd);
    free_ort_model(e->A, &e->dec);
    ptts_g2p_free(e->g2p);
    if (e->mem) e->A->ReleaseMemoryInfo(e->mem);
    if (e->so) e->A->ReleaseSessionOptions(e->so);
    if (e->env) e->A->ReleaseEnv(e->env);
    free(e);
}

int ptts_g2p(ptts_engine_t *e, const char *utf8_text, ptts_phones_t *out) {
    if (!e || !utf8_text || !out) return -1;
    return ptts_g2p_run(e->g2p, utf8_text, cb_poly, cb_oov, e, out);
}

int ptts_synthesize_stream(
    ptts_engine_t *e,
    const char *utf8_text,
    const ptts_pvoice_t *voice,
    const ptts_synth_opts_t *opts_in,
    ptts_pcm_cb cb,
    void *user_data,
    ptts_stats_t *stats
) {
    ptts_synth_opts_t opts = opts_in ? *opts_in : ptts_default_opts();
    ptts_stats_t local_stats;
    ptts_stats_t *S = stats ? stats : &local_stats;
    memset(S, 0, sizeof *S);
    S->eos = 1;

    double t0 = now_ms();
    int pv_len = (voice && voice->kv) ? voice->pv_frames : 0;
    float dummy_zero = 0.0f;

    ptts_chunk_t chunks[256];
    int nc = ptts_chunk_text(utf8_text, opts.chunked, opts.first_weight, opts.later_weight, chunks, 256);
    S->chunks = nc;

    uint32_t seed = opts.seed ? opts.seed : 1234;
    int fade_samples = (int)(PTTS_SAMPLE_RATE * opts.fade_ms / 1000.0f);
    int pause_samples = (int)(PTTS_SAMPLE_RATE * opts.clause_pause_ms / 1000.0f);
    float *silence = pause_samples > 0 ? (float *)calloc((size_t)pause_samples, sizeof(float)) : NULL;

    ptts_phones_t *ph = (ptts_phones_t *)malloc(sizeof(ptts_phones_t));

    loudnorm_t norm; /* one per utterance: gain carries across clauses */
    loudnorm_init(&norm);

    for (int c = 0; c < nc; c++) {
        size_t clen = (size_t)(chunks[c].e - chunks[c].s);
        char *ctext = (char *)malloc(clen + 1);
        memcpy(ctext, chunks[c].s, clen);
        ctext[clen] = 0;

        double t_fe = now_ms();
        ptts_g2p(e, ctext, ph);
        S->frontend_ms += now_ms() - t_fe;
        free(ctext);

        int L = ph->n;
        S->phones += L;
        if (L == 0) continue;
        if (c > 0) norm.clause_active_count = 0;

        /* Phone encoder + backbone prefill on top of .pvoice KV prefix */
        double t_pre = now_ms();
        OrtValue *pe_in[3] = {
            make_tensor(e->A, e->mem, ph->id, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 1, L, 0, 0),
            make_tensor(e->A, e->mem, ph->tone, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 1, L, 0, 0),
            make_tensor(e->A, e->mem, ph->lang, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, 1, L, 0, 0),
        };
        OrtValue *pe_out[1] = { NULL };
        if (ort_run(e->A, &e->penc, pe_in, pe_out) != 0) { drop_vals(e->A, pe_in, 3); free(ph); free(silence); return -1; }
        drop_vals(e->A, pe_in, 3);
        float *U = (float *)tensor_data(e->A, pe_out[0]);

        OrtValue *kv[2 * PTTS_N_LAYERS];
        for (int l = 0; l < PTTS_N_LAYERS; l++) {
            for (int k = 0; k < 2; k++) {
                float *ptr_kv = pv_len > 0
                    ? (voice->kv + ((size_t)l * 2 + k) * (size_t)pv_len * PTTS_HEAD_DIM)
                    : &dummy_zero;
                kv[2 * l + k] = make_tensor(e->A, e->mem, ptr_kv, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                            2, pv_len, PTTS_HEAD_DIM, 0);
            }
        }
        float *zz = (float *)calloc((size_t)L * PTTS_Z_DIM, sizeof(float));
        OrtValue *h = NULL, *ptr = NULL;
        int pos = pv_len;
        if (backbone_step(e, U, zz, L, pos, pv_len, kv, &h, &ptr) != 0) {
            free(zz); drop_vals(e->A, kv, 2 * PTTS_N_LAYERS); drop_vals(e->A, pe_out, 1);
            free(ph); free(silence); return -1;
        }
        free(zz);
        pos += L;
        S->prefill_ms += now_ms() - t_pre;

        /* Initialize stateful PrimeDec-16k */
        OrtValue *dec_st[PTTS_MAX_STATES];
        float *dec_zero[PTTS_MAX_STATES];
        for (int i = 0; i < e->nstate; i++) {
            size_t sz = (size_t)e->sdim[i][0] * e->sdim[i][1] * e->sdim[i][2];
            dec_zero[i] = (float *)calloc(sz, sizeof(float));
            dec_st[i] = make_tensor(e->A, e->mem, dec_zero[i], ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                    3, e->sdim[i][0], e->sdim[i][1], e->sdim[i][2]);
        }

        int p = 0, stay = 0, clause_eos = 0;
        int max_f = opts.max_frames;
        if (L * 4 > max_f) max_f = L * 4 < 400 ? L * 4 : 400;

        for (int f = 0; f < max_f; f++) {
            double t_lsd = now_ms();
            float z[PTTS_Z_DIM], st[2];
            for (int k = 0; k < PTTS_Z_DIM; k++) z[k] = opts.temp * xorshift_gauss(&seed);

            int hn = (f == 0) ? L : 1;
            float *hlast = (float *)tensor_data(e->A, h) + (size_t)(hn - 1) * e->d_model;
            const float *ptrlast = (const float *)tensor_data(e->A, ptr) + (size_t)(hn - 1) * 3;

            for (int s = 0; s < opts.steps; s++) {
                st[0] = (float)s / (float)opts.steps;
                st[1] = (float)(s + 1) / (float)opts.steps;
                OrtValue *li[3] = {
                    make_tensor(e->A, e->mem, hlast, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 2, 1, e->d_model, 0),
                    make_tensor(e->A, e->mem, z, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 2, 1, PTTS_Z_DIM, 0),
                    make_tensor(e->A, e->mem, st, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 2, 1, 2, 0),
                };
                OrtValue *lo[1] = { NULL };
                if (ort_run(e->A, &e->lsd, li, lo) != 0) { drop_vals(e->A, li, 3); break; }
                const float *v = (const float *)tensor_data(e->A, lo[0]);
                for (int k = 0; k < PTTS_Z_DIM; k++) z[k] += (st[1] - st[0]) * v[k];
                drop_vals(e->A, li, 3);
                drop_vals(e->A, lo, 1);
            }
            S->lsd_ms += now_ms() - t_lsd;

            /* Real learned 3-way monotonic pointer + anti-stall guard */
            int delta = 0;
            if (ptrlast[1] > ptrlast[delta]) delta = 1;
            if (ptrlast[2] > ptrlast[delta]) delta = 2;
            if (delta == 0) {
                stay++;
                if (stay >= PTTS_MAX_STAY) { delta = 1; stay = 0; }
            } else {
                stay = 0;
            }
            int p_next = p + delta;
            int is_last = (p_next >= L) || (f + 1 >= max_f);
            if (p_next >= L) clause_eos = 1;

            drop_vals(e->A, &h, 1);
            drop_vals(e->A, &ptr, 1);

            /* Decode single 80 ms frame immediately */
            double t_dec = now_ms();
            OrtValue *din[1 + PTTS_MAX_STATES], *dout[1 + PTTS_MAX_STATES];
            din[0] = make_tensor(e->A, e->mem, z, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, 3, 1, PTTS_Z_DIM, 1);
            memcpy(din + 1, dec_st, sizeof(OrtValue *) * (size_t)e->nstate);
            ort_run(e->A, &e->dec, din, dout);
            double t_dec_end = now_ms();
            S->dec_ms += t_dec_end - t_dec;

            float pcm[PTTS_FRAME_SAMPLES];
            memcpy(pcm, tensor_data(e->A, dout[0]), sizeof pcm);
            drop_vals(e->A, din, 1 + e->nstate);
            memcpy(dec_st, dout + 1, sizeof(OrtValue *) * (size_t)e->nstate);
            drop_vals(e->A, dout, 1);

            if (opts.normalize) loudnorm_process(&norm, pcm, PTTS_FRAME_SAMPLES);

            int need_fi = (f == 0 && c > 0);
            int need_fo = (is_last && c + 1 < nc);
            if (need_fi || need_fo) apply_fade(pcm, PTTS_FRAME_SAMPLES, fade_samples, need_fi, need_fo);

            if (S->samples == 0) S->ttfa_ms = t_dec_end - t0;
            else {
                double late = (t_dec_end - t0) - (S->ttfa_ms + S->samples * 1000.0 / PTTS_SAMPLE_RATE);
                if (late > S->underrun_ms) S->underrun_ms = late;
            }
            S->frames++;
            S->samples += PTTS_FRAME_SAMPLES;
            if (cb) cb(pcm, PTTS_FRAME_SAMPLES, user_data);

            if (is_last) break;

            p = p_next;
            double t_st = now_ms();
            if (backbone_step(e, U + (size_t)p * e->d_model, z, 1, pos, pos, kv, &h, &ptr) != 0) break;
            pos++;
            S->step_ms += now_ms() - t_st;
            S->steps_run++;
        }

        S->eos = S->eos && clause_eos;
        drop_vals(e->A, dec_st, e->nstate);
        for (int i = 0; i < e->nstate; i++) free(dec_zero[i]);
        drop_vals(e->A, kv, 2 * PTTS_N_LAYERS);
        drop_vals(e->A, pe_out, 1);

        if (c + 1 < nc && pause_samples > 0) {
            S->samples += pause_samples;
            if (cb) cb(silence, (size_t)pause_samples, user_data);
        }
    }

    S->total_ms = now_ms() - t0;
    free(ph);
    free(silence);
    return 0;
}

int ptts_write_wav(const char *path, const float *pcm, size_t n_samples, int sample_rate) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t data_bytes = (uint32_t)(n_samples * 2);
    uint32_t riff_size = 36 + data_bytes;
    uint16_t audio_fmt = 1, channels = 1, block_align = 2, bits = 16;
    uint32_t sr = (uint32_t)sample_rate, byte_rate = sr * 2, fmt_size = 16;

    fwrite("RIFF", 1, 4, f); fwrite(&riff_size, 4, 1, f); fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f); fwrite(&fmt_size, 4, 1, f); fwrite(&audio_fmt, 2, 1, f);
    fwrite(&channels, 2, 1, f); fwrite(&sr, 4, 1, f); fwrite(&byte_rate, 4, 1, f);
    fwrite(&block_align, 2, 1, f); fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f); fwrite(&data_bytes, 4, 1, f);

    int16_t buf[2048];
    size_t i = 0;
    while (i < n_samples) {
        size_t k = n_samples - i;
        if (k > 2048) k = 2048;
        for (size_t j = 0; j < k; j++) {
            float v = pcm[i + j];
            if (v > 1.0f) v = 1.0f; else if (v < -1.0f) v = -1.0f;
            buf[j] = (int16_t)(v * 32767.0f);
        }
        fwrite(buf, 2, k, f);
        i += k;
    }
    fclose(f);
    return 0;
}
