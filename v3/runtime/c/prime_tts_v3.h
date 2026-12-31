/* SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0 */
#ifndef PRIME_TTS_V3_H
#define PRIME_TTS_V3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PTTS_D_MODEL        448
#define PTTS_N_LAYERS       8
#define PTTS_HEAD_DIM       64
#define PTTS_Z_DIM          32
#define PTTS_PV_MAX         62
#define PTTS_SAMPLE_RATE    16000
#define PTTS_FRAME_SAMPLES  1280
#define PTTS_MAX_STAY       8
#define PTTS_MAX_PHONES     4096
#define PTTS_MAX_STATES     40

typedef struct {
    int n_layers;
    int head_dim;
    int pv_frames;
    int sample_rate;
    int precision_hint;
    int stored_fp32;
    /* Contiguous float32 [n_layers][2][pv_frames][head_dim] */
    float *kv;
} ptts_pvoice_t;

typedef struct {
    int n;
    int64_t id[PTTS_MAX_PHONES];
    int64_t tone[PTTS_MAX_PHONES];
    int64_t lang[PTTS_MAX_PHONES];     /* 0=zh/punct, 1=en (ready for phone_enc.onnx) */
    int64_t raw_lang[PTTS_MAX_PHONES]; /* 0=zh, 1=en, 2=punct (matches prime-g2p-tw) */
    int cjk;
    int poly;
    int oov;
} ptts_phones_t;

typedef struct {
    double ttfa_ms;
    double total_ms;
    double frontend_ms;
    double prefill_ms;
    double step_ms;
    double lsd_ms;
    double dec_ms;
    double underrun_ms;
    int frames;
    int chunks;
    int phones;
    int steps_run;
    int eos;
    long samples;
} ptts_stats_t;

typedef struct {
    const char *bundle_dir;
    int int8;      /* 1 = INT8 (default), 0 = FP32 */
    int threads;   /* intra-op CPU threads (default 4) */
} ptts_config_t;

typedef struct {
    int steps;           /* 1 or 2 (default 1) */
    float temp;          /* default 0.45f */
    uint32_t seed;       /* default 1234 */
    int chunked;         /* 1 = clause chunking (default), 0 = single pass */
    float first_weight;  /* default 8.0f */
    float later_weight;  /* default 24.0f */
    float clause_pause_ms; /* default 40.0f */
    float fade_ms;       /* default 4.0f */
    int max_frames;      /* default 250 per clause */
    int normalize;       /* 1 = loudness normalizer + peak limiter (default), 0 = raw decoder output */
} ptts_synth_opts_t;

typedef struct ptts_engine ptts_engine_t;

/* Streaming callback invoked as soon as each PCM chunk is decoded (1280 samples = 80 ms). */
typedef void (*ptts_pcm_cb)(const float *pcm, size_t n_samples, void *user_data);

/* Default options */
ptts_synth_opts_t ptts_default_opts(void);

/* .pvoice v1 loader */
int ptts_pvoice_load(const char *path, ptts_pvoice_t *out);
void ptts_pvoice_free(ptts_pvoice_t *pv);

/* Engine lifecycle */
ptts_engine_t *ptts_create(const ptts_config_t *cfg);
void ptts_destroy(ptts_engine_t *eng);

/* G2P frontend (matches prime-g2p-tw) */
int ptts_g2p(ptts_engine_t *eng, const char *utf8_text, ptts_phones_t *out);

/* Streaming synthesis */
int ptts_synthesize_stream(
    ptts_engine_t *eng,
    const char *utf8_text,
    const ptts_pvoice_t *voice, /* NULL -> empty KV prefix (PV=0) */
    const ptts_synth_opts_t *opts,
    ptts_pcm_cb cb,
    void *user_data,
    ptts_stats_t *stats
);

/* Utility: write 16 kHz mono 16-bit PCM WAV */
int ptts_write_wav(const char *path, const float *pcm, size_t n_samples, int sample_rate);

#ifdef __cplusplus
}
#endif

#endif /* PRIME_TTS_V3_H */
