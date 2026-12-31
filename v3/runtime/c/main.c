/* SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0 */
/* PrimeTTS v3 production C CLI: WAV synthesis, raw PCM streaming, G2P dump, and real-model benchmarking. */
#define _POSIX_C_SOURCE 200809L
#include "prime_tts_v3.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <sys/stat.h>

typedef struct {
    float *buf;
    size_t len, cap;
} pcm_vec_t;

static void cb_collect(const float *pcm, size_t n, void *ud) {
    pcm_vec_t *v = (pcm_vec_t *)ud;
    if (v->len + n > v->cap) {
        while (v->len + n > v->cap) v->cap = v->cap ? v->cap * 2 : 32768;
        v->buf = (float *)realloc(v->buf, v->cap * sizeof(float));
    }
    memcpy(v->buf + v->len, pcm, n * sizeof(float));
    v->len += n;
}

static void cb_stdout_pcm(const float *pcm, size_t n, void *ud) {
    (void)ud;
    int16_t tmp[2048];
    size_t i = 0;
    while (i < n) {
        size_t k = n - i;
        if (k > 2048) k = 2048;
        for (size_t j = 0; j < k; j++) {
            float v = pcm[i + j];
            if (v > 1.0f) v = 1.0f; else if (v < -1.0f) v = -1.0f;
            tmp[j] = (int16_t)(v * 32767.0f);
        }
        fwrite(tmp, 2, k, stdout);
        i += k;
    }
    fflush(stdout);
}

static void cb_discard(const float *pcm, size_t n, void *ud) { (void)pcm; (void)n; (void)ud; }

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y);
}
static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static int file_exists(const char *p) { struct stat st; return stat(p, &st) == 0; }

static char *read_text_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = (char *)malloc((size_t)sz + 1);
    if (fread(s, 1, (size_t)sz, f) != (size_t)sz) { free(s); fclose(f); return NULL; }
    s[sz] = 0;
    fclose(f);
    return s;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --bundle <dir> [options]\n"
        "  --voice <name|path>   Voice name in bundle/voices/ or path to .pvoice\n"
        "  --text <utf8>         Text to synthesize\n"
        "  --text-file <path>    UTF-8 text file to synthesize\n"
        "  --out <file.wav>      Write 16 kHz mono 16-bit WAV\n"
        "  --stdout-pcm          Stream raw 16 kHz s16le mono PCM to stdout\n"
        "  --dump-g2p            Print G2P phone/tone/lang IDs as JSON and exit\n"
        "  --bench-utts <tsv>    Benchmark TSV (id<TAB>text) with --warmup/--runs\n"
        "  --steps <1|2>         LSD steps (default 1)\n"
        "  --int8 | --fp32       Precision (default --int8)\n"
        "  --threads <N>         CPU threads (default 4)\n"
        "  --seed <N>            PRNG seed (default 1234)\n"
        "  --temp <F>            Noise temperature (default 0.45)\n"
        "  --no-normalize        Disable loudness normalizer / peak limiter\n"
        "  --no-chunk            Disable clause-level chunking\n"
        "  --runs <N> --warmup <N> --tag <str>\n", prog);
}

int main(int argc, char **argv) {
    const char *bundle = NULL, *voice_arg = NULL, *text = NULL, *text_file = NULL;
    const char *out_wav = NULL, *bench_utts = NULL, *tag = "c_prod";
    int stdout_pcm = 0, dump_g2p = 0, int8 = 1, threads = 4, runs = 5, warmup = 2;
    ptts_synth_opts_t opts = ptts_default_opts();

    for (int i = 1; i < argc; i++) {
        #define OPT(k) (strcmp(argv[i], k) == 0 && i + 1 < argc)
        if (OPT("--bundle")) bundle = argv[++i];
        else if (OPT("--voice")) voice_arg = argv[++i];
        else if (OPT("--text")) text = argv[++i];
        else if (OPT("--text-file")) text_file = argv[++i];
        else if (OPT("--out")) out_wav = argv[++i];
        else if (OPT("--bench-utts")) bench_utts = argv[++i];
        else if (OPT("--tag")) tag = argv[++i];
        else if (OPT("--steps")) opts.steps = atoi(argv[++i]);
        else if (OPT("--threads")) threads = atoi(argv[++i]);
        else if (OPT("--seed")) opts.seed = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (OPT("--temp")) opts.temp = (float)atof(argv[++i]);
        else if (OPT("--runs")) runs = atoi(argv[++i]);
        else if (OPT("--warmup")) warmup = atoi(argv[++i]);
        else if (strcmp(argv[i], "--int8") == 0) int8 = 1;
        else if (strcmp(argv[i], "--fp32") == 0) int8 = 0;
        else if (strcmp(argv[i], "--stdout-pcm") == 0) stdout_pcm = 1;
        else if (strcmp(argv[i], "--dump-g2p") == 0) dump_g2p = 1;
        else if (strcmp(argv[i], "--no-chunk") == 0) opts.chunked = 0;
        else if (strcmp(argv[i], "--no-normalize") == 0) opts.normalize = 0;
        else { usage(argv[0]); return 1; }
    }

    if (!bundle) { usage(argv[0]); return 1; }
    ptts_config_t cfg = { .bundle_dir = bundle, .int8 = int8, .threads = threads };
    ptts_engine_t *eng = ptts_create(&cfg);
    if (!eng) { fprintf(stderr, "Failed to initialize PrimeTTS v3 engine\n"); return 1; }

    /* Load optional .pvoice */
    ptts_pvoice_t pv;
    int has_pv = 0;
    if (voice_arg) {
        char vpath[1024];
        if (file_exists(voice_arg)) snprintf(vpath, sizeof vpath, "%s", voice_arg);
        else snprintf(vpath, sizeof vpath, "%s/voices/%s.pvoice", bundle, voice_arg);
        if (ptts_pvoice_load(vpath, &pv) != 0) { ptts_destroy(eng); return 1; }
        has_pv = 1;
    }

    char *owned_text = NULL;
    if (text_file) {
        owned_text = read_text_file(text_file);
        if (!owned_text) { fprintf(stderr, "Cannot read %s\n", text_file); return 1; }
        text = owned_text;
    }

    if (dump_g2p) {
        if (!text) { fprintf(stderr, "--dump-g2p requires --text or --text-file\n"); return 1; }
        ptts_phones_t ph;
        ptts_g2p(eng, text, &ph);
        printf("{\"phone_ids\":[");
        for (int i = 0; i < ph.n; i++) printf("%s%lld", i ? "," : "", (long long)ph.id[i]);
        printf("],\"tone_ids\":[");
        for (int i = 0; i < ph.n; i++) printf("%s%lld", i ? "," : "", (long long)ph.tone[i]);
        printf("],\"lang_ids\":[");
        for (int i = 0; i < ph.n; i++) printf("%s%lld", i ? "," : "", (long long)ph.raw_lang[i]);
        printf("]}\n");
    } else if (bench_utts) {
        FILE *f = fopen(bench_utts, "r");
        if (!f) { fprintf(stderr, "Cannot open %s\n", bench_utts); return 1; }
        static char line[8192];
        if (runs > 100) runs = 100;
        while (fgets(line, sizeof line, f)) {
            size_t l = strlen(line);
            while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = 0;
            if (!l || line[0] == '#') continue;
            char *tab = strchr(line, '\t');
            if (!tab) continue;
            *tab = 0;
            const char *name = line, *utext = tab + 1;
            double ttfa[100], tot[100], fe[100], pre[100], stp[100], lsd[100], dec[100], und[100];
            ptts_stats_t S;
            for (int w = 0; w < warmup; w++)
                ptts_synthesize_stream(eng, utext, has_pv ? &pv : NULL, &opts, cb_discard, NULL, &S);
            for (int r = 0; r < runs; r++) {
                ptts_synthesize_stream(eng, utext, has_pv ? &pv : NULL, &opts, cb_discard, NULL, &S);
                ttfa[r] = S.ttfa_ms; tot[r] = S.total_ms; fe[r] = S.frontend_ms; pre[r] = S.prefill_ms;
                stp[r] = S.step_ms / (S.steps_run ? S.steps_run : 1);
                lsd[r] = S.lsd_ms / (S.frames ? S.frames : 1);
                dec[r] = S.dec_ms / (S.frames ? S.frames : 1);
                und[r] = S.underrun_ms;
            }
            struct rusage ru;
            getrusage(RUSAGE_SELF, &ru);
            double audio_s = (double)S.samples / PTTS_SAMPLE_RATE;
            double med_tot = median(tot, runs);
            double med_ttfa = median(ttfa, runs);
            printf("{\"tag\":\"%s\",\"utt\":\"%s\",\"threads\":%d,\"int8\":%d,\"steps\":%d,\"chunked\":%d,"
                   "\"pv_frames\":%d,\"audio_s\":%.2f,\"frames\":%d,\"chunks\":%d,\"phones\":%d,\"eos\":%d,"
                   "\"total_ms\":%.1f,\"rtf\":%.4f,\"ttfa_ms\":%.1f,\"ttfa_max_ms\":%.1f,\"frontend_ms\":%.2f,"
                   "\"prefill_ms\":%.1f,\"step_ms\":%.3f,\"lsd_ms_per_frame\":%.3f,\"dec_ms_per_frame\":%.3f,"
                   "\"underrun_ms\":%.1f,\"peak_rss_mb\":%.1f}\n",
                   tag, name, threads, int8, opts.steps, opts.chunked, has_pv ? pv.pv_frames : 0,
                   audio_s, S.frames, S.chunks, S.phones, S.eos, med_tot,
                   audio_s > 0 ? (med_tot / 1000.0 / audio_s) : 0.0,
                   med_ttfa, ttfa[runs - 1], median(fe, runs), median(pre, runs),
                   median(stp, runs), median(lsd, runs), median(dec, runs), median(und, runs),
                   ru.ru_maxrss / 1024.0);
            fflush(stdout);
        }
        fclose(f);
    } else {
        if (!text) { fprintf(stderr, "Specify --text, --text-file, or --bench-utts\n"); return 1; }
        ptts_stats_t S;
        if (stdout_pcm) {
            ptts_synthesize_stream(eng, text, has_pv ? &pv : NULL, &opts, cb_stdout_pcm, NULL, &S);
        } else {
            pcm_vec_t vec = {0};
            ptts_synthesize_stream(eng, text, has_pv ? &pv : NULL, &opts, cb_collect, &vec, &S);
            if (out_wav) ptts_write_wav(out_wav, vec.buf, vec.len, PTTS_SAMPLE_RATE);
            free(vec.buf);
        }
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        double audio_s = (double)S.samples / PTTS_SAMPLE_RATE;
        FILE *out_log = stdout_pcm ? stderr : stdout;
        fprintf(out_log,
            "{\"ttfa_ms\":%.2f,\"total_ms\":%.2f,\"rtf\":%.4f,\"audio_s\":%.3f,\"frames\":%d,\"chunks\":%d,"
            "\"phones\":%d,\"eos\":%d,\"frontend_ms\":%.2f,\"prefill_ms\":%.2f,\"step_ms\":%.3f,"
            "\"lsd_ms_per_frame\":%.3f,\"dec_ms_per_frame\":%.3f,\"underrun_ms\":%.2f,\"peak_rss_mb\":%.1f}\n",
            S.ttfa_ms, S.total_ms, audio_s > 0 ? (S.total_ms / 1000.0 / audio_s) : 0.0, audio_s,
            S.frames, S.chunks, S.phones, S.eos, S.frontend_ms, S.prefill_ms,
            S.step_ms / (S.steps_run ? S.steps_run : 1), S.lsd_ms / (S.frames ? S.frames : 1),
            S.dec_ms / (S.frames ? S.frames : 1), S.underrun_ms, ru.ru_maxrss / 1024.0);
    }

    free(owned_text);
    if (has_pv) ptts_pvoice_free(&pv);
    ptts_destroy(eng);
    return 0;
}
