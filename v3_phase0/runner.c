/* PrimeTTS v3 skeleton: end-to-end streaming runner (C frontend + onnxruntime C API).
 *
 * text -> chunker -> text_norm -> dictionary + polyphone model -> phone prenet -> backbone prefill
 * on top of the .pvoice KV prefix -> per 80 ms frame: LSD head + one backbone step -> stateful
 * decoder every `emit` frames -> PCM. Weights are random: the pointer and the frame count are forced
 * to the benchmark's fixed shape (the pointer head is still computed).
 *
 * build: gcc -O3 -std=gnu11 runner.c -I$ORT/include -L$ORT/lib -lonnxruntime -lm -o runner
 */
#define _GNU_SOURCE
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include "onnxruntime_c_api.h"

#define HEAD 64
#define ZDIM 32
#define LAYERS 8
#define PV 62
#define SR 16000
#define FRAME_SAMPLES 1280
#define MAXPH 2048
#define MAXCH 1024
#define MAXSTATE 40

static const OrtApi *A;
static OrtMemoryInfo *MEM;
#define ORT(x) do { OrtStatus *s_ = (x); if (s_) { fprintf(stderr, "ORT %s:%d %s\n", __FILE__, __LINE__, \
    A->GetErrorMessage(s_)); exit(1); } } while (0)
#define DIE(...) do { fprintf(stderr, __VA_ARGS__); exit(1); } while (0)

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

/* ------------------------------------------------------------------ dictionaries */
static char *SYM[256], *LABEL[2048];
static int NSYM;
typedef struct { int kind, char_id, ncand; int *cand; char *reading; } Chr;   /* kind 1 mono, 2 poly */
static Chr *CHR;                 /* indexed by code point < 0x30000 */
static char **EW, **EP;
static int NE, CAPE;

static void load_dict(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) DIE("cannot open %s\n", path);
    CHR = calloc(0x30000, sizeof(Chr));
    static char line[65536];
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0;
        char *save, *t = strtok_r(line, "\t", &save), *a = strtok_r(NULL, "\t", &save), *b = strtok_r(NULL, "\t", &save);
        if (!t || !a || !b) continue;
        if (*t == 'S') { int i = atoi(a); SYM[i] = strdup(b); if (i >= NSYM) NSYM = i + 1; }
        else if (*t == 'L') LABEL[atoi(a)] = strdup(b);
        else if (*t == 'C') { int cp = atoi(a); if (cp < 0x30000) { CHR[cp].kind = 1; CHR[cp].reading = strdup(b); } }
        else if (*t == 'P') {
            int cp = atoi(a);
            char *c = strtok_r(NULL, "\t", &save);
            if (cp >= 0x30000 || !c) continue;
            Chr *h = &CHR[cp];
            h->kind = 2; h->char_id = atoi(b);
            int n = 1; for (char *p = c; *p; p++) n += *p == ',';
            h->cand = malloc(n * sizeof(int));
            for (char *p = c; h->ncand < n; p++) { h->cand[h->ncand++] = (int)strtol(p, &p, 10); if (!*p) break; }
        } else if (*t == 'E') {
            if (NE == CAPE) { CAPE = CAPE ? CAPE * 2 : 1 << 17; EW = realloc(EW, CAPE * sizeof *EW); EP = realloc(EP, CAPE * sizeof *EP); }
            EW[NE] = strdup(a); EP[NE++] = strdup(b);
        }
    }
    fclose(f);
}

static int sym_id(const char *s) {
    for (int i = 0; i < NSYM; i++) if (SYM[i] && !strcmp(SYM[i], s)) return i;
    return -1;
}

static const char *en_lookup(const char *w) {
    int lo = 0, hi = NE - 1;
    while (lo <= hi) {
        int m = (lo + hi) / 2, c = strcmp(w, EW[m]);
        if (!c) return EP[m];
        if (c < 0) hi = m - 1; else lo = m + 1;
    }
    return NULL;
}

/* ------------------------------------------------------------------ UTF-8 and text_norm */
static int u8dec(const char **p) {
    const unsigned char *s = (const unsigned char *)*p;
    int c = *s, n = 1;
    if (c >= 0xF0) { c &= 7; n = 4; } else if (c >= 0xE0) { c &= 15; n = 3; } else if (c >= 0xC0) { c &= 31; n = 2; }
    for (int i = 1; i < n; i++) c = c << 6 | (s[i] & 63);
    *p += n;
    return c;
}

static int is_zh(int c) { return c >= 0x3400 && c <= 0x9FFF; }
static int is_alpha(int c) { return (c | 32) >= 'a' && (c | 32) <= 'z'; }
static int is_digit(int c) { return c >= '0' && c <= '9'; }

static int emit_zh_number(int *o, const int *d, int n) {
    static const int DG[] = {0x96F6, 0x4E00, 0x4E8C, 0x4E09, 0x56DB, 0x4E94, 0x516D, 0x4E03, 0x516B, 0x4E5D};
    static const int UNIT[] = {0, 0x5341, 0x767E, 0x5343};                   /* 十 百 千 */
    int k = 0, v = 0;
    if (n > 4) { for (int i = 0; i < n; i++) o[k++] = DG[d[i]]; return k; }
    for (int i = 0; i < n; i++) v = v * 10 + d[i];
    if (!v) { o[0] = DG[0]; return 1; }
    int zero = 0;
    for (int u = 3, div = 1000; u >= 0; u--, div /= 10) {
        int x = v / div % 10;
        if (!x) { if (k) zero = 1; continue; }
        if (zero) { o[k++] = DG[0]; zero = 0; }
        if (!(u == 1 && x == 1 && !k)) o[k++] = DG[x];
        if (u) o[k++] = UNIT[u];
    }
    return k;
}

/* code points in, normalised code points out: full-width folding and number expansion */
static int text_norm(const char *s, const char *end, int *out) {
    int cp[MAXCH], n = 0, m = 0, zh = 0;
    while (s < end && n < MAXCH / 4) {
        int c = u8dec(&s);
        if (c >= 0xFF01 && c <= 0xFF5E) c -= 0xFEE0;
        if (c == 0x3002) c = '.';
        if (c == 0x3001) c = ',';
        zh |= is_zh(c);
        cp[n++] = c;
    }
    for (int i = 0; i < n; ) {
        if (is_digit(cp[i])) {
            int d[64], k = 0;
            while (i < n && is_digit(cp[i]) && k < 64) d[k++] = cp[i++] - '0';
            if (zh) m += emit_zh_number(out + m, d, k);
            else {
                static const char *EN[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"};
                for (int j = 0; j < k; j++) { out[m++] = ' '; for (const char *p = EN[d[j]]; *p; p++) out[m++] = *p; out[m++] = ' '; }
            }
        } else out[m++] = cp[i++];
    }
    return m;
}

/* ------------------------------------------------------------------ ORT helpers */
typedef struct {
    OrtSession *s;
    size_t ni, no;
    char **in, **out;
} Model;

static Model load_model(OrtEnv *env, OrtSessionOptions *so, const char *dir, const char *file) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, file);
    Model m;
    OrtAllocator *al;
    ORT(A->CreateSession(env, path, so, &m.s));
    ORT(A->GetAllocatorWithDefaultOptions(&al));
    ORT(A->SessionGetInputCount(m.s, &m.ni));
    ORT(A->SessionGetOutputCount(m.s, &m.no));
    m.in = malloc(m.ni * sizeof *m.in);
    m.out = malloc(m.no * sizeof *m.out);
    for (size_t i = 0; i < m.ni; i++) ORT(A->SessionGetInputName(m.s, i, al, &m.in[i]));
    for (size_t i = 0; i < m.no; i++) ORT(A->SessionGetOutputName(m.s, i, al, &m.out[i]));
    return m;
}

static void run(Model *m, OrtValue **in, OrtValue **out) {
    for (size_t i = 0; i < m->no; i++) out[i] = NULL;
    ORT(A->Run(m->s, NULL, (const char *const *)m->in, (const OrtValue *const *)in, m->ni,
               (const char *const *)m->out, m->no, out));
}

static OrtValue *tensor(void *data, ONNXTensorElementDataType type, int rank, int64_t a, int64_t b, int64_t c) {
    int64_t shape[3] = {a, b, c};
    size_t n = a * (rank > 1 ? b : 1) * (rank > 2 ? c : 1);
    OrtValue *v;
    ORT(A->CreateTensorWithDataAsOrtValue(MEM, data, n * (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ? 8 : 4),
                                          shape, rank, type, &v));
    return v;
}
#define TF(p, r, a, b, c) tensor(p, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, r, a, b, c)
#define TI(p, r, a, b) tensor(p, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, r, a, b, 0)
static void *data_of(OrtValue *v) { void *p; ORT(A->GetTensorMutableData(v, &p)); return p; }
static void drop(OrtValue **v, int n) { for (int i = 0; i < n; i++) { A->ReleaseValue(v[i]); v[i] = NULL; } }

/* ------------------------------------------------------------------ pipeline */
typedef struct {
    Model g2p, penc, bb, lsd, dec;
    int d, nstate, sdim[MAXSTATE][3], steps, emit, chunked, first_w, later_w;
    float pv[LAYERS][2][PV * HEAD];
} Tts;

typedef struct { int n; int64_t id[MAXPH], tone[MAXPH], lang[MAXPH]; int cjk, poly; } Phones;

typedef struct {
    double ttfa, total, fe, prefill, step, lsd, dec, underrun;
    int frames, chunks, nphones, max_chunk_phones, cjk, poly, steps_run;
    long samples;
} Stats;

static void add_ph(Phones *p, const char *sym, int tone, int lang) {
    int id = sym_id(sym);
    if (id < 0 || p->n >= MAXPH) return;
    p->id[p->n] = id; p->tone[p->n] = tone; p->lang[p->n++] = lang;
}

static void add_syllable(Phones *p, const char *r) {
    const char *end = r + strlen(r), *s = r;
    int tone = 0, k = 0;
    char unit[8][8];
    if (end > r && is_digit(end[-1])) tone = *--end - '0';
    while (s < end && k < 7) {
        const char *q = s;
        u8dec(&q);
        memcpy(unit[k], s, q - s); unit[k][q - s] = 0;
        if (sym_id(unit[k]) >= 0) k++;
        s = q;
    }
    for (int i = 0; i < k; i++) add_ph(p, unit[i], tone > 5 ? 5 : tone, 0);
    static const char *EMPTY_RIME[] = {"ㄓ", "ㄔ", "ㄕ", "ㄖ", "ㄗ", "ㄘ", "ㄙ"};
    if (k == 1) for (int i = 0; i < 7; i++) if (!strcmp(unit[0], EMPTY_RIME[i])) { add_ph(p, "ㄭ", tone, 0); break; }
}

static void add_arpa(Phones *p, const char *phones) {
    char buf[512], *save;
    snprintf(buf, sizeof buf, "%s", phones);
    for (char *t = strtok_r(buf, " ", &save); t; t = strtok_r(NULL, " ", &save)) {
        int stress = 0, L = strlen(t);
        if (L && is_digit(t[L - 1])) { stress = t[L - 1] - '0'; t[L - 1] = 0; }
        add_ph(p, t, stress, 1);
    }
}

static void add_english(Phones *p, const int *w, int n) {
    char low[64];
    int upper = 1;
    if (n > 60) n = 60;
    for (int i = 0; i < n; i++) { low[i] = w[i] == '\'' ? '\'' : (w[i] | 32); if (w[i] >= 'a') upper = 0; }
    low[n] = 0;
    const char *e = (upper && n <= 6) ? NULL : en_lookup(low);
    if (e) add_arpa(p, e);
    else for (int i = 0; i < n; i++) {              /* acronym or OOV: spell it */
        char one[2] = {low[i], 0};
        const char *x = en_lookup(one);
        if (low[i] == 'a') x = "EY1";
        if (x) add_arpa(p, x);
    }
    add_ph(p, "SP", 0, 1);
}

/* dictionary lookup + one polyphone-model call for the ambiguous positions */
static void frontend(Tts *t, const char *s, const char *end, Phones *p) {
    int c[MAXCH], n = text_norm(s, end, c), np = 0;
    int64_t ids[MAXCH], pos[MAXCH];
    const char *choice[MAXCH];
    p->n = p->cjk = p->poly = 0;
    for (int i = 0; i < n; i++) {
        Chr *h = c[i] < 0x30000 ? &CHR[c[i]] : NULL;
        ids[i] = h && h->kind == 2 ? 1 + h->char_id : 3584 + c[i] % 512;
        choice[i] = h && h->kind == 1 ? h->reading : NULL;
        if (h && h->kind) p->cjk++;
        if (h && h->kind == 2) pos[np++] = i;
    }
    p->poly = np;
    if (np) {
        OrtValue *in[2] = {TI(ids, 2, 1, n), TI(pos, 1, np, 0)}, *out[1];
        run(&t->g2p, in, out);
        const float *lg = data_of(out[0]);
        for (int q = 0; q < np; q++) {
            Chr *h = &CHR[c[pos[q]]];
            int best = h->cand[0];
            for (int k = 1; k < h->ncand; k++) if (lg[q * 1305 + h->cand[k]] > lg[q * 1305 + best]) best = h->cand[k];
            choice[pos[q]] = LABEL[best];
        }
        drop(in, 2); drop(out, 1);
    }
    for (int i = 0; i < n; ) {
        if (choice[i]) add_syllable(p, choice[i++]);
        else if (is_alpha(c[i])) {
            int j = i;
            while (j < n && (is_alpha(c[j]) || c[j] == '\'')) j++;
            add_english(p, c + i, j - i);
            i = j;
        } else {
            if (c[i] == ' ') { if (p->n && p->id[p->n - 1] != sym_id("SP")) add_ph(p, "SP", 0, 0); }
            else if (c[i] < 128 || c[i] == 0x2026) {
                char u[4] = {0};
                if (c[i] == 0x2026) strcpy(u, "…"); else u[0] = c[i];
                add_ph(p, u, 0, 0);
            }
            i++;
        }
    }
}

/* clause-level chunking: returns number of chunks; w = weight (CJK char 1, English word 1.5) */
typedef struct { const char *s, *e; float w; } Chunk;

static int chunk_text(const Tts *t, const char *text, Chunk *out) {
    int n = 0;
    float w = 0;
    const char *start = text, *p = text;
    int inword = 0;
    while (*p) {
        const char *q = p;
        int c = u8dec(&q);
        if (is_zh(c)) w += 1;
        if (is_alpha(c)) { if (!inword) w += 1.5f; inword = 1; } else inword = 0;
        int punct = c == 0x3002 || c == 0xFF0C || c == 0xFF01 || c == 0xFF1F || c == 0xFF1B || c == 0x3001 ||
                    ((c == '.' || c == ',' || c == '?' || c == '!' || c == ';') && (*q == ' ' || !*q));
        int strong = c == 0x3002 || c == 0xFF1F || c == 0xFF01 || c == '.' || c == '?' || c == '!';
        float want = n ? t->later_w : t->first_w;
        int hard = w >= want * 1.6f && !inword && (is_zh(c) || c == ' ');
        if (t->chunked && ((punct && (w >= want || (strong && w >= 4))) || hard)) {
            out[n++] = (Chunk){start, q, w};
            start = q; w = 0; inword = 0;
        }
        p = q;
    }
    if (p > start) {
        if (w < 1 && n) out[n - 1].e = p;
        else out[n++] = (Chunk){start, p, w > 0 ? w : 1};
    }
    return n;
}

static void rope(float *cs, float *sn, int pos) {
    static float inv[HEAD / 2];
    if (!inv[0]) for (int i = 0; i < HEAD / 2; i++) inv[i] = powf(10000.f, -(float)i / (HEAD / 2));
    for (int i = 0; i < HEAD / 2; i++) {
        cs[i] = cs[i + HEAD / 2] = cosf(pos * inv[i]);
        sn[i] = sn[i + HEAD / 2] = sinf(pos * inv[i]);
    }
}

/* one backbone call over n new positions; kv[16] is replaced by the grown cache */
static void backbone(Tts *t, float *x, float *z, int n, int start, int past, OrtValue **kv, OrtValue **h, OrtValue **ptr) {
    float *cs = malloc((size_t)n * HEAD * 4), *sn = malloc((size_t)n * HEAD * 4),
          *mask = calloc((size_t)n * (past + n), 4);
    for (int i = 0; i < n; i++) {
        rope(cs + i * HEAD, sn + i * HEAD, start + i);
        for (int j = past + i + 1; j < past + n; j++) mask[i * (past + n) + j] = -1e9f;
    }
    OrtValue *in[5 + 16] = {TF(x, 2, n, t->d, 0), TF(z, 2, n, ZDIM, 0), TF(cs, 2, n, HEAD, 0),
                            TF(sn, 2, n, HEAD, 0), TF(mask, 2, n, past + n, 0)};
    OrtValue *out[2 + 16];
    memcpy(in + 5, kv, sizeof(OrtValue *) * 16);
    run(&t->bb, in, out);
    drop(in, 5);
    drop(kv, 16);
    memcpy(kv, out + 2, sizeof(OrtValue *) * 16);
    *h = out[0];
    *ptr = out[1];
    free(cs); free(sn); free(mask);
}

static float gauss(uint32_t *s) {
    float u[2];
    for (int i = 0; i < 2; i++) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; u[i] = (*s >> 8) * (1.f / 16777216.f) + 3e-8f; }
    return sqrtf(-2 * logf(u[0])) * cosf(6.2831853f * u[1]);
}

typedef struct { float z[ZDIM * 8]; int n; OrtValue *st[MAXSTATE]; float *zero[MAXSTATE]; double t0; } Stream;

static void flush_decoder(Tts *t, Stream *sm, Stats *S) {
    if (!sm->n) return;
    double a = now_ms();
    float zc[ZDIM * 8];                                   /* [1, ZDIM, T] */
    for (int i = 0; i < sm->n; i++) for (int k = 0; k < ZDIM; k++) zc[k * sm->n + i] = sm->z[i * ZDIM + k];
    OrtValue *in[1 + MAXSTATE], *out[1 + MAXSTATE];
    in[0] = TF(zc, 3, 1, ZDIM, sm->n);
    memcpy(in + 1, sm->st, sizeof(OrtValue *) * t->nstate);
    run(&t->dec, in, out);
    double b = now_ms();
    S->dec += b - a;
    if (!S->samples) S->ttfa = b - sm->t0;
    else {                                                /* playback started at ttfa */
        double late = (b - sm->t0) - (S->ttfa + S->samples * 1000.0 / SR);
        if (late > S->underrun) S->underrun = late;
    }
    S->samples += sm->n * FRAME_SAMPLES;
    drop(in, 1 + t->nstate);
    memcpy(sm->st, out + 1, sizeof(OrtValue *) * t->nstate);
    drop(out, 1);
    sm->n = 0;
}

static void synth(Tts *t, const char *text, int total_frames, Stats *S) {
    memset(S, 0, sizeof *S);
    Stream sm = {.t0 = now_ms()};
    for (int i = 0; i < t->nstate; i++) {
        size_t n = (size_t)t->sdim[i][0] * t->sdim[i][1] * t->sdim[i][2];
        sm.zero[i] = calloc(n, 4);
        sm.st[i] = TF(sm.zero[i], 3, t->sdim[i][0], t->sdim[i][1], t->sdim[i][2]);
    }
    static Chunk ch[256];
    static Phones ph;
    int nc = chunk_text(t, text, ch), done = 0;
    float wsum = 0, wacc = 0;
    for (int i = 0; i < nc; i++) wsum += ch[i].w;
    S->chunks = nc;
    uint32_t seed = 1234;
    for (int c = 0; c < nc; c++) {
        wacc += ch[c].w;
        int frames = (c == nc - 1 ? total_frames : (int)(total_frames * wacc / wsum + .5f)) - done;
        done += frames;
        double a = now_ms();
        frontend(t, ch[c].s, ch[c].e, &ph);
        double b = now_ms();
        S->fe += b - a;
        S->cjk += ph.cjk; S->poly += ph.poly; S->nphones += ph.n;
        if (ph.n > S->max_chunk_phones) S->max_chunk_phones = ph.n;
        if (!ph.n || frames <= 0) continue;

        OrtValue *in[3] = {TI(ph.id, 1, ph.n, 0), TI(ph.tone, 1, ph.n, 0), TI(ph.lang, 1, ph.n, 0)}, *u[1];
        run(&t->penc, in, u);
        drop(in, 3);
        float *U = data_of(u[0]);
        float *zz = calloc((size_t)ph.n * ZDIM, 4);
        OrtValue *kv[16], *h, *ptr;
        for (int l = 0; l < LAYERS; l++) for (int k = 0; k < 2; k++) kv[2 * l + k] = TF(t->pv[l][k], 2, PV, HEAD, 0);
        int pos = PV;
        backbone(t, U, zz, ph.n, pos, PV, kv, &h, &ptr);
        pos += ph.n;
        free(zz);
        S->prefill += now_ms() - b;

        for (int f = 0; f < frames; f++) {
            double l0 = now_ms();
            float z[ZDIM], st[2];
            for (int k = 0; k < ZDIM; k++) z[k] = 0.7f * gauss(&seed);
            int hn = f ? 1 : ph.n;
            float *hlast = (float *)data_of(h) + (size_t)(hn - 1) * t->d;
            for (int s = 0; s < t->steps; s++) {
                st[0] = (float)s / t->steps; st[1] = (float)(s + 1) / t->steps;
                OrtValue *li[3] = {TF(hlast, 2, 1, t->d, 0), TF(z, 2, 1, ZDIM, 0), TF(st, 2, 1, 2, 0)}, *lo[1];
                run(&t->lsd, li, lo);
                const float *v = data_of(lo[0]);
                for (int k = 0; k < ZDIM; k++) z[k] += (st[1] - st[0]) * v[k];
                drop(li, 3); drop(lo, 1);
            }
            S->lsd += now_ms() - l0;
            drop(&h, 1); drop(&ptr, 1);
            memcpy(sm.z + sm.n * ZDIM, z, sizeof z);
            sm.n++; S->frames++;
            if (sm.n == t->emit) flush_decoder(t, &sm, S);
            if (f + 1 < frames) {
                double s0 = now_ms();
                int p = (int)((int64_t)(f + 1) * ph.n / frames);       /* forced monotonic pointer */
                float *x = malloc(t->d * 4);
                memcpy(x, U + (size_t)p * t->d, t->d * 4);
                backbone(t, x, z, 1, pos, PV + pos - PV, kv, &h, &ptr);
                pos++;
                free(x);
                S->step += now_ms() - s0;
                S->steps_run++;
            }
        }
        flush_decoder(t, &sm, S);                          /* chunk boundary */
        drop(kv, 16);
        drop(u, 1);
    }
    S->total = now_ms() - sm.t0;
    drop(sm.st, t->nstate);
    for (int i = 0; i < t->nstate; i++) free(sm.zero[i]);
}

static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double median(double *v, int n) { qsort(v, n, sizeof *v, cmpd); return n & 1 ? v[n / 2] : .5 * (v[n / 2 - 1] + v[n / 2]); }

int main(int argc, char **argv) {
    const char *dir = NULL, *dict = NULL, *utts = NULL, *tag = "";
    int threads = 4, runs = 10, warm = 3, int8 = 0;
    static Tts t;
    t.steps = 1; t.emit = 1; t.chunked = 1; t.first_w = 8; t.later_w = 24;
    for (int i = 1; i < argc; i++) {
        #define OPT(n) (!strcmp(argv[i], n) && i + 1 < argc)
        if (OPT("--models")) dir = argv[++i];
        else if (OPT("--dict")) dict = argv[++i];
        else if (OPT("--utts")) utts = argv[++i];
        else if (OPT("--tag")) tag = argv[++i];
        else if (OPT("--threads")) threads = atoi(argv[++i]);
        else if (OPT("--runs")) runs = atoi(argv[++i]);
        else if (OPT("--warmup")) warm = atoi(argv[++i]);
        else if (OPT("--steps")) t.steps = atoi(argv[++i]);
        else if (OPT("--emit")) t.emit = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--int8")) int8 = 1;
        else if (!strcmp(argv[i], "--nochunk")) t.chunked = 0;
        else DIE("unknown option %s\n", argv[i]);
    }
    if (!dir || !dict || !utts || runs > 100 || t.emit < 1 || t.emit > 8) DIE("need --models --dict --utts\n");

    double load0 = now_ms();
    A = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    OrtEnv *env;
    OrtThreadingOptions *to;
    OrtSessionOptions *so;
    ORT(A->CreateThreadingOptions(&to));
    ORT(A->SetGlobalIntraOpNumThreads(to, threads));
    ORT(A->SetGlobalInterOpNumThreads(to, 1));
    ORT(A->CreateEnvWithGlobalThreadPools(ORT_LOGGING_LEVEL_ERROR, "v3", to, &env));
    ORT(A->CreateSessionOptions(&so));
    ORT(A->DisablePerSessionThreads(so));
    ORT(A->DisableCpuMemArena(so));
    ORT(A->DisableMemPattern(so));
    ORT(A->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
    ORT(A->AddSessionConfigEntry(so, "session.set_denormal_as_zero", "1"));
    ORT(A->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &MEM));
    load_dict(dict);
    t.g2p = load_model(env, so, dir, int8 ? "g2p.int8.onnx" : "g2p.onnx");
    t.penc = load_model(env, so, dir, "phone_enc.onnx");
    t.bb = load_model(env, so, dir, int8 ? "backbone.int8.onnx" : "backbone.onnx");
    t.lsd = load_model(env, so, dir, "lsd.onnx");
    t.dec = load_model(env, so, dir, "dec.onnx");
    char path[1024];
    snprintf(path, sizeof path, "%s/dims.txt", dir);
    FILE *f = fopen(path, "r");
    if (!f || fscanf(f, "%d %d", &t.d, &t.nstate) != 2 || t.nstate > MAXSTATE) DIE("bad dims.txt\n");
    for (int i = 0; i < t.nstate; i++)
        if (fscanf(f, "%d %d %d", &t.sdim[i][0], &t.sdim[i][1], &t.sdim[i][2]) != 3) DIE("bad dims.txt\n");
    fclose(f);
    snprintf(path, sizeof path, "%s/voice.pvoice", dir);
    f = fopen(path, "rb");
    if (!f || fread(t.pv, 1, sizeof t.pv, f) != sizeof t.pv) DIE("bad pvoice\n");
    fclose(f);
    fprintf(stderr, "loaded in %.0f ms\n", now_ms() - load0);

    f = fopen(utts, "r");
    if (!f) DIE("no utterances\n");
    static char line[8192];
    while (fgets(line, sizeof line, f)) {
        line[strcspn(line, "\n")] = 0;
        char *save, *name = strtok_r(line, "\t", &save), *fr = strtok_r(NULL, "\t", &save), *text = strtok_r(NULL, "\t", &save);
        if (!name || !fr || !text) continue;
        int frames = atoi(fr);
        static double ttfa[100], total[100], fe[100], pre[100], step[100], lsd[100], dec[100], under[100];
        Stats S;
        for (int i = 0; i < warm; i++) synth(&t, text, frames, &S);
        for (int i = 0; i < runs; i++) {
            synth(&t, text, frames, &S);
            ttfa[i] = S.ttfa; total[i] = S.total; fe[i] = S.fe; pre[i] = S.prefill;
            step[i] = S.step / (S.steps_run ? S.steps_run : 1); lsd[i] = S.lsd / S.frames;
            dec[i] = S.dec / S.frames; under[i] = S.underrun;
        }
        struct rusage ru;
        getrusage(RUSAGE_SELF, &ru);
        double audio = (double)S.samples / SR, tot = median(total, runs), tt = median(ttfa, runs);
        printf("{\"tag\":\"%s\",\"utt\":\"%s\",\"threads\":%d,\"int8\":%d,\"steps\":%d,\"emit\":%d,\"chunked\":%d,"
               "\"audio_s\":%.2f,\"frames\":%d,\"chunks\":%d,\"phones\":%d,\"max_chunk_phones\":%d,\"cjk\":%d,\"poly\":%d,"
               "\"total_ms\":%.1f,\"rtf\":%.4f,\"ttfa_ms\":%.1f,\"ttfa_max_ms\":%.1f,\"frontend_ms\":%.2f,\"prefill_ms\":%.1f,"
               "\"step_ms\":%.3f,\"lsd_ms_per_frame\":%.3f,\"dec_ms_per_frame\":%.3f,\"underrun_ms\":%.1f,\"peak_rss_mb\":%.1f}\n",
               tag, name, threads, int8, t.steps, t.emit, t.chunked, audio, S.frames, S.chunks, S.nphones,
               S.max_chunk_phones, S.cjk, S.poly, tot, tot / 1000 / audio, tt, ttfa[runs - 1], median(fe, runs),
               median(pre, runs), median(step, runs), median(lsd, runs), median(dec, runs), median(under, runs),
               ru.ru_maxrss / 1024.0);
        fflush(stdout);
    }
    return 0;
}
