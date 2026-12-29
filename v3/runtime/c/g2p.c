/* SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0 */
/* Production C G2P frontend matching prime-g2p-tw (v3/g2p/text_norm.py + frontend.py). */
#define _POSIX_C_SOURCE 200809L
#include "g2p_internal.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define MAX_CP      0x30000
#define MAX_TEXT_CP 4096
#define MAX_WORD_L  16

/* ---- UTF-8 helpers ---- */
static int u8_dec(const char **p) {
    const unsigned char *s = (const unsigned char *)*p;
    int c = *s, n = 1;
    if (c >= 0xF0) { c &= 7; n = 4; }
    else if (c >= 0xE0) { c &= 15; n = 3; }
    else if (c >= 0xC0) { c &= 31; n = 2; }
    for (int i = 1; i < n && s[i]; i++) c = (c << 6) | (s[i] & 63);
    *p += n;
    return c;
}

static int u8_enc(int cp, char *buf) {
    if (cp < 0x80) { buf[0] = (char)cp; return 1; }
    if (cp < 0x800) { buf[0] = (char)(0xC0 | (cp >> 6)); buf[1] = (char)(0x80 | (cp & 63)); return 2; }
    if (cp < 0x10000) {
        buf[0] = (char)(0xE0 | (cp >> 12));
        buf[1] = (char)(0x80 | ((cp >> 6) & 63));
        buf[2] = (char)(0x80 | (cp & 63));
        return 3;
    }
    buf[0] = (char)(0xF0 | (cp >> 18));
    buf[1] = (char)(0x80 | ((cp >> 12) & 63));
    buf[2] = (char)(0x80 | ((cp >> 6) & 63));
    buf[3] = (char)(0x80 | (cp & 63));
    return 4;
}

static int is_zh(int c) { return c >= 0x3400 && c <= 0x9FFF; }
static int is_ascii_alpha(int c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int is_ascii_upper(int c) { return c >= 'A' && c <= 'Z'; }
static int is_ascii_lower(int c) { return c >= 'a' && c <= 'z'; }
static int is_ascii_digit(int c) { return c >= '0' && c <= '9'; }
static int is_ascii_alnum(int c) { return is_ascii_alpha(c) || is_ascii_digit(c); }
static int is_zhuyin(int c) { return c >= 0x3105 && c <= 0x3129; }

/* Dynamic UTF-8 string builder */
typedef struct { char *buf; size_t len, cap; } sbuf_t;

static void sb_init(sbuf_t *b) { b->cap = 512; b->len = 0; b->buf = (char *)malloc(b->cap); b->buf[0] = 0; }
static void sb_grow(sbuf_t *b, size_t add) {
    if (b->len + add + 1 <= b->cap) return;
    while (b->len + add + 1 > b->cap) b->cap *= 2;
    b->buf = (char *)realloc(b->buf, b->cap);
}
static void sb_puts_n(sbuf_t *b, const char *s, size_t n) {
    sb_grow(b, n);
    memcpy(b->buf + b->len, s, n);
    b->len += n;
    b->buf[b->len] = 0;
}
static void sb_puts(sbuf_t *b, const char *s) { sb_puts_n(b, s, strlen(s)); }
static void sb_putc(sbuf_t *b, char c) { sb_grow(b, 1); b->buf[b->len++] = c; b->buf[b->len] = 0; }
static void sb_putcp(sbuf_t *b, int cp) { char tmp[4]; int n = u8_enc(cp, tmp); sb_puts_n(b, tmp, (size_t)n); }

/* ---- Data structures ---- */
typedef struct {
    int n_off;
    int off[MAX_WORD_L];
    char *reading[MAX_WORD_L];
} word_entry_t;

typedef struct {
    char *key; /* UTF-8 word */
    word_entry_t val;
} word_kv_t;

typedef struct {
    char *key;
    char *val;
} str_kv_t;

typedef struct {
    int ncand;
    int *cand;
} poly_cands_t;

struct ptts_g2p_ctx {
    char *sym[256];
    int nsym;
    int *char_id;          /* [MAX_CP], 0 = unknown (-> 1) */
    char **labels;
    int nlabels, cap_labels;
    int letter_id[128];    /* ASCII char -> oov letter id */
    char **oov_phones;
    int noov_phones, cap_oov;
    int *s2tw;             /* [MAX_CP], 0 = identity */
    char **default_reading;/* [MAX_CP] */
    char **conj_reading;   /* [MAX_CP] */
    poly_cands_t *poly;    /* [MAX_CP] */

    word_kv_t *words;
    int nwords, cap_words, max_word_chars;
    word_kv_t *user_words;
    int nuser_words, cap_user_words, max_uword_chars;

    str_kv_t *user_en;
    int nuser_en, cap_user_en;
    str_kv_t *cmu;
    int ncmu, cap_cmu;
};

static int cmp_word_kv(const void *a, const void *b) {
    return strcmp(((const word_kv_t *)a)->key, ((const word_kv_t *)b)->key);
}
static int cmp_str_kv(const void *a, const void *b) {
    return strcmp(((const str_kv_t *)a)->key, ((const str_kv_t *)b)->key);
}

static const word_entry_t *find_word(const word_kv_t *arr, int n, const char *key) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int m = (lo + hi) / 2;
        int c = strcmp(key, arr[m].key);
        if (c == 0) return &arr[m].val;
        if (c < 0) hi = m - 1; else lo = m + 1;
    }
    return NULL;
}

static const char *find_str(const str_kv_t *arr, int n, const char *key) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int m = (lo + hi) / 2;
        int c = strcmp(key, arr[m].key);
        if (c == 0) return arr[m].val;
        if (c < 0) hi = m - 1; else lo = m + 1;
    }
    return NULL;
}

static int u8_char_count(const char *s) {
    int n = 0;
    while (*s) { u8_dec(&s); n++; }
    return n;
}

static void parse_word_spec(const char *spec, word_entry_t *e) {
    e->n_off = 0;
    char *copy = strdup(spec);
    char *save = NULL;
    for (char *tok = strtok_r(copy, ",", &save); tok && e->n_off < MAX_WORD_L; tok = strtok_r(NULL, ",", &save)) {
        char *col = strchr(tok, ':');
        if (!col) continue;
        *col = 0;
        e->off[e->n_off] = atoi(tok);
        e->reading[e->n_off] = strdup(col + 1);
        e->n_off++;
    }
    free(copy);
}

ptts_g2p_ctx_t *ptts_g2p_load(const char *tsv_path) {
    FILE *f = fopen(tsv_path, "rb");
    if (!f) {
        fprintf(stderr, "g2p: cannot open %s\n", tsv_path);
        return NULL;
    }
    ptts_g2p_ctx_t *g = (ptts_g2p_ctx_t *)calloc(1, sizeof *g);
    g->char_id = (int *)calloc(MAX_CP, sizeof(int));
    g->s2tw = (int *)calloc(MAX_CP, sizeof(int));
    g->default_reading = (char **)calloc(MAX_CP, sizeof(char *));
    g->conj_reading = (char **)calloc(MAX_CP, sizeof(char *));
    g->poly = (poly_cands_t *)calloc(MAX_CP, sizeof(poly_cands_t));

    static char line[65536];
    while (fgets(line, sizeof line, f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = 0;
        if (!len) continue;
        char *t1 = strchr(line, '\t');
        if (!t1) continue;
        *t1 = 0;
        char *a = t1 + 1;
        char *t2 = strchr(a, '\t');
        if (!t2) continue;
        *t2 = 0;
        char *b = t2 + 1;
        char tag = line[0];

        if (tag == 'S') {
            int id = atoi(a);
            if (id >= 0 && id < 256) {
                g->sym[id] = strdup(b);
                if (id >= g->nsym) g->nsym = id + 1;
            }
        } else if (tag == 'M') {
            int id = atoi(a), cp = atoi(b);
            if (cp >= 0 && cp < MAX_CP) g->char_id[cp] = id;
        } else if (tag == 'L') {
            int id = atoi(a);
            if (id >= g->cap_labels) {
                int nc = id + 256;
                g->labels = (char **)realloc(g->labels, (size_t)nc * sizeof(char *));
                memset(g->labels + g->cap_labels, 0, (size_t)(nc - g->cap_labels) * sizeof(char *));
                g->cap_labels = nc;
            }
            g->labels[id] = strdup(b);
            if (id >= g->nlabels) g->nlabels = id + 1;
        } else if (tag == 'A') {
            int id = atoi(a);
            unsigned char ch = (unsigned char)b[0];
            if (ch < 128) g->letter_id[ch] = id;
        } else if (tag == 'O') {
            int id = atoi(a);
            if (id >= g->cap_oov) {
                int nc = id + 128;
                g->oov_phones = (char **)realloc(g->oov_phones, (size_t)nc * sizeof(char *));
                memset(g->oov_phones + g->cap_oov, 0, (size_t)(nc - g->cap_oov) * sizeof(char *));
                g->cap_oov = nc;
            }
            g->oov_phones[id] = strdup(b);
            if (id >= g->noov_phones) g->noov_phones = id + 1;
        } else if (tag == 'T') {
            int src = atoi(a), dst = atoi(b);
            if (src >= 0 && src < MAX_CP) g->s2tw[src] = dst;
        } else if (tag == 'C') {
            int cp = atoi(a);
            if (cp >= 0 && cp < MAX_CP) {
                free(g->default_reading[cp]);
                g->default_reading[cp] = strdup(b);
            }
        } else if (tag == 'J') {
            int cp = atoi(a);
            if (cp >= 0 && cp < MAX_CP) {
                free(g->conj_reading[cp]);
                g->conj_reading[cp] = strdup(b);
            }
        } else if (tag == 'P') {
            int cp = atoi(a);
            if (cp >= 0 && cp < MAX_CP) {
                int n = 1;
                for (char *p = b; *p; p++) if (*p == ',') n++;
                g->poly[cp].cand = (int *)malloc((size_t)n * sizeof(int));
                g->poly[cp].ncand = 0;
                char *p = b;
                while (*p && g->poly[cp].ncand < n) {
                    char *endp = NULL;
                    g->poly[cp].cand[g->poly[cp].ncand++] = (int)strtol(p, &endp, 10);
                    if (!endp || *endp != ',') break;
                    p = endp + 1;
                }
            }
        } else if (tag == 'W' || tag == 'U') {
            word_kv_t **arr = (tag == 'W') ? &g->words : &g->user_words;
            int *cnt = (tag == 'W') ? &g->nwords : &g->nuser_words;
            int *cap = (tag == 'W') ? &g->cap_words : &g->cap_user_words;
            int *maxc = (tag == 'W') ? &g->max_word_chars : &g->max_uword_chars;
            if (*cnt == *cap) {
                *cap = *cap ? (*cap * 2) : 4096;
                *arr = (word_kv_t *)realloc(*arr, (size_t)(*cap) * sizeof(word_kv_t));
            }
            (*arr)[*cnt].key = strdup(a);
            parse_word_spec(b, &(*arr)[*cnt].val);
            int cc = u8_char_count(a);
            if (cc > *maxc) *maxc = cc;
            (*cnt)++;
        } else if (tag == 'N' || tag == 'E') {
            str_kv_t **arr = (tag == 'N') ? &g->user_en : &g->cmu;
            int *cnt = (tag == 'N') ? &g->nuser_en : &g->ncmu;
            int *cap = (tag == 'N') ? &g->cap_user_en : &g->cap_cmu;
            if (*cnt == *cap) {
                *cap = *cap ? (*cap * 2) : (tag == 'E' ? 131072 : 64);
                *arr = (str_kv_t *)realloc(*arr, (size_t)(*cap) * sizeof(str_kv_t));
            }
            (*arr)[*cnt].key = strdup(a);
            (*arr)[*cnt].val = strdup(b);
            (*cnt)++;
        }
    }
    fclose(f);

    if (g->nwords > 1) qsort(g->words, (size_t)g->nwords, sizeof(word_kv_t), cmp_word_kv);
    if (g->nuser_words > 1) qsort(g->user_words, (size_t)g->nuser_words, sizeof(word_kv_t), cmp_word_kv);
    if (g->nuser_en > 1) qsort(g->user_en, (size_t)g->nuser_en, sizeof(str_kv_t), cmp_str_kv);
    if (g->ncmu > 1) qsort(g->cmu, (size_t)g->ncmu, sizeof(str_kv_t), cmp_str_kv);
    return g;
}

void ptts_g2p_free(ptts_g2p_ctx_t *g) {
    if (!g) return;
    for (int i = 0; i < 256; i++) free(g->sym[i]);
    free(g->char_id);
    for (int i = 0; i < g->nlabels; i++) free(g->labels[i]);
    free(g->labels);
    for (int i = 0; i < g->noov_phones; i++) free(g->oov_phones[i]);
    free(g->oov_phones);
    free(g->s2tw);
    for (int i = 0; i < MAX_CP; i++) {
        free(g->default_reading[i]);
        free(g->conj_reading[i]);
        free(g->poly[i].cand);
    }
    free(g->default_reading);
    free(g->conj_reading);
    free(g->poly);
    for (int i = 0; i < g->nwords; i++) {
        free(g->words[i].key);
        for (int k = 0; k < g->words[i].val.n_off; k++) free(g->words[i].val.reading[k]);
    }
    free(g->words);
    for (int i = 0; i < g->nuser_words; i++) {
        free(g->user_words[i].key);
        for (int k = 0; k < g->user_words[i].val.n_off; k++) free(g->user_words[i].val.reading[k]);
    }
    free(g->user_words);
    for (int i = 0; i < g->nuser_en; i++) { free(g->user_en[i].key); free(g->user_en[i].val); }
    free(g->user_en);
    for (int i = 0; i < g->ncmu; i++) { free(g->cmu[i].key); free(g->cmu[i].val); }
    free(g->cmu);
    free(g);
}

/* ============================================================================
 * Number verbalization (matching v3/g2p/text_norm.py)
 * ============================================================================ */
static const char *ZH_DIGITS[10] = {"零","一","二","三","四","五","六","七","八","九"};
static const char *EN_ONES[20] = {
    "zero","one","two","three","four","five","six","seven","eight","nine",
    "ten","eleven","twelve","thirteen","fourteen","fifteen","sixteen","seventeen","eighteen","nineteen"
};
static const char *EN_TENS[10] = {
    "","","twenty","thirty","forty","fifty","sixty","seventy","eighty","ninety"
};
static const char *EN_MONTHS[12] = {
    "January","February","March","April","May","June",
    "July","August","September","October","November","December"
};

static void emit_digits(sbuf_t *b, const char *s, int len, int en) {
    for (int i = 0; i < len; i++) {
        if (!is_ascii_digit(s[i])) continue;
        int d = s[i] - '0';
        if (en) {
            if (i > 0) sb_putc(b, ' ');
            sb_puts(b, EN_ONES[d]);
        } else {
            sb_puts(b, ZH_DIGITS[d]);
        }
    }
}

static void emit_zh_four(sbuf_t *b, int x) {
    static const int P[4] = {1000, 100, 10, 1};
    static const char *U[4] = {"千", "百", "十", ""};
    int zero = 0, any = 0;
    for (int i = 0; i < 4; i++) {
        int d = (x / P[i]) % 10;
        if (d) {
            if (zero) sb_puts(b, "零");
            sb_puts(b, (d == 2 && P[i] == 1000) ? "兩" : ZH_DIGITS[d]);
            sb_puts(b, U[i]);
            zero = 0;
            any = 1;
        } else if (any) {
            zero = 1;
        }
    }
}

static void emit_zh_int(sbuf_t *b, long long n) {
    if (n == 0) { sb_puts(b, "零"); return; }
    sbuf_t tmp; sb_init(&tmp);
    static const char *U[4] = {"兆", "億", "萬", ""};
    static const long long D[4] = {1000000000000LL, 100000000LL, 10000LL, 1LL};
    int gap = 0;
    for (int i = 0; i < 4; i++) {
        int x = (int)((n / D[i]) % 10000LL);
        if (!x) { gap = (tmp.len > 0); continue; }
        if (tmp.len > 0 && (gap || x < 1000)) sb_puts(&tmp, "零");
        if (x == 2 && i < 3) sb_puts(&tmp, "兩");
        else emit_zh_four(&tmp, x);
        sb_puts(&tmp, U[i]);
        gap = 0;
    }
    /* Strip leading "一十" -> "十" */
    if (tmp.len >= 6 && memcmp(tmp.buf, "一十", 6) == 0) sb_puts(b, tmp.buf + 3);
    else sb_puts(b, tmp.buf);
    free(tmp.buf);
}

static void emit_en_int(sbuf_t *b, long long n) {
    if (n < 20) { sb_puts(b, EN_ONES[n]); return; }
    if (n < 100) {
        sb_puts(b, EN_TENS[n / 10]);
        if (n % 10) { sb_putc(b, ' '); sb_puts(b, EN_ONES[n % 10]); }
        return;
    }
    if (n < 1000) {
        sb_puts(b, EN_ONES[n / 100]);
        sb_puts(b, " hundred");
        if (n % 100) { sb_putc(b, ' '); emit_en_int(b, n % 100); }
        return;
    }
    static const long long V[4] = {1000000000000LL, 1000000000LL, 1000000LL, 1000LL};
    static const char *N[4] = {"trillion", "billion", "million", "thousand"};
    for (int i = 0; i < 4; i++) {
        if (n >= V[i]) {
            emit_en_int(b, n / V[i]);
            sb_putc(b, ' '); sb_puts(b, N[i]);
            if (n % V[i]) { sb_putc(b, ' '); emit_en_int(b, n % V[i]); }
            return;
        }
    }
}

static void emit_en_ordinal(sbuf_t *b, int n) {
    sbuf_t tmp; sb_init(&tmp);
    emit_en_int(&tmp, n);
    char *sp = strrchr(tmp.buf, ' ');
    char *last = sp ? (sp + 1) : tmp.buf;
    if (sp) sb_puts_n(b, tmp.buf, (size_t)(sp - tmp.buf + 1));
    if (!strcmp(last, "one")) sb_puts(b, "first");
    else if (!strcmp(last, "two")) sb_puts(b, "second");
    else if (!strcmp(last, "three")) sb_puts(b, "third");
    else if (!strcmp(last, "five")) sb_puts(b, "fifth");
    else if (!strcmp(last, "eight")) sb_puts(b, "eighth");
    else if (!strcmp(last, "nine")) sb_puts(b, "ninth");
    else if (!strcmp(last, "twelve")) sb_puts(b, "twelfth");
    else {
        size_t l = strlen(last);
        if (l > 0 && last[l - 1] == 'y') { sb_puts_n(b, last, l - 1); sb_puts(b, "ieth"); }
        else { sb_puts(b, last); sb_puts(b, "th"); }
    }
    free(tmp.buf);
}

static void emit_en_year(sbuf_t *b, int y) {
    if (y >= 2000 && y <= 2009) {
        sb_puts(b, "two thousand");
        if (y > 2000) { sb_putc(b, ' '); emit_en_int(b, y % 100); }
        return;
    }
    if (y >= 1100 && y <= 2099) {
        int hi = y / 100, lo = y % 100;
        emit_en_int(b, hi);
        sb_putc(b, ' ');
        if (lo == 0) sb_puts(b, "hundred");
        else if (lo < 10) { sb_puts(b, "oh "); emit_en_int(b, lo); }
        else emit_en_int(b, lo);
        return;
    }
    emit_en_int(b, y);
}

static void emit_number_words(sbuf_t *b, const char *n_digits, const char *frac, int flen, int en) {
    long long v = strtoll(n_digits, NULL, 10);
    if (en) {
        emit_en_int(b, v);
        if (frac && flen > 0) { sb_puts(b, " point "); emit_digits(b, frac, flen, 1); }
    } else {
        emit_zh_int(b, v);
        if (frac && flen > 0) { sb_puts(b, "點"); emit_digits(b, frac, flen, 0); }
    }
}

/* ---- Context helpers on UTF-8 byte buffer ---- */
static int en_ctx(const char *t, size_t s, size_t e) {
    /* Nearest letter or Han char, left first */
    const char *p = t;
    int last_c = -1;
    while ((size_t)(p - t) < s) {
        int c = u8_dec(&p);
        if (is_zh(c) || is_ascii_alpha(c)) last_c = c;
    }
    if (last_c >= 0) return !is_zh(last_c);
    p = t + e;
    while (*p) {
        int c = u8_dec(&p);
        if (is_zh(c) || is_ascii_alpha(c)) return !is_zh(c);
    }
    return 0;
}

static int clause_en(const char *t, size_t s, size_t e) {
    const char *p = t;
    const char *a = t;
    while ((size_t)(p - t) < s) {
        const char *q = p;
        int c = u8_dec(&q);
        if (c == 0x3002 || c == 0xFF01 || c == 0xFF1F || c == '!' || c == '?' || c == '\n') a = q;
        p = q;
    }
    p = a;
    while (*p) {
        const char *q = p;
        int c = u8_dec(&q);
        if ((size_t)(p - t) >= e && (c == 0x3002 || c == 0xFF01 || c == 0xFF1F || c == '!' || c == '?' || c == '\n')) break;
        if (is_zh(c)) return 0;
        p = q;
    }
    return 1;
}

static int is_zh_measure_after(int cp) {
    static const int M[] = {
        0x500B, 0x4F4D, 0x6B21, 0x5929, 0x9EDE, 0x5F35, 0x53F0, 0x672C, 0x4EF6,
        0x5143, 0x584A, 0x767E, 0x5343, 0x842C, 0x5104, 0x689D, 0x652F, 0x676F, 0x4EFD
    }; /* 個位次天點張台本件元塊百千萬億條支杯份 */
    for (size_t i = 0; i < sizeof(M) / sizeof(M[0]); i++) if (cp == M[i]) return 1;
    return 0;
}

static int is_zh_big_after(int cp) {
    static const int M[] = {
        0x5143, 0x584A, 0x4EBA, 0x500B, 0x6B21, 0x842C, 0x5104, 0x4EF6, 0x4F4D, 0x540D
    }; /* 元塊人個次萬億件位名 */
    for (size_t i = 0; i < sizeof(M) / sizeof(M[0]); i++) if (cp == M[i]) return 1;
    return 0;
}

/* ============================================================================
 * Text Normalizer (matching v3/g2p/text_norm.py)
 * ============================================================================ */
static char *nfkc_basic(const char *s) {
    sbuf_t b; sb_init(&b);
    const char *p = s;
    while (*p) {
        int c = u8_dec(&p);
        if (c == 0x2103) { sb_puts(&b, "°C"); continue; }      /* ℃ */
        if (c == 0x2109) { sb_puts(&b, "°F"); continue; }      /* ℉ */
        if (c == 0x3000) { sb_putc(&b, ' '); continue; }
        if (c >= 0xFF01 && c <= 0xFF5E) {
            /* Keep fullwidth CJK punct that _PUNCT_MAP handles, or fold ASCII!
             * Note Python NFKC folds FF01..FF5E to ASCII (e.g. ，->, ？->? ！->! ：->: ；->; （->( ）->) ) */
            sb_putc(&b, (char)(c - 0xFEE0));
            continue;
        }
        sb_putcp(&b, c);
    }
    return b.buf;
}

static int match_digits_with_commas(const char *p, char *digits_out, int *raw_len, const char **frac_out, int *frac_len) {
    const char *q = p;
    if (!is_ascii_digit(*q)) return 0;
    int dn = 0;
    while (is_ascii_digit(*q) || (*q == ',' && is_ascii_digit(q[1]))) {
        if (*q != ',' && dn < 31) digits_out[dn++] = *q;
        q++;
    }
    digits_out[dn] = 0;
    *frac_out = NULL; *frac_len = 0;
    if (*q == '.' && is_ascii_digit(q[1])) {
        q++;
        *frac_out = q;
        while (is_ascii_digit(*q)) { (*frac_len)++; q++; }
    }
    *raw_len = (int)(q - p);
    return dn > 0;
}

static char *normalize_segment(const char *in_text) {
    char *t = nfkc_basic(in_text);
    size_t len = strlen(t);
    sbuf_t b; sb_init(&b);

    for (size_t i = 0; i < len; ) {
        const char *p = t + i;

        /* 1. Email: [A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,} */
        if (is_ascii_alnum(*p)) {
            const char *q = p;
            while (is_ascii_alnum(*q) || *q == '.' || *q == '_' || *q == '%' || *q == '+' || *q == '-') q++;
            if (*q == '@' && q > p) {
                const char *at = q++;
                const char *dom = q;
                while (is_ascii_alnum(*q) || *q == '-' || *q == '.') q++;
                const char *dot = NULL;
                for (const char *r = q - 1; r > dom; r--) if (*r == '.') { dot = r; break; }
                int tld_ok = 0;
                if (dot && (q - dot - 1) >= 2) {
                    tld_ok = 1;
                    for (const char *r = dot + 1; r < q; r++) if (!is_ascii_alpha(*r)) tld_ok = 0;
                }
                if (tld_ok && at > p) {
                    sb_putc(&b, ' ');
                    for (const char *r = p; r < q; r++) {
                        if (*r == '@') sb_puts(&b, " at ");
                        else if (*r == '.') sb_puts(&b, " dot ");
                        else if (*r == '_') sb_puts(&b, " underscore ");
                        else if (*r == '-') sb_puts(&b, " dash ");
                        else if (is_ascii_digit(*r)) { sb_putc(&b, ' '); sb_puts(&b, EN_ONES[*r - '0']); sb_putc(&b, ' '); }
                        else sb_putc(&b, *r);
                    }
                    sb_putc(&b, ' ');
                    i = (size_t)(q - t);
                    continue;
                }
            }
        }

        /* 2. ISO date: YYYY-MM-DD or YYYY/MM/DD */
        if (is_ascii_digit(p[0]) && is_ascii_digit(p[1]) && is_ascii_digit(p[2]) && is_ascii_digit(p[3]) &&
            (p[4] == '-' || p[4] == '/') && is_ascii_digit(p[5]) &&
            (i == 0 || (!is_ascii_digit(t[i - 1]) && t[i - 1] != '.'))) {
            char sep = p[4];
            const char *q = p + 5;
            int mo = 0, ml = 0;
            while (is_ascii_digit(*q) && ml < 2) { mo = mo * 10 + (*q++ - '0'); ml++; }
            if (*q == sep && is_ascii_digit(q[1])) {
                q++;
                int d = 0, dl = 0;
                while (is_ascii_digit(*q) && dl < 2) { d = d * 10 + (*q++ - '0'); dl++; }
                if (!is_ascii_digit(*q) && !(*q == '.' && is_ascii_digit(q[1])) && mo >= 1 && mo <= 12 && d >= 1 && d <= 31) {
                    char ybuf[5] = {p[0], p[1], p[2], p[3], 0};
                    if (clause_en(t, i, (size_t)(q - t))) {
                        sb_putc(&b, ' '); sb_puts(&b, EN_MONTHS[mo - 1]); sb_putc(&b, ' ');
                        emit_en_ordinal(&b, d); sb_putc(&b, ' ');
                        emit_en_year(&b, atoi(ybuf)); sb_putc(&b, ' ');
                    } else {
                        sb_putc(&b, ' '); emit_digits(&b, ybuf, 4, 0); sb_puts(&b, "年");
                        emit_zh_int(&b, mo); sb_puts(&b, "月");
                        emit_zh_int(&b, d); sb_puts(&b, "日 ");
                    }
                    i = (size_t)(q - t);
                    continue;
                }
            }
        }

        /* 3. Time: H:MM(:SS)?\s*(AM|PM|A.M.|P.M.)? */
        if (is_ascii_digit(*p) && (i == 0 || (!is_ascii_digit(t[i - 1]) && t[i - 1] != '.' && t[i - 1] != ':'))) {
            const char *q = p;
            int h = 0, hl = 0;
            while (is_ascii_digit(*q) && hl < 2) { h = h * 10 + (*q++ - '0'); hl++; }
            if (*q == ':' && is_ascii_digit(q[1]) && is_ascii_digit(q[2]) && !is_ascii_digit(q[3])) {
                int mi = (q[1] - '0') * 10 + (q[2] - '0');
                q += 3;
                if (*q == ':' && is_ascii_digit(q[1]) && is_ascii_digit(q[2])) q += 3;
                if (*q != ':' && !is_ascii_digit(*q) && h <= 24 && mi <= 59) {
                    const char *q2 = q;
                    while (*q2 == ' ') q2++;
                    int ap = 0; /* 1=am, 2=pm */
                    if ((q2[0] == 'A' || q2[0] == 'a') && (q2[1] == 'M' || q2[1] == 'm') && !is_ascii_alnum(q2[2])) {
                        ap = 1; q = q2 + 2;
                    } else if ((q2[0] == 'P' || q2[0] == 'p') && (q2[1] == 'M' || q2[1] == 'm') && !is_ascii_alnum(q2[2])) {
                        ap = 2; q = q2 + 2;
                    } else if ((q2[0] == 'A' || q2[0] == 'a') && q2[1] == '.' && (q2[2] == 'M' || q2[2] == 'm') && q2[3] == '.') {
                        ap = 1; q = q2 + 4;
                    } else if ((q2[0] == 'P' || q2[0] == 'p') && q2[1] == '.' && (q2[2] == 'M' || q2[2] == 'm') && q2[3] == '.') {
                        ap = 2; q = q2 + 4;
                    }
                    if (clause_en(t, i, (size_t)(q - t))) {
                        sb_putc(&b, ' '); emit_en_int(&b, h);
                        if (mi > 0) {
                            if (mi < 10) { sb_puts(&b, " oh "); emit_en_int(&b, mi); }
                            else { sb_putc(&b, ' '); emit_en_int(&b, mi); }
                        }
                        if (ap == 1) sb_puts(&b, " a m");
                        else if (ap == 2) sb_puts(&b, " p m");
                        else if (mi == 0) sb_puts(&b, " o'clock");
                        sb_putc(&b, ' ');
                    } else {
                        sb_putc(&b, ' ');
                        if (ap == 1) sb_puts(&b, "上午");
                        else if (ap == 2) sb_puts(&b, "下午");
                        if (h == 2) sb_puts(&b, "兩"); else emit_zh_int(&b, h);
                        sb_puts(&b, "點");
                        if (mi == 30) sb_puts(&b, "半");
                        else if (mi > 0) {
                            if (mi < 10) sb_puts(&b, "零");
                            emit_zh_int(&b, mi);
                            sb_puts(&b, "分");
                        }
                        sb_putc(&b, ' ');
                    }
                    i = (size_t)(q - t);
                    continue;
                }
            }
        }

        /* 4. Zh date: (民國)?\s*\d{2,4}\s*年(?!代)(\s*\d{1,2}\s*月)?(\s*\d{1,2}\s*[日號])? */
        {
            const char *q = p;
            int has_era = 0;
            if (strncmp(q, "民國", 6) == 0) { has_era = 1; q += 6; while (*q == ' ') q++; }
            if ((has_era || (i == 0 || !is_ascii_digit(t[i - 1]))) && is_ascii_digit(*q)) {
                const char *ys = q;
                while (is_ascii_digit(*q)) q++;
                int yl = (int)(q - ys);
                if (yl >= 2 && yl <= 4) {
                    while (*q == ' ') q++;
                    if (strncmp(q, "年", 3) == 0 && strncmp(q + 3, "代", 3) != 0) {
                        q += 3;
                        if (has_era) sb_puts(&b, "民國");
                        char ybuf[8] = {0}; memcpy(ybuf, ys, (size_t)yl);
                        if (has_era || yl < 4) emit_zh_int(&b, atoi(ybuf));
                        else emit_digits(&b, ybuf, yl, 0);
                        sb_puts(&b, "年");
                        /* Optional month */
                        const char *q2 = q;
                        while (*q2 == ' ') q2++;
                        if (is_ascii_digit(*q2)) {
                            const char *ms = q2;
                            while (is_ascii_digit(*q2)) q2++;
                            int ml = (int)(q2 - ms);
                            while (*q2 == ' ') q2++;
                            if (ml >= 1 && ml <= 2 && strncmp(q2, "月", 3) == 0) {
                                char mbuf[4] = {0}; memcpy(mbuf, ms, (size_t)ml);
                                emit_zh_int(&b, atoi(mbuf)); sb_puts(&b, "月");
                                q = q2 + 3;
                            }
                        }
                        /* Optional day */
                        q2 = q;
                        while (*q2 == ' ') q2++;
                        if (is_ascii_digit(*q2)) {
                            const char *ds = q2;
                            while (is_ascii_digit(*q2)) q2++;
                            int dl = (int)(q2 - ds);
                            while (*q2 == ' ') q2++;
                            if (dl >= 1 && dl <= 2 && (strncmp(q2, "日", 3) == 0 || strncmp(q2, "號", 3) == 0)) {
                                char dbuf[4] = {0}; memcpy(dbuf, ds, (size_t)dl);
                                emit_zh_int(&b, atoi(dbuf));
                                sb_puts_n(&b, q2, 3);
                                q = q2 + 3;
                            }
                        }
                        i = (size_t)(q - t);
                        continue;
                    }
                }
            }
        }

        /* 5. English Month Day[, Year] */
        if (is_ascii_upper(*p) && (i == 0 || !is_ascii_alpha(t[i - 1]))) {
            int matched = 0;
            for (int m = 0; m < 12; m++) {
                size_t ml = strlen(EN_MONTHS[m]);
                if (strncmp(p, EN_MONTHS[m], ml) == 0 && p[ml] == ' ') {
                    const char *q = p + ml;
                    while (*q == ' ') q++;
                    if (is_ascii_digit(*q)) {
                        int d = 0, dl = 0;
                        while (is_ascii_digit(*q) && dl < 2) { d = d * 10 + (*q++ - '0'); dl++; }
                        if (!is_ascii_digit(*q)) {
                            if ((q[0] == 's' && q[1] == 't') || (q[0] == 'n' && q[1] == 'd') ||
                                (q[0] == 'r' && q[1] == 'd') || (q[0] == 't' && q[1] == 'h')) q += 2;
                            if (!is_ascii_alnum(*q)) {
                                sb_puts(&b, EN_MONTHS[m]); sb_putc(&b, ' ');
                                emit_en_ordinal(&b, d);
                                const char *q2 = q;
                                if (*q2 == ',') q2++;
                                while (*q2 == ' ') q2++;
                                if (is_ascii_digit(q2[0]) && is_ascii_digit(q2[1]) &&
                                    is_ascii_digit(q2[2]) && is_ascii_digit(q2[3]) && !is_ascii_alnum(q2[4])) {
                                    char ybuf[5] = {q2[0], q2[1], q2[2], q2[3], 0};
                                    sb_putc(&b, ' '); emit_en_year(&b, atoi(ybuf));
                                    q = q2 + 4;
                                }
                                i = (size_t)(q - t);
                                matched = 1;
                                break;
                            }
                        }
                    }
                }
            }
            if (matched) continue;
        }

        /* 6. Temperature: (攝氏)?\s*(-|零下)?\d+(\.\d+)?\s*(°\s*[CF]|°|度C) */
        {
            const char *q = p;
            if (strncmp(q, "攝氏", 6) == 0) { q += 6; while (*q == ' ') q++; }
            int neg = 0;
            if (*q == '-') { neg = 1; q++; }
            else if (strncmp(q, "零下", 6) == 0) { neg = 1; q += 6; }
            if (is_ascii_digit(*q)) {
                const char *ns = q;
                while (is_ascii_digit(*q)) q++;
                int nl = (int)(q - ns);
                const char *fs = NULL; int fl = 0;
                if (*q == '.' && is_ascii_digit(q[1])) { q++; fs = q; while (is_ascii_digit(*q)) { fl++; q++; } }
                while (*q == ' ') q++;
                int is_temp = 0, is_f = 0;
                if (strncmp(q, "°", 2) == 0) {
                    q += 2;
                    while (*q == ' ') q++;
                    if (*q == 'C') { is_temp = 1; q++; }
                    else if (*q == 'F') { is_temp = 1; is_f = 1; q++; }
                    else is_temp = 1;
                } else if (strncmp(q, "度C", 4) == 0) {
                    is_temp = 1; q += 4;
                }
                if (is_temp) {
                    char nbuf[32] = {0}; memcpy(nbuf, ns, nl < 31 ? (size_t)nl : 31);
                    if (clause_en(t, i, (size_t)(q - t))) {
                        sb_putc(&b, ' ');
                        if (neg) sb_puts(&b, "minus ");
                        emit_number_words(&b, nbuf, fs, fl, 1);
                        sb_puts(&b, is_f ? " degrees Fahrenheit " : " degrees Celsius ");
                    } else {
                        sb_putc(&b, ' ');
                        sb_puts(&b, is_f ? "華氏" : "攝氏");
                        if (neg) sb_puts(&b, "零下");
                        emit_number_words(&b, nbuf, fs, fl, 0);
                        sb_puts(&b, "度 ");
                    }
                    i = (size_t)(q - t);
                    continue;
                }
            }
        }

        /* 7. Money: (NT$|US$|NTD|USD|$)\s*\d[\d,]*(\.\d+)? */
        {
            const char *q = p;
            int cur = 0; /* 1=NT$, 2=US$, 3=$ */
            if (strncasecmp(q, "NT$", 3) == 0 || strncasecmp(q, "NTD", 3) == 0) { cur = 1; q += 3; }
            else if (strncasecmp(q, "US$", 3) == 0 || strncasecmp(q, "USD", 3) == 0) { cur = 2; q += 3; }
            else if (*q == '$') { cur = 3; q += 1; }
            if (cur) {
                while (*q == ' ') q++;
                char nbuf[32]; int rlen = 0, fl = 0; const char *fs = NULL;
                if (match_digits_with_commas(q, nbuf, &rlen, &fs, &fl)) {
                    q += rlen;
                    while (*q == ',') q++; /* match Python text_norm.py r"\d[\d,]*" greedy comma */
                    if (clause_en(t, i, (size_t)(q - t))) {
                        sb_putc(&b, ' ');
                        emit_en_int(&b, strtoll(nbuf, NULL, 10));
                        sb_putc(&b, ' ');
                        sb_puts(&b, cur == 1 ? "New Taiwan dollar" : "dollar");
                        if (strcmp(nbuf, "1") != 0) sb_putc(&b, 's');
                        if (fs && fl > 0) {
                            char cb[3] = {fs[0], fl > 1 ? fs[1] : '0', 0};
                            int cents = atoi(cb);
                            sb_puts(&b, " and ");
                            emit_en_int(&b, cents);
                            sb_puts(&b, cents == 1 ? " cent" : " cents");
                        }
                        sb_putc(&b, ' ');
                    } else {
                        sb_putc(&b, ' ');
                        if (cur == 1) sb_puts(&b, "新台幣");
                        else if (cur == 2) sb_puts(&b, "美金");
                        emit_number_words(&b, nbuf, fs, fl, 0);
                        if (strncmp(q, "元", 3) != 0 && strncmp(q, "塊", 3) != 0) sb_puts(&b, "元");
                        sb_putc(&b, ' ');
                    }
                    i = (size_t)(q - t);
                    continue;
                }
            }
        }

        /* 8. Percent: \d[\d,]*(\.\d+)?\s*% */
        if (is_ascii_digit(*p) && (i == 0 || (!is_ascii_digit(t[i - 1]) && t[i - 1] != '.'))) {
            char nbuf[32]; int rlen = 0, fl = 0; const char *fs = NULL;
            if (match_digits_with_commas(p, nbuf, &rlen, &fs, &fl)) {
                const char *q = p + rlen;
                while (*q == ' ') q++;
                if (*q == '%') {
                    q++;
                    int en = en_ctx(t, i, (size_t)(q - t));
                    sb_putc(&b, ' ');
                    if (en) { emit_number_words(&b, nbuf, fs, fl, 1); sb_puts(&b, " percent "); }
                    else { sb_puts(&b, "百分之"); emit_number_words(&b, nbuf, fs, fl, 0); sb_putc(&b, ' '); }
                    i = (size_t)(q - t);
                    continue;
                }
            }
        }

        /* 9. Phone number: +?(?\d{2,4})?([-\s]\d{2,4}){1,4} with >= 7 digits */
        if ((is_ascii_digit(*p) || *p == '+' || *p == '(') && (i == 0 || !is_ascii_alnum(t[i - 1]))) {
            const char *q = p;
            if (*q == '+') q++;
            if (*q == '(') q++;
            int g0 = 0;
            while (is_ascii_digit(*q) && g0 < 4) { q++; g0++; }
            if (*q == ')') q++;
            if (g0 >= 2 && g0 <= 4 && (*q == '-' || *q == ' ')) {
                int groups = 0, total_d = g0;
                const char *gstarts[5] = {p}, *gends[5] = {q};
                int ng = 1;
                while (groups < 4 && (*q == '-' || *q == ' ') && is_ascii_digit(q[1])) {
                    const char *sep_pos = q;
                    q++;
                    const char *gs = q;
                    int gd = 0;
                    while (is_ascii_digit(*q) && gd < 4) { q++; gd++; }
                    if (gd < 2 || gd > 4) { q = sep_pos; break; }
                    gstarts[ng] = gs; gends[ng] = q; ng++;
                    total_d += gd;
                    groups++;
                }
                if (groups >= 1 && total_d >= 7 && !is_ascii_alnum(*q)) {
                    int en = clause_en(t, i, (size_t)(q - t));
                    sb_putc(&b, ' ');
                    for (int gi = 0; gi < ng; gi++) {
                        if (gi > 0) sb_puts(&b, en ? ", " : ",");
                        /* emit only digits in this group */
                        int first_d = 1;
                        for (const char *r = gstarts[gi]; r < gends[gi]; r++) {
                            if (!is_ascii_digit(*r)) continue;
                            if (en && !first_d) sb_putc(&b, ' ');
                            sb_puts(&b, en ? EN_ONES[*r - '0'] : ZH_DIGITS[*r - '0']);
                            first_d = 0;
                        }
                    }
                    sb_putc(&b, ' ');
                    i = (size_t)(q - t);
                    continue;
                }
            }
        }

        /* 10. Extension: (分機|內線|ext.|ext|extension)\s*#?\s*(\d{2,6}) */
        {
            const char *q = p;
            int plen = 0;
            if (strncmp(q, "分機", 6) == 0) plen = 6;
            else if (strncmp(q, "內線", 6) == 0) plen = 6;
            else if (strncasecmp(q, "extension", 9) == 0 && !is_ascii_alpha(q[9])) plen = 9;
            else if (strncasecmp(q, "ext.", 4) == 0) plen = 4;
            else if (strncasecmp(q, "ext", 3) == 0 && !is_ascii_alpha(q[3])) plen = 3;
            if (plen > 0) {
                q += plen;
                while (*q == ' ') q++;
                if (*q == '#') { q++; while (*q == ' ') q++; }
                const char *ds = q;
                while (is_ascii_digit(*q)) q++;
                int dl = (int)(q - ds);
                if (dl >= 2 && dl <= 6) {
                    int en = clause_en(t, i, (size_t)(q - t));
                    sb_puts_n(&b, p, (size_t)plen);
                    sb_putc(&b, ' ');
                    emit_digits(&b, ds, dl, en);
                    sb_putc(&b, ' ');
                    i = (size_t)(q - t);
                    continue;
                }
            }
        }

        /* 11. Alphanumeric serial: [A-Z0-9]{2,}(-[A-Z0-9]+)* containing both A-Z and 0-9 */
        if ((is_ascii_upper(*p) || is_ascii_digit(*p)) && (i == 0 || !is_ascii_alnum(t[i - 1]))) {
            const char *q = p;
            int has_u = 0, has_d = 0;
            while (is_ascii_upper(*q) || is_ascii_digit(*q) || (*q == '-' && (is_ascii_upper(q[1]) || is_ascii_digit(q[1])))) {
                if (is_ascii_upper(*q)) has_u = 1;
                if (is_ascii_digit(*q)) has_d = 1;
                q++;
            }
            if (has_u && has_d && (q - p) >= 2 && !is_ascii_alnum(*q)) {
                sb_putc(&b, ' ');
                int first = 1;
                for (const char *r = p; r < q; r++) {
                    if (!is_ascii_alnum(*r)) continue;
                    if (!first) sb_putc(&b, ' ');
                    if (is_ascii_digit(*r)) sb_puts(&b, EN_ONES[*r - '0']);
                    else sb_putc(&b, *r);
                    first = 0;
                }
                sb_putc(&b, ' ');
                i = (size_t)(q - t);
                continue;
            }
        }

        /* 12. Plain number */
        if (is_ascii_digit(*p) && (i == 0 || (!is_ascii_digit(t[i - 1]) && t[i - 1] != '.'))) {
            char nbuf[32]; int rlen = 0, fl = 0; const char *fs = NULL;
            if (match_digits_with_commas(p, nbuf, &rlen, &fs, &fl)) {
                const char *q = p + rlen;
                int has_comma = (memchr(p, ',', (size_t)(q - p)) != NULL);
                int en = en_ctx(t, i, (size_t)(q - t));
                const char *after_p = q;
                while (*after_p == ' ') after_p++;
                int after_cp = *after_p ? u8_dec(&after_p) : 0;
                size_t nl = strlen(nbuf);
                if ((nl > 1 && nbuf[0] == '0') || (nl >= 5 && !has_comma && fl == 0 && !is_zh_big_after(after_cp))) {
                    sb_putc(&b, ' ');
                    emit_digits(&b, nbuf, (int)nl, en);
                    if (fl > 0 && en) { sb_puts(&b, " point "); emit_digits(&b, fs, fl, 1); }
                    sb_putc(&b, ' ');
                } else if (en) {
                    sb_putc(&b, ' ');
                    emit_number_words(&b, nbuf, fs, fl, 1);
                    sb_putc(&b, ' ');
                } else if (nl == 4 && after_cp == 0x5E74 /* 年 */) {
                    emit_digits(&b, nbuf, 4, 0);
                } else if (strcmp(nbuf, "2") == 0 && fl == 0 && is_zh_measure_after(after_cp)) {
                    sb_puts(&b, "兩");
                } else {
                    emit_number_words(&b, nbuf, fs, fl, 0);
                }
                i = (size_t)(q - t);
                continue;
            }
        }

        /* 13. Symbols &, +, = and punctuation map */
        if (*p == '&') { sb_puts(&b, " and "); i++; continue; }
        if (*p == '+') { sb_puts(&b, " plus "); i++; continue; }
        if (*p == '=') { sb_puts(&b, " equals "); i++; continue; }

        const char *next_p = p;
        int c = u8_dec(&next_p);
        if (c == 0x3002) sb_putc(&b, '.');
        else if (c == 0x3001 || c == 0xFF1B || c == 0xFF1A || c == 0xFF08 || c == 0xFF09 ||
                 c == 0x3010 || c == 0x3011 || c == ';' || c == ':') sb_putc(&b, ',');
        else if (c == 0x300C || c == 0x300D || c == 0x300E || c == 0x300F ||
                 c == 0x300A || c == 0x300B || c == 0x3008 || c == 0x3009 ||
                 c == 0x201C || c == 0x201D) sb_putc(&b, ' ');
        else if (c == 0x2018 || c == 0x2019) sb_putc(&b, '\'');
        else if (c == 0x2014 || c == 0x2013) sb_putc(&b, '-');
        else if (c == 0xFF5E) sb_puts(&b, "到");
        else sb_putcp(&b, c);
        i = (size_t)(next_p - t);
    }

    free(t);

    /* Collapse spaces and strip spaces next to CJK or before punctuation */
    sbuf_t out; sb_init(&out);
    int cps[MAX_TEXT_CP], ncp = 0;
    const char *p = b.buf;
    int prev_sp = 0;
    while (*p && ncp < MAX_TEXT_CP - 1) {
        int c = u8_dec(&p);
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            if (!prev_sp && ncp > 0) { cps[ncp++] = ' '; prev_sp = 1; }
        } else {
            cps[ncp++] = c; prev_sp = 0;
        }
    }
    while (ncp > 0 && cps[ncp - 1] == ' ') ncp--;
    for (int k = 0; k < ncp; k++) {
        if (cps[k] == ' ') {
            int L = k > 0 ? cps[k - 1] : 0;
            int R = k + 1 < ncp ? cps[k + 1] : 0;
            int L_zp = is_zh(L) || L == ',' || L == '.' || L == '?' || L == '!';
            int R_zp = is_zh(R) || R == ',' || R == '.' || R == '?' || R == '!';
            if ((L_zp && R_zp) || (is_zh(L) && !is_ascii_alpha(R) && R != '[') ||
                (!is_ascii_alpha(L) && L != ']' && is_zh(R)) ||
                (R == ',' || R == '.' || R == '?' || R == '!')) {
                continue;
            }
        }
        sb_putcp(&out, cps[k]);
    }
    free(b.buf);
    return out.buf;
}

/* ============================================================================
 * Frontend helpers (lock, sandhi, english, phone emission)
 * ============================================================================ */
static int sym_id(const ptts_g2p_ctx_t *g, const char *s) {
    for (int i = 0; i < g->nsym; i++) if (g->sym[i] && strcmp(g->sym[i], s) == 0) return i;
    return -1;
}

static void add_phone(const ptts_g2p_ctx_t *g, ptts_phones_t *out, const char *sym, int tone, int raw_lang) {
    int id = sym_id(g, sym);
    if (id < 0 || out->n >= PTTS_MAX_PHONES) return;
    out->id[out->n] = id;
    out->tone[out->n] = tone;
    out->raw_lang[out->n] = raw_lang;
    out->lang[out->n] = (raw_lang == 1) ? 1 : 0; /* phone_enc.onnx expects 0=zh/punct, 1=en */
    out->n++;
}

static void add_zh_syllable(const ptts_g2p_ctx_t *g, ptts_phones_t *out, const char *syl) {
    size_t len = strlen(syl);
    if (len < 2) return;
    int tone = syl[len - 1] - '0';
    if (tone < 1 || tone > 5) tone = 5;
    char units[8][8];
    int k = 0;
    const char *p = syl, *end = syl + len - 1;
    while (p < end && k < 7) {
        const char *q = p;
        int c = u8_dec(&q);
        if (is_zhuyin(c)) {
            memcpy(units[k], p, (size_t)(q - p));
            units[k][q - p] = 0;
            k++;
        }
        p = q;
    }
    for (int i = 0; i < k; i++) add_phone(g, out, units[i], tone, 0);
    if (k == 1) {
        static const char *ER[7] = {"ㄓ","ㄔ","ㄕ","ㄖ","ㄗ","ㄘ","ㄙ"};
        for (int i = 0; i < 7; i++) if (strcmp(units[0], ER[i]) == 0) { add_phone(g, out, "ㄭ", tone, 0); break; }
    }
}

static void add_arpabet(const ptts_g2p_ctx_t *g, ptts_phones_t *out, const char *arp) {
    char buf[512];
    snprintf(buf, sizeof buf, "%s", arp);
    char *save = NULL;
    for (char *tok = strtok_r(buf, " ", &save); tok; tok = strtok_r(NULL, " ", &save)) {
        size_t l = strlen(tok);
        int stress = 0;
        if (l > 0 && is_ascii_digit(tok[l - 1])) { stress = tok[l - 1] - '0'; tok[l - 1] = 0; }
        add_phone(g, out, tok, stress, 1);
    }
}

static const char *LETTER_ARP[26] = {
    "EY1", "B IY1", "S IY1", "D IY1", "IY1", "EH1 F", "JH IY1", "EY1 CH", "AY1", "JH EY1", "K EY1", "EH1 L",
    "EH1 M", "EH1 N", "OW1", "P IY1", "K Y UW1", "AA1 R", "EH1 S", "T IY1", "Y UW1", "V IY1",
    "D AH1 B AH0 L Y UW0", "EH1 K S", "W AY1", "Z IY1"
};

static void lock_table(const word_kv_t *tbl, int ntbl, int max_chars, const int *cps, int n, const char **fixed) {
    int best_len[MAX_TEXT_CP];
    const char *best_r[MAX_TEXT_CP];
    memset(best_len, 0, (size_t)n * sizeof(int));
    memset(best_r, 0, (size_t)n * sizeof(const char *));
    char wbuf[MAX_WORD_L * 4 + 4];

    for (int i = 0; i < n; i++) {
        int lim = max_chars;
        if (n - i < lim) lim = n - i;
        for (int wl = lim; wl >= 1; wl--) {
            char *wp = wbuf;
            for (int j = 0; j < wl; j++) wp += u8_enc(cps[i + j], wp);
            *wp = 0;
            const word_entry_t *e = find_word(tbl, ntbl, wbuf);
            if (!e) continue;
            for (int k = 0; k < e->n_off; k++) {
                int pos = i + e->off[k];
                if (pos < 0 || pos >= n) continue;
                if (best_len[pos] == 0 || wl > best_len[pos]) {
                    best_len[pos] = wl;
                    best_r[pos] = e->reading[k];
                } else if (wl == best_len[pos] && best_r[pos] && strcmp(best_r[pos], e->reading[k]) != 0) {
                    best_r[pos] = NULL;
                }
            }
        }
    }
    for (int i = 0; i < n; i++) if (best_r[i]) fixed[i] = best_r[i];
}

static int is_numeral_cp(int c) {
    static const int NUMS[] = {
        0x96F6,0x4E00,0x4E8C,0x4E09,0x56DB,0x4E94,0x516D,0x4E03,0x516B,0x4E5D,
        0x5341,0x767E,0x5343,0x842C,0x5104,0x5169,
        '0','1','2','3','4','5','6','7','8','9'
    };
    for (size_t i = 0; i < sizeof(NUMS) / sizeof(NUMS[0]); i++) if (c == NUMS[i]) return 1;
    return 0;
}

static int is_yi_prev_keep(int c) {
    if (is_numeral_cp(c)) return 1;
    static const int P[] = {0x7B2C, 0x552F, 0x4E4B, 0x7D71, 0x671F, 0x9031, 0x62DC, 0x521D}; /* 第唯之統期週拜初 */
    for (size_t i = 0; i < sizeof(P) / sizeof(P[0]); i++) if (c == P[i]) return 1;
    return 0;
}

int ptts_g2p_run(
    ptts_g2p_ctx_t *g,
    const char *utf8_text,
    ptts_poly_fn poly_fn,
    ptts_oov_fn oov_fn,
    void *fn_ctx,
    ptts_phones_t *out
) {
    memset(out, 0, sizeof *out);
    char *norm = normalize_segment(utf8_text);

    /* Decode UTF-8 -> codepoints + s2tw */
    int cps[MAX_TEXT_CP] = {0}, n = 0;
    const char *p = norm;
    while (*p && n < MAX_TEXT_CP - 1) {
        int c = u8_dec(&p);
        if (c >= 0 && c < MAX_CP && g->s2tw[c]) c = g->s2tw[c];
        cps[n++] = c;
    }

    const char *fixed[MAX_TEXT_CP];
    const char *ufixed[MAX_TEXT_CP];
    const char *reading[MAX_TEXT_CP];
    memset(fixed, 0, (size_t)n * sizeof(const char *));
    memset(ufixed, 0, (size_t)n * sizeof(const char *));
    memset(reading, 0, (size_t)n * sizeof(const char *));

    lock_table(g->words, g->nwords, g->max_word_chars, cps, n, fixed);
    for (int i = 0; i < n; i++) {
        if (!fixed[i] && cps[i] < MAX_CP && g->conj_reading[cps[i]]) fixed[i] = g->conj_reading[cps[i]];
    }
    lock_table(g->user_words, g->nuser_words, g->max_uword_chars, cps, n, ufixed);
    for (int i = 0; i < n; i++) if (ufixed[i]) fixed[i] = ufixed[i];

    int todo[MAX_TEXT_CP], ntodo = 0;
    for (int i = 0; i < n; i++) {
        if (fixed[i]) reading[i] = fixed[i];
        else if (cps[i] < MAX_CP && g->default_reading[cps[i]]) reading[i] = g->default_reading[cps[i]];
        if (cps[i] < MAX_CP && (g->default_reading[cps[i]] || fixed[i])) out->cjk++;
        if (!fixed[i] && cps[i] < MAX_CP && g->poly[cps[i]].ncand > 1) todo[ntodo++] = i;
    }
    out->poly = ntodo;

    if (ntodo > 0 && poly_fn) {
        int64_t ids[MAX_TEXT_CP];
        for (int i = 0; i < n; i++) {
            int cid = (cps[i] < MAX_CP && g->char_id[cps[i]] >= 2) ? g->char_id[cps[i]] : 1;
            ids[i] = cid;
        }
        float *logits = NULL;
        int nlab = 0;
        if (poly_fn(fn_ctx, ids, n, &logits, &nlab) == 0 && logits && nlab > 0) {
            for (int t = 0; t < ntodo; t++) {
                int idx = todo[t];
                poly_cands_t *pc = &g->poly[cps[idx]];
                int best = pc->cand[0];
                float best_v = logits[(size_t)idx * nlab + best];
                for (int k = 1; k < pc->ncand; k++) {
                    int c_id = pc->cand[k];
                    float v = logits[(size_t)idx * nlab + c_id];
                    if (v > best_v) { best_v = v; best = c_id; }
                }
                if (best >= 0 && best < g->nlabels && g->labels[best]) reading[idx] = g->labels[best];
            }
            free(logits);
        }
    }

    /* Tone sandhi for 一 (0x4E00) and 不 (0x4E0D) */
    for (int i = 0; i < n - 1; i++) {
        int c = cps[i];
        if ((c != 0x4E00 && c != 0x4E0D) || ufixed[i] || !reading[i] || !reading[i + 1]) continue;
        int nxt = cps[i + 1];
        size_t nl = strlen(reading[i + 1]);
        char tone = nl ? reading[i + 1][nl - 1] : '0';
        if (nxt == 0x500B /* 個 */) tone = '4';
        if (c == 0x4E0D && strcmp(reading[i], "ㄅㄨ4") == 0 && tone == '4') {
            reading[i] = "ㄅㄨ2";
        } else if (c == 0x4E00 && strcmp(reading[i], "ㄧ1") == 0 && (tone >= '1' && tone <= '4')) {
            if ((i > 0 && is_yi_prev_keep(cps[i - 1])) || is_numeral_cp(nxt) || nxt == 0x6708 /* 月 */ || nxt == 0x865F /* 號 */)
                continue;
            reading[i] = (tone == '4') ? "ㄧ2" : "ㄧ4";
        }
    }

    /* Tokenize and emit phones */
    for (int i = 0; i < n; ) {
        if (is_ascii_alpha(cps[i])) {
            int j = i + 1;
            while (j < n) {
                if (is_ascii_alpha(cps[j])) j++;
                else if (cps[j] == '\'' && j + 1 < n && is_ascii_alpha(cps[j + 1])) j++;
                else break;
            }
            int wlen = j - i;
            if (wlen > 60) wlen = 60;
            char orig[64], low[64];
            int all_upper = 1;
            for (int k = 0; k < wlen; k++) {
                orig[k] = (char)cps[i + k];
                low[k] = (char)tolower((unsigned char)orig[k]);
                if (!is_ascii_upper(orig[k])) all_upper = 0;
            }
            orig[wlen] = low[wlen] = 0;

            int article_a = (j + 1 < n && cps[j] == ' ' && is_ascii_lower(cps[j + 1]));
            const char *arp = find_str(g->user_en, g->nuser_en, low);
            if (arp) {
                add_arpabet(g, out, arp);
            } else if (wlen == 1 && all_upper && !(orig[0] == 'A' && article_a)) {
                add_arpabet(g, out, LETTER_ARP[orig[0] - 'A']);
            } else if (all_upper && wlen >= 2 && wlen <= 6) {
                for (int k = 0; k < wlen; k++) add_arpabet(g, out, LETTER_ARP[orig[k] - 'A']);
            } else if (wlen > 2 && orig[wlen - 1] == 's') {
                int pre_up = 1;
                for (int k = 0; k < wlen - 1; k++) if (!is_ascii_upper(orig[k])) pre_up = 0;
                if (pre_up) {
                    for (int k = 0; k < wlen - 1; k++) add_arpabet(g, out, LETTER_ARP[orig[k] - 'A']);
                    add_arpabet(g, out, "Z");
                    i = j;
                    continue;
                }
                goto lookup_cmu;
            } else {
            lookup_cmu:
                arp = find_str(g->cmu, g->ncmu, low);
                if (arp) {
                    add_arpabet(g, out, arp);
                } else {
                    out->oov++;
                    int64_t lids[64];
                    int nl = 0;
                    for (int k = 0; k < wlen; k++) {
                        unsigned char ch = (unsigned char)low[k];
                        if (ch < 128 && g->letter_id[ch] > 0) lids[nl++] = g->letter_id[ch];
                    }
                    int pred[128];
                    int np = (nl > 0 && oov_fn) ? oov_fn(fn_ctx, lids, nl, pred, 128) : 0;
                    if (np > 0) {
                        int prev = 0;
                        for (int k = 0; k < np; k++) {
                            int id = pred[k];
                            if (id > 0 && id != prev && id < g->noov_phones && g->oov_phones[id])
                                add_arpabet(g, out, g->oov_phones[id]);
                            prev = id;
                        }
                    } else {
                        for (int k = 0; k < wlen; k++) {
                            if (is_ascii_alpha(orig[k]))
                                add_arpabet(g, out, LETTER_ARP[toupper((unsigned char)orig[k]) - 'A']);
                        }
                    }
                }
            }
            i = j;
        } else if (reading[i]) {
            add_zh_syllable(g, out, reading[i]);
            i++;
        } else {
            int c = cps[i];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                int sp_id = sym_id(g, "SP");
                if (out->n > 0 && out->id[out->n - 1] != sp_id) add_phone(g, out, "SP", 0, 2);
            } else if (c == ',' || c == '.' || c == '?' || c == '!' || c == '-' || c == '\'') {
                char u[2] = {(char)c, 0};
                add_phone(g, out, u, 0, 2);
            } else if (c == 0x2026) {
                add_phone(g, out, "…", 0, 2);
            } else if (c != '"' && c != '(' && c != ')') {
                add_phone(g, out, "UNK", 0, 2);
            }
            i++;
        }
    }

    free(norm);
    return 0;
}

/* Clause-level streaming chunker matching v3/g2p/frontend.py:chunks() */
int ptts_chunk_text(const char *text, int chunked, float first_w, float later_w, ptts_chunk_t *out, int max_chunks) {
    int n = 0, inword = 0, depth = 0;
    float w = 0.0f;
    const char *start = text, *p = text;
    while (*p && n < max_chunks - 1) {
        const char *q = p;
        int c = u8_dec(&q);
        if (c == '[') depth++;
        else if (c == ']') { if (depth > 0) depth--; p = q; continue; }
        if (depth > 0) { p = q; continue; }

        int alpha = is_ascii_alpha(c);
        if (is_zh(c)) w += 1.0f;
        if (alpha && !inword) w += 1.5f;
        inword = alpha;

        int nxt = 0;
        if (*q) { const char *q2 = q; nxt = u8_dec(&q2); }
        int punct = (c == 0x3002 || c == 0xFF0C || c == 0xFF01 || c == 0xFF1F || c == 0xFF1B || c == 0x3001) ||
                    ((c == '.' || c == ',' || c == '?' || c == '!' || c == ';') && (!nxt || nxt == ' ' || is_zh(nxt)));
        int strong = (c == 0x3002 || c == 0xFF1F || c == 0xFF01 || c == '.' || c == '?' || c == '!');
        float want = n ? later_w : first_w;
        int hard = (w >= want * 1.6f) && !inword && (is_zh(c) || c == ' ') && nxt != '[';
        if (chunked && ((punct && (w >= want || (strong && w >= 4.0f))) || hard)) {
            out[n++] = (ptts_chunk_t){start, q, w};
            start = q; w = 0.0f; inword = 0;
        }
        p = q;
    }
    if (p > start) {
        if (w < 1.0f && n > 0) out[n - 1].e = p;
        else if (n < max_chunks) out[n++] = (ptts_chunk_t){start, p, w > 0 ? w : 1.0f};
    }
    return n;
}
