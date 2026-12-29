/* SPDX-License-Identifier: LicenseRef-Prime-Open-Source-1.0 */
/* Binary .pvoice v1 loader with IEEE CRC-32 verification and IEEE-754 fp16->fp32 conversion. */
#include "prime_tts_v3.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PVOICE_HEADER_SIZE 64
#define PVOICE_FLAG_FP32   1u

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t crc32_ieee(const uint8_t *data, size_t len) {
    static uint32_t tbl[256];
    static int init = 0;
    if (!init) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            tbl[i] = c;
        }
        init = 1;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) crc = tbl[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFu;
}

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            /* Subnormal */
            float f = ldexpf((float)mant, -24);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

int ptts_pvoice_load(const char *path, ptts_pvoice_t *out) {
    memset(out, 0, sizeof *out);
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "pvoice: cannot open %s\n", path);
        return -1;
    }
    uint8_t hdr[PVOICE_HEADER_SIZE];
    if (fread(hdr, 1, PVOICE_HEADER_SIZE, f) != PVOICE_HEADER_SIZE) {
        fprintf(stderr, "pvoice: truncated header in %s\n", path);
        fclose(f);
        return -1;
    }
    if (memcmp(hdr, "PVOICE01", 8) != 0) {
        fprintf(stderr, "pvoice: bad magic in %s\n", path);
        fclose(f);
        return -1;
    }
    uint32_t version        = read_u32_le(hdr + 8);
    uint32_t flags          = read_u32_le(hdr + 12);
    uint32_t n_layers       = read_u32_le(hdr + 16);
    uint32_t head_dim       = read_u32_le(hdr + 20);
    uint32_t pv_frames      = read_u32_le(hdr + 24);
    uint32_t sample_rate    = read_u32_le(hdr + 28);
    uint32_t precision_hint = read_u32_le(hdr + 32);
    uint32_t expected_crc   = read_u32_le(hdr + 36);

    if (version != 1 || n_layers != PTTS_N_LAYERS || head_dim != PTTS_HEAD_DIM || pv_frames > PTTS_PV_MAX) {
        fprintf(stderr, "pvoice: unsupported params v=%u L=%u D=%u PV=%u\n", version, n_layers, head_dim, pv_frames);
        fclose(f);
        return -1;
    }

    int is_fp32 = (flags & PVOICE_FLAG_FP32) != 0;
    size_t n_elem = (size_t)n_layers * 2 * pv_frames * head_dim;
    size_t payload_bytes = n_elem * (is_fp32 ? 4 : 2);

    uint8_t *raw = payload_bytes ? (uint8_t *)malloc(payload_bytes) : NULL;
    if (payload_bytes && (!raw || fread(raw, 1, payload_bytes, f) != payload_bytes)) {
        fprintf(stderr, "pvoice: truncated payload in %s\n", path);
        free(raw);
        fclose(f);
        return -1;
    }
    fclose(f);

    uint32_t actual_crc = crc32_ieee(raw, payload_bytes);
    if (actual_crc != expected_crc) {
        fprintf(stderr, "pvoice: CRC32 mismatch in %s (got 0x%08x, expected 0x%08x)\n",
                path, actual_crc, expected_crc);
        free(raw);
        return -1;
    }

    float *kv = n_elem ? (float *)malloc(n_elem * sizeof(float)) : NULL;
    if (n_elem && !kv) {
        free(raw);
        return -1;
    }
    if (is_fp32) {
        memcpy(kv, raw, payload_bytes);
    } else {
        for (size_t i = 0; i < n_elem; i++) {
            kv[i] = fp16_to_fp32(read_u16_le(raw + 2 * i));
        }
    }
    free(raw);

    out->n_layers = (int)n_layers;
    out->head_dim = (int)head_dim;
    out->pv_frames = (int)pv_frames;
    out->sample_rate = (int)sample_rate;
    out->precision_hint = (int)precision_hint;
    out->stored_fp32 = is_fp32;
    out->kv = kv;
    return 0;
}

void ptts_pvoice_free(ptts_pvoice_t *pv) {
    if (!pv) return;
    free(pv->kv);
    memset(pv, 0, sizeof *pv);
}
