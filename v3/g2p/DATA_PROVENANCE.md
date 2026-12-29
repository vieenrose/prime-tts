# prime-g2p-tw: data provenance

## Files shipped in `data/`

| File | Origin | License |
|---|---|---|
| `polyphones.src` | Hand-authored for this work (by an AI assistant under the owner's direction); no dictionary copied | Apache-2.0 |
| `lexicon_tw.tsv`, `tw_overrides.tsv` | Hand-authored; a few entries come from the project's own `data/tw_readings/word_overrides.tsv` | Apache-2.0 |
| `tw_chars.tsv` | Project's `data/tw_readings/char_overrides.tsv` (first rows) plus hand-authored Taiwan readings | Apache-2.0 |
| `chars.tsv` | Unicode Unihan `kMandarin` (second value = zh-Hant where two are given), converted to bopomofo; <https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip> | Unicode License v3 |
| `s2tw.tsv` | OpenCC `STCharacters.txt` + `TWVariants.txt`, character level only; <https://github.com/BYVoid/OpenCC> | Apache-2.0 |
| `cmudict.txt.gz` | `cmudict.dict` from <https://github.com/cmusphinx/cmudict> (first pronunciation of each word) | BSD-2-Clause |

The `cmudict` package on PyPI is GPL-3 and is **not** used; only the raw dictionary file of the upstream repository is.

## Training data

* **English OOV model**: `cmudict.dict` only. Split by CRC32 of the word stem: 90 % train, 5 % dev, 5 % test.
* **Polyphone model**: sentences generated for this work with `google/gemma-4-E4B-it` (Apache-2.0 weights) by
  `gen_data.py`, prompted with the phrases of `polyphones.src`. A label exists only where the reading is known by
  construction (the requested phrase or a fixed word of the hand-written tables); in v2 (`poly_train_v2.jsonl`),
  `relabel.py` uses `google/gemma-4-E4B-it` (Apache-2.0) to judge incidental polyphone positions and keeps labels
  with confidence ≥ 0.8 (weight 0.35; 236,140 / 250,828 kept, 19,832 changed from default). **No label comes from
  g2pW, pypinyin or any dictionary.**
* Sentences sharing any 8-Han-character span with an evaluation sentence were dropped.

## Sources examined and rejected

| Source | Reason |
|---|---|
| `pinyin-data`, `phrase-pinyin-data`, `pypinyin` dictionaries | Labelled MIT but incorporate CC-CEDICT (CC-BY-SA) and scraped dictionary sites |
| CC-CEDICT | CC-BY-SA |
| Taiwan MOE dictionaries | CC BY-ND 3.0 TW |
| CPP corpus, Wikipedia-derived corpora | CC-BY-SA |
| g2pW pseudo-labels / distillation | Would inherit the provenance of its training corpus |
| MFA Mandarin (Taiwan) dictionary | CC-BY-4.0, but upstream provenance unclear; not needed |

## Evaluation data

`v3/eval/tw_polyphones_300.src` and `eval_v3_60.src` were authored and committed before any training data existed.
The ground-truth readings were written by an AI assistant and **have not been verified by a native annotator**.
`eval_big.jsonl` is the project's own file from `Luigi/PrimeTTS`.

## Evaluation-only baseline (never shipped, not a dependency)

The v2.1 baseline uses the project's torch-free g2pW runner, `g2pw_int8.onnx` from `Luigi/PrimeTTS`, the g2pW
tables/config (mirror `alextomcat/G2PWModel`; the original download URL no longer returns an archive), `g2p_en`
installed with `--no-deps` (so the GPL `distance` package is absent), `nltk` and `transformers` (tokenizer only).
