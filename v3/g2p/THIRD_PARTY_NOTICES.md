# Third-party notices: prime-g2p-tw

## Bundled data

* **CMU Pronouncing Dictionary**: BSD-2-Clause. Full text: `data/cmudict.LICENSE`. Used in `data/cmudict.txt.gz`
  and as the only training data of the English OOV model.
* **OpenCC** (BYVoid/OpenCC): Apache-2.0. Full text: `data/OpenCC.LICENSE`. Used in `data/s2tw.tsv`
  (modified: character mappings only, merged and filtered).
* **Unicode Unihan database**: Unicode License v3 (<https://www.unicode.org/license.txt>).
  Copyright © 1991-2026 Unicode, Inc. Used in `data/chars.tsv` (modified: converted to bopomofo).

```
UNICODE LICENSE V3

Permission is hereby granted, free of charge, to any person obtaining a copy of data files and any associated
documentation (the "Data Files") or software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation the rights to use, copy, modify, merge,
publish, distribute, and/or sell copies of the Data Files or Software, and to permit persons to whom the Data Files
or Software are furnished to do so, provided that either (a) this copyright and permission notice appear with all
copies of the Data Files or Software, or (b) this copyright and permission notice appear in associated
Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF THIRD
PARTY RIGHTS. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE BE LIABLE FOR ANY CLAIM,
OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES, OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR
PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION
WITH THE USE OR PERFORMANCE OF THE DATA FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall not be used in advertising or otherwise
to promote the sale, use or other dealings in these Data Files or Software without prior written authorization of
the copyright holder.
```

## Run-time dependencies (not bundled)

| Package | License |
|---|---|
| numpy | BSD-3-Clause |
| onnxruntime | MIT |

No torch, transformers, nltk, g2p_en, distance, phonemizer or espeak-ng at run time.

## Training-time tools (not distributed)

PyTorch (BSD-3-Clause), transformers (Apache-2.0), ONNX (Apache-2.0), gemma-4-E4B-it weights (Apache-2.0).
