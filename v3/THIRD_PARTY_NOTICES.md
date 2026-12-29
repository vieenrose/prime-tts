# Third-Party Notices (PrimeTTS v3)

PrimeTTS v3 source code in `v3/` is licensed under the Prime Open-Source License (POSL) v1.0 (see `LICENSE` / `v3/LICENSE`).

## Pretrained Models & External Components

### Kyutai Mimi (`kyutai/mimi`)
- **Source**: https://huggingface.co/kyutai/mimi
- **License**: Creative Commons Attribution 4.0 International (CC-BY-4.0)
- **Attribution**: Kyutai (Défossez et al., *Moshi: a speech-text foundation model for real-time dialogue*, 2024).
- **Usage in PrimeTTS v3**: Frozen 12.5 Hz audio encoder used during Phase 1A/2 training to extract 512-dimensional continuous latents, compressed via PrimeTTS's POSL v1.0 linear VAE bottleneck (`512 -> 32`), and upstream 32-codebook copy-synthesis reference ceiling.

### Hugging Face Transformers (`MimiModel`, WavLM, Whisper, Breeze-ASR-25)
- **License**: Apache-2.0 (code). Evaluation models (`openai/whisper-large-v3`, `MediaTek-Research/Breeze-ASR-25`, `microsoft/wavlm-base-plus-sv`, `tarepan/SpeechMOS`) are used strictly for offline evaluation.
