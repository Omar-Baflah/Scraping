<div align="center">

# Arabic ASR Dataset Pipeline

*Resumable YouTube-to-transcript pipeline for building an Arabic dialect speech dataset.*

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![CUDA](https://img.shields.io/badge/GPU-CUDA_12.1-76B900?logo=nvidia&logoColor=white)
![ASR](https://img.shields.io/badge/ASR-Cohere_%2B_Whisper-555)

[Overview](#overview) · [Features](#features) · [Getting started](#getting-started) · [Usage](#usage) · [Output](#output) · [Limitations](#limitations)

</div>

## Overview

General-purpose ASR models and YouTube's auto-captions often "correct" Arabic dialect into Modern Standard Arabic, which loses exactly the words a dialect dataset needs. This pipeline downloads audio from YouTube videos and playlists, splits it at natural pauses, transcribes every segment with two ASR models, and lines the results up against YouTube's own captions. The output shows, segment by segment, where the models keep dialect words and where they normalize them.

## Features

- **Playlist-aware input:** one URL per line. Playlists and `watch?v=...&list=...` links expand to every video.
- **Overlapped download and transcription:** two download threads run while the GPU transcribes one video at a time.
- **Two ASR models per segment:** Cohere Transcribe Arabic, run per segment, and faster-whisper `large-v3`, run once over the whole file and aligned to the segments. Both stay loaded (about 8–9 GB of VRAM in float16).
- **Pause-aware segmentation:** Silero VAD splits at real pauses, with segments capped at 25 s.
- **Caption comparison:** a word-level diff against YouTube captions after light Arabic normalization (diacritics removed; alef, ya and ta marbuta variants unified).
- **Resumable:** rerunning skips videos that are already `complete`, retries failed ones, and reuses downloaded audio.

## How it works

```mermaid
flowchart LR
    U[urls.txt<br/>videos and playlists] --> X[yt-dlp<br/>expand playlists]
    X --> D[Download workers x2<br/>audio + captions]
    D --> W[ffmpeg<br/>16 kHz mono WAV]
    W --> Q[(ready queue)]
    Q --> V[Silero VAD<br/>split at pauses, max 25 s]
    V --> C[Cohere Transcribe Arabic<br/>per segment]
    V --> F[faster-whisper large-v3<br/>whole file, aligned to segments]
    C --> J[data/video_id.json]
    F --> J
```

## Getting started

### Prerequisites

- An NVIDIA GPU with about 10 GB of VRAM
- [`ffmpeg`](https://ffmpeg.org/) and [`yt-dlp`](https://github.com/yt-dlp/yt-dlp) on `PATH`

### Install

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

> [!NOTE]
> The Cohere model class needs `transformers>=5.4`. The first run downloads about 4 GB of model weights.

## Usage

Put one URL per line in `urls.txt`. Lines starting with `#` are ignored. Then run:

```bash
python pipeline.py
```

To check model quality on a single video before a full run, transcribe its first N minutes with all three sources side by side:

```bash
python compare_one.py https://youtu.be/VIDEO_ID --minutes 10 [--no-whisper]
```

This writes `out/<video_id>/compare.txt`, a readable side-by-side, and `compare.json`.

> [!TIP]
> If YouTube starts blocking downloads, set `DOWNLOAD_WORKERS = 1` at the top of `pipeline.py` and rerun. Finished videos are skipped and failed ones are retried.

## Output

One file per video, `data/<video_id>.json`:

```json
{
  "video_id": "…",
  "status": "complete",
  "captions_source": "….ar.vtt",
  "n_segments": 812,
  "n_disagree_with_youtube": 340,
  "segments": [
    {
      "start": 203.4, "end": 207.9,
      "cohere": "…", "whisper": "…", "youtube": "…",
      "agree_with_youtube": false,
      "only_in_cohere": ["…"], "only_in_youtube": ["…"]
    }
  ]
}
```

| `status` | Meaning |
|---|---|
| `complete` | Transcribed; segments are in the file |
| `download_failed` | Audio could not be downloaded, often because of YouTube bot detection |
| `transcribe_failed` | Audio downloaded, but a model failed on it |

Audio (`audio/`), raw downloads (`raw/`), captions (`captions/`) and run logs (`logs/`) are kept locally and are not tracked in git.

## Tests

```bash
pip install pytest
pytest
```

The tests cover the parts that need no GPU or network: caption parsing, caption–segment alignment, Arabic normalization in the word diff, and resume behavior.

## Limitations

- There is no accuracy evaluation (WER/CER against human transcripts) yet. The YouTube comparison measures disagreement, not correctness, since YouTube's captions are themselves ASR output.
- Whisper's text is aligned to the VAD segments by timestamp overlap, so words near segment boundaries can land in the neighbouring segment.

> [!WARNING]
> Only process videos you have the right to use, and respect YouTube's terms of service.
