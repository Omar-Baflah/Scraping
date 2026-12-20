# Arabic ASR Dataset Pipeline

Turns YouTube videos into segment-level Arabic transcripts, for building a dialect speech dataset. Each speech segment is transcribed by two ASR models and lined up against YouTube's own captions, so you can see where the models keep dialect words and where they normalize to Modern Standard Arabic.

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

- Downloads run in two background threads while the GPU transcribes one video at a time, so the GPU rarely waits on the network.
- Both models load once and stay resident (about 8–9 GB of VRAM in float16).
- Each segment is compared word by word with the YouTube captions after light normalization (diacritics removed; alef, ya and ta marbuta variants unified).
- **Resumable:** rerunning skips videos whose output is already `complete`, retries failed ones, and reuses audio that was already downloaded.

## Setup

Requires an NVIDIA GPU with about 10 GB of VRAM, plus `ffmpeg` and `yt-dlp` on `PATH`.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The Cohere model class needs `transformers>=5.4`. The first run downloads about 4 GB of model weights.

## Usage

Put one URL per line in `urls.txt`: videos, playlists, or `watch?v=...&list=...` links, which expand to the whole playlist. Lines starting with `#` are ignored. Then run:

```bash
python pipeline.py
```

To check model quality on a single video before a full run, transcribe its first N minutes with all three sources side by side:

```bash
python compare_one.py https://youtu.be/VIDEO_ID --minutes 10 [--no-whisper]
```

This writes `out/<video_id>/compare.txt`, a readable side-by-side, and `compare.json`.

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

`status` is one of:
- `complete`
- `download_failed`: often YouTube bot detection. Set `DOWNLOAD_WORKERS = 1` and rerun.
- `transcribe_failed`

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
- Only process videos you have the right to use.
