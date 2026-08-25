# The full system

## Where you put the links

**`urls.txt`** — one link per line. That's it, that's the whole input.

Works for:
- a single video: `https://youtu.be/1TO6sZOPRj4`
- a playlist link: `https://www.youtube.com/playlist?list=PLxxxxx`
- **your exact workflow** — you save a video to a playlist, then copy the URL
  while it's playing. That URL looks like `...watch?v=X&list=PLxxxx`. The
  script expands it to **every video in that playlist**, not just the one
  you were watching.

Lines starting with `#` are ignored — use them for notes.

## Run it

```powershell
cd C:\Users\PC1ed\Desktop\Scraping\STT
.venv\Scripts\activate
python pipeline.py
```

That's the whole command. It reads `urls.txt`, figures out every video
(expanding playlists), and processes all of them.

## How the parallel part works

You asked for: start speech-to-text on video 1 while video 2's audio is
still downloading. That's what this does:

```
download video 1  ─┐
download video 2  ─┤  2 downloads run in the background at once
                    │
                    ▼
              [ one video finishes downloading ]
                    │
                    ▼
         GPU transcribes it (Whisper, then Cohere)  ←── only ONE video on
                    │                                    the GPU at a time,
                    ▼                                    on purpose — two
         next finished download starts                   videos sharing one
                                                           GPU at once fight
                                                           each other and crash
```

While the GPU is busy on video 1, videos 2 and 3 are already downloading
in the background. The GPU almost never sits idle waiting for a download.

## Two models, together

Per your request, every segment is now transcribed by **both** models —
same as the side-by-side test you ran:

- **Cohere Transcribe Arabic** — built for Arabic dialect specifically
- **faster-whisper large-v3** — the latest full Whisper release; sometimes
  gets a word right that Cohere misses, and vice versa

Both stay loaded on the GPU for the whole run (~5GB + ~3GB in float16 ≈
8–9GB — fits your 3080 Ti's 12GB with room to spare). Whisper runs once
over the whole file first (it does its own internal batching, which is
much faster than calling it per segment), then its text is lined up
against the same speech windows Cohere uses. Nothing is picked as "the
winner" here — both are kept, so you can compare later when cleaning.

## What comes out

One file per video: **`data/<video_id>.json`**

```json
{
  "video_id": "1TO6sZOPRj4",
  "title": "...",
  "status": "complete",
  "n_segments": 812,
  "n_disagree_with_youtube": 340,
  "segments": [
    {
      "start": 203.4, "end": 207.9,
      "cohere":  "هيا نلبس ونتشخلع ونروح السوق",
      "whisper": "هيا نلبس ونتشخلع ونروح السوق",
      "youtube": "هيا نلبس ونتأنق ونذهب إلى السوق",
      "agree_with_youtube": false,
      "only_in_cohere": ["نتشخلع"],
      "only_in_youtube": ["نتأنق", "نذهب"]
    }
  ]
}
```

`agree_with_youtube` / `only_in_cohere` / `only_in_youtube` are still
computed only between Cohere and YouTube, same as before — `whisper` is
there for you to read and compare by eye, same as in the one-video test.

Also saved:
- `audio/<video_id>.wav` — the full audio, kept
- `captions/<video_id>.*.vtt` — YouTube's own captions, if the video has any
- `logs/run_<timestamp>.log` — everything printed, saved to a file too

No cleaning happens here. Raw output only, exactly as we agreed.

## If it stops or crashes

Just run `python pipeline.py` again. It skips:
- any video whose `data/<id>.json` already says `"complete"`
- any audio that's already downloaded (won't re-download)

So a crash on video 8 of 12 costs you nothing on videos 1–7.

## What each `status` means

| status | meaning |
|---|---|
| `complete` | worked, transcript is in `segments` |
| `download_failed` | couldn't get the audio — check `error`, often YouTube blocking |
| `transcribe_failed` | audio downloaded fine, model failed on it — paste me the `error` |
| (file missing) | never got processed — rerun the script |

## Things worth knowing

**This exact multi-video queue has not been run end-to-end by me** — I have
no GPU and no YouTube access in my own sandbox. The individual pieces
(download, caption parsing, the VAD fix, the Cohere call) are the same code
that already worked in your one-video test. What's new here is the
threading around it. Test on 2–3 videos before pointing it at all 12, in
case something in the queue logic needs a fix.

**Disk:** roughly 115 MB/hour for the wav files. 30 hours ≈ 3.5 GB. Trivial.

**Bot detection:** 2 downloads running at once is deliberately gentle. If
YouTube starts blocking you partway through, open `pipeline.py` and change
`DOWNLOAD_WORKERS = 2` to `1` near the top, then rerun — it picks up where
it left off.

**Speed:** running two models instead of one roughly doubles the GPU time
per video compared to the earlier Cohere-only version. Still expect it to
run faster than real-time, and the bottleneck is still more likely to be
download throttling than transcription.

**VRAM:** both models load once and stay resident for the whole run —
about 8–9GB combined on your 12GB card. If you ever see an out-of-memory
error, it's most likely something else also using the GPU (another
program, a leftover Python process) — close it and rerun; the pipeline
picks up where it left off.
