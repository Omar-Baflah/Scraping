# STT test — setup

Your GPU: **RTX 3080 Ti, 12 GB**. Cohere needs ~5 GB, Whisper large-v3 ~5 GB batched.
Both fit, but load them one at a time (the script does).

## 1. Install

Run in the `STT` folder, in **your own Windows terminal** — not through Claude.
Claude's sandbox has no GPU and no internet access to YouTube or HuggingFace.

```powershell
uv venv
.venv\Scripts\activate

# PyTorch with CUDA 12.1 (works on 3080 Ti)
uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# transformers 5.4+ is REQUIRED - Cohere's model class does not exist before it
uv pip install "transformers>=5.4.0" accelerate silero-vad soundfile

# baseline (optional but recommended for the comparison)
uv pip install "faster-whisper>=1.2.1"
```

`yt-dlp` and `ffmpeg` must be on PATH:

```powershell
uv pip install -U --pre "yt-dlp[default]"
winget install ffmpeg      # or: choco install ffmpeg
```

Check:

```powershell
python -c "import torch;print(torch.cuda.get_device_name(0), torch.cuda.is_available())"
yt-dlp --version
ffmpeg -version
```

## 2. Run the test

```powershell
python test_one.py https://youtu.beZOPRj4 --minutes 10
```

First run downloads ~4 GB of model weights. After that it's cached.

If YouTube blocks the download ("Sign in to confirm you're not a bot"):

```powershell
python test_one.py URL --minutes 10 --cookies-from-browser chrome
```

...is not wired in yet — if you hit that, tell me and I'll add it. It's a known
problem in 2026 and needs a PO-token provider plugin, not just cookies.

To skip Whisper and only test Cohere (faster):

```powershell
python test_one.py URL --minutes 10 --no-whisper
```

## 3. What you get

```
out/1TO6sZOPRj4/
    compare.txt     <- open this, read it with your eyes
    compare.json    <- same thing, structured
    audio.wav       <- the exact 10 minutes that were transcribed
```

`compare.txt` looks like:

```
[03:24]
  COHERE : هيا نلبس ونتشخلع ونروح السوق
  WHISPER: هيا نلبس ونتأنق ونروح السوق
  YOUTUBE: هيا نلبس ونتأنق ونذهب إلى السوق
  DIFF   : cohere-only ['نتشخلع']  youtube-only ['نتأنق', 'نذهب']
```

## 4. What to look for

Read maybe 20 segments. Ask yourself:

1. **Does COHERE keep the Hijazi word where YOUTUBE writes fusha?**
   That is the whole question. If yes, the plan works.
2. **Does COHERE invent text during music or silence?**
   Look for repeated phrases, or text where you hear nothing.
3. **What happens to English words?**
   Arabic letters, Latin letters, or dropped?

Then copy `out/` into the `STT` folder and tell me — I can read it through the
folder bridge and we decide together.

## 5. Honest note

I have **not** run this. I cannot: no GPU, and YouTube and HuggingFace are both
blocked from my sandbox. The code follows Cohere's official model card, but the
first run may still hit an error I could not test for. Paste any error and I'll fix it.
