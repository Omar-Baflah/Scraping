# -*- coding: utf-8 -*-
"""
Compare three transcripts of the same audio, side by side:

    1. Cohere Transcribe Arabic  - dialect-faithful (the candidate)
    2. faster-whisper large-v3   - the baseline
    3. YouTube's own captions    - Google ASR

It does not pick a winner. The output is meant to be read side by side to
judge whether each model keeps dialect words or normalizes them to MSA.

    python compare_one.py https://youtu.be/VIDEO_ID --minutes 10

Outputs into ./out/<video_id>/ :
    compare.json   full structured result
    compare.txt    readable side-by-side, open in any text editor
    audio.wav      16 kHz mono, the exact audio that was transcribed
"""
import argparse, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

def log(msg): print(f"  {msg}", flush=True)
def head(msg): print(f"\n=== {msg} ===", flush=True)

def need(tool):
    if shutil.which(tool) is None:
        sys.exit(f"'{tool}' not found on PATH. See setup.md")

# ------------------------------------------------------------------ 1. download
def download(url, workdir: Path, minutes: int):
    need("yt-dlp"); need("ffmpeg")
    workdir.mkdir(parents=True, exist_ok=True)

    head("1/5  Metadata")
    meta = json.loads(subprocess.run(
        ["yt-dlp", "--dump-json", "--no-download", url],
        capture_output=True, text=True, check=True).stdout)
    vid = meta["id"]
    log(f"title    : {meta.get('title','')[:70]}")
    log(f"channel  : {meta.get('uploader','')}")
    log(f"duration : {meta.get('duration',0)//60} min")

    auto = sorted(k for k in (meta.get("automatic_captions") or {}) if k.startswith("ar"))
    manual = sorted(k for k in (meta.get("subtitles") or {}) if k.startswith("ar"))
    log(f"captions : manual={manual or 'none'}  auto={auto or 'none'}")
    if manual:
        log("  -> MANUAL captions exist. A human typed these; they may keep the dialect.")
    elif auto:
        log("  -> only AUTO captions (Google ASR). Expect these to be pushed toward fusha.")
    else:
        log("  -> no Arabic captions at all. Comparison will be 2-way, not 3-way.")

    head(f"2/5  Downloading first {minutes} minutes of audio")
    section = f"*0-{minutes*60}"
    raw = workdir / "raw.m4a"
    if not raw.exists():
        subprocess.run([
            "yt-dlp", "-f", "bestaudio",
            "--download-sections", section,
            "--force-keyframes-at-cuts",
            "-o", str(workdir / "raw.%(ext)s"),
            url], check=True)
        got = next(workdir.glob("raw.*"))
        if got != raw:
            got.rename(raw)

    # captions: ask for both kinds, no video
    sub_lang = ",".join(manual + auto) or "ar.*"
    subprocess.run([
        "yt-dlp", "--skip-download",
        "--write-subs", "--write-auto-subs",
        "--sub-langs", sub_lang, "--sub-format", "vtt",
        "-o", str(workdir / "cap"), url],
        capture_output=True, text=True)

    wav = workdir / "audio.wav"
    if not wav.exists():
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(raw), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(wav)], check=True)
    log(f"audio    : {wav.name}  {wav.stat().st_size/1e6:.1f} MB")
    return vid, meta, wav, bool(manual)

# ------------------------------------------------------------------ 2. captions
VTT_TS = re.compile(r"(\d+):(\d\d):(\d\d)[.,](\d\d\d)\s*-->\s*(\d+):(\d\d):(\d\d)[.,](\d\d\d)")
TAG    = re.compile(r"<[^>]+>")

def parse_vtt(path: Path):
    """Return [(start_sec, end_sec, text)] from a .vtt file."""
    out, cur, buf = [], None, []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = VTT_TS.search(line)
        if m:
            if cur and buf:
                out.append((cur[0], cur[1], " ".join(buf).strip()))
            g = [int(x) for x in m.groups()]
            cur = (g[0]*3600+g[1]*60+g[2]+g[3]/1000, g[4]*3600+g[5]*60+g[6]+g[7]/1000)
            buf = []
        elif cur is not None and line.strip() and not line.strip().isdigit():
            t = TAG.sub("", line).strip()
            if t and (not buf or buf[-1] != t):     # auto-captions repeat lines
                buf.append(t)
    if cur and buf:
        out.append((cur[0], cur[1], " ".join(buf).strip()))
    return out

def load_captions(workdir: Path):
    files = sorted(workdir.glob("cap*.vtt"))
    if not files:
        return [], None
    # prefer a manual track (filename has no "auto" marker from yt-dlp's -orig suffix)
    best = min(files, key=lambda p: ("orig" in p.name, len(p.name)))
    return parse_vtt(best), best.name

def caption_text_between(caps, a, b):
    """Every caption line overlapping [a,b]."""
    parts = [t for (s, e, t) in caps if e > a and s < b and t]
    return " ".join(parts).strip()

# ------------------------------------------------------------------ 3. VAD
def vad_segments(wav: Path, max_s=25.0, min_s=1.0):
    head("3/5  Splitting on speech (Silero VAD)")
    try:
        from silero_vad import load_silero_vad, read_audio, get_speech_timestamps
    except ImportError:
        sys.exit("pip install silero-vad   (see setup.md)")
    model = load_silero_vad()
    audio = read_audio(str(wav), sampling_rate=16000)
    # BUG FIX: the old code hard-cut every segment at exactly max_s, regardless of
    # what was happening in the audio at that instant - it could and did land
    # mid-word, feeding the model a truncated word it could never transcribe
    # correctly. max_speech_duration_s tells Silero itself to only split a long
    # segment at the nearest actual pause it can find, and fall back to a hard
    # cut only if there is truly no pause anywhere nearby.
    ts = get_speech_timestamps(audio, model, sampling_rate=16000,
                               min_speech_duration_ms=400,
                               min_silence_duration_ms=600,
                               max_speech_duration_s=max_s,
                               speech_pad_ms=250, return_seconds=True)
    segs = [(float(t["start"]), float(t["end"])) for t in ts
            if float(t["end"]) - float(t["start"]) >= min_s]
    log(f"{len(segs)} speech segments, {sum(e-s for s,e in segs)/60:.1f} min of speech")
    return segs, audio

# ------------------------------------------------------------------ 4. models
def run_cohere(audio, segs):
    head("4/5  Cohere Transcribe Arabic")
    import torch
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration
    MID = "CohereLabs/cohere-transcribe-arabic-07-2026"
    log("loading model (first run downloads ~4 GB)...")
    proc = AutoProcessor.from_pretrained(MID)
    model = CohereAsrForConditionalGeneration.from_pretrained(MID, device_map="auto")
    log(f"device: {model.device}  dtype: {model.dtype}")

    out, t0 = [], time.time()
    for i, (s, e) in enumerate(segs, 1):
        clip = audio[int(s*16000):int(e*16000)]
        inputs = proc(clip.numpy(), sampling_rate=16000, return_tensors="pt", language="ar")
        inputs = inputs.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=256)
        txt = proc.decode(ids, skip_special_tokens=True)
        out.append(txt[0].strip() if isinstance(txt, list) else txt.strip())
        if i % 10 == 0 or i == len(segs):
            log(f"{i}/{len(segs)}  ({time.time()-t0:.0f}s)")
    log(f"done in {time.time()-t0:.0f}s")
    return out

def run_whisper(wav: Path, segs):
    head("5/5  faster-whisper large-v3 (baseline)")
    try:
        from faster_whisper import WhisperModel, BatchedInferencePipeline
    except ImportError:
        log("faster-whisper not installed - skipping baseline")
        return [""] * len(segs)
    m = BatchedInferencePipeline(model=WhisperModel(
        "large-v3", device="cuda", compute_type="float16"))
    t0 = time.time()
    wsegs, _ = m.transcribe(str(wav), batch_size=8, language="ar", task="transcribe",
                            beam_size=1, condition_on_previous_text=False,
                            vad_filter=True)
    wsegs = [(s.start, s.end, s.text.strip()) for s in wsegs]
    log(f"done in {time.time()-t0:.0f}s, {len(wsegs)} segments")
    # map whisper's own segmentation onto our VAD windows
    return [" ".join(t for (a, b, t) in wsegs if b > s and a < e).strip() for s, e in segs]

# ------------------------------------------------------------------ 5. compare
def norm(t):
    t = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]", "", t or "")  # Arabic diacritics only
    t = re.sub(r"[أإآٱ]", "ا", t); t = re.sub(r"[ىی]", "ي", t)
    t = t.replace("ة", "ه").replace("ـ", "")
    return re.sub(r"[^\w\s]", " ", re.sub(r"\s+", " ", t)).strip()

def word_diff(a, b):
    """Words present in a but not b, and vice versa."""
    A, B = norm(a).split(), norm(b).split()
    sa, sb = set(A), set(B)
    return [w for w in A if w not in sb], [w for w in B if w not in sa]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--minutes", type=int, default=10)
    ap.add_argument("--no-whisper", action="store_true")
    ap.add_argument("--outdir", default="out")
    a = ap.parse_args()

    work = Path(a.outdir) / "tmp"
    vid, meta, wav, has_manual = download(a.url, work, a.minutes)
    final = Path(a.outdir) / vid
    final.mkdir(parents=True, exist_ok=True)
    shutil.copy(wav, final / "audio.wav")

    caps, capfile = load_captions(work)
    segs, audio = vad_segments(wav)
    coh = run_cohere(audio, segs)
    whi = [""] * len(segs) if a.no_whisper else run_whisper(wav, segs)

    rows, n_disagree = [], 0
    for i, (s, e) in enumerate(segs):
        yt = caption_text_between(caps, s, e)
        only_c, only_y = word_diff(coh[i], yt) if yt else ([], [])
        agree = bool(yt) and not only_c and not only_y
        if yt and not agree:
            n_disagree += 1
        rows.append({"start": round(s, 2), "end": round(e, 2),
                     "cohere": coh[i], "whisper": whi[i], "youtube": yt,
                     "agree_with_youtube": agree if yt else None,
                     "only_in_cohere": only_c[:12], "only_in_youtube": only_y[:12]})

    result = {"video_id": vid, "url": a.url, "title": meta.get("title"),
              "channel": meta.get("uploader"),
              "duration_sec": meta.get("duration"),
              "minutes_transcribed": a.minutes,
              "captions_source": ("manual" if has_manual else "auto") if caps else "none",
              "captions_file": capfile,
              "n_segments": len(segs),
              "n_disagree_with_youtube": n_disagree,
              "segments": rows}
    (final / "compare.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    with open(final / "compare.txt", "w", encoding="utf-8") as f:
        f.write(f"{meta.get('title','')}\n{a.url}\n")
        f.write(f"captions: {result['captions_source']}   segments: {len(segs)}   "
                f"disagree with YouTube: {n_disagree}\n")
        f.write("="*78 + "\n\n")
        for r in rows:
            f.write(f"[{int(r['start'])//60:02d}:{int(r['start'])%60:02d}]\n")
            f.write(f"  COHERE : {r['cohere']}\n")
            if r["whisper"]:  f.write(f"  WHISPER: {r['whisper']}\n")
            if r["youtube"]:  f.write(f"  YOUTUBE: {r['youtube']}\n")
            if r["only_in_cohere"] or r["only_in_youtube"]:
                f.write(f"  DIFF   : cohere-only {r['only_in_cohere']}  "
                        f"youtube-only {r['only_in_youtube']}\n")
            f.write("\n")

    head("Result")
    log(f"{final/'compare.txt'}   <- read this one")
    log(f"{final/'compare.json'}")
    log(f"segments: {len(segs)}   disagreeing with YouTube: {n_disagree}")

if __name__ == "__main__":
    main()
