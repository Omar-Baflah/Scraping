
import json, queue, re, shutil, subprocess, sys, threading, time, traceback
from pathlib import Path
from datetime import datetime

ROOT      = Path(__file__).parent
URLS_FILE = ROOT / "urls.txt"
AUDIO_DIR = ROOT / "audio"      # full 16kHz mono wav per video - kept (~115 MB/hour)
RAW_DIR   = ROOT / "raw"        # original compressed download - kept, aids resuming
CAP_DIR   = ROOT / "captions"   # YouTube's own captions, if any
DATA_DIR  = ROOT / "data"       # <-- the actual output: one JSON per video
LOG_DIR   = ROOT / "logs"
ARCHIVE   = ROOT / ".archive.txt"   # yt-dlp's own resume record

DOWNLOAD_WORKERS = 2       # gentle. Drop to 1 if YouTube starts blocking you.
COHERE_MODEL_ID  = "CohereLabs/cohere-transcribe-arabic-07-2026"
WHISPER_MODEL_ID = "large-v3"   # latest full Whisper as of Aug 2026 - turbo is faster but worse on dialect

LOG_FILE = LOG_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
_lock = threading.Lock()

def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    with _lock:
        print(line, flush=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")

def need(tool):
    if shutil.which(tool) is None:
        sys.exit(f"'{tool}' not found on PATH.")

# ------------------------------------------------------------------ urls.txt -> video list
def load_url_list():
    if not URLS_FILE.exists():
        sys.exit(f"{URLS_FILE} not found. Create it - one URL per line.")
    lines = [l.strip() for l in URLS_FILE.read_text(encoding="utf-8").splitlines()]
    lines = [l for l in lines if l and not l.startswith("#")]
    if not lines:
        sys.exit(f"{URLS_FILE} is empty. Add at least one video or playlist URL.")
    return lines

def expand_urls(raw_entries):

    need("yt-dlp")
    videos, seen = [], set()
    for entry in raw_entries:
        log(f"reading: {entry}")
        try:
            r = subprocess.run(
                ["yt-dlp", "--flat-playlist", "--yes-playlist", "--dump-json", entry],
                capture_output=True, text=True, check=True, timeout=180)
        except subprocess.CalledProcessError as e:
            log(f"  COULD NOT READ this URL, skipping it: {e.stderr.strip()[:200]}")
            continue
        n = 0
        for line in r.stdout.splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            vid = d.get("id")
            if not vid or vid in seen:
                continue
            seen.add(vid)
            videos.append({"id": vid, "url": f"https://www.youtube.com/watch?v={vid}",
                           "title": d.get("title") or ""})   # some listed videos (deleted/blocked) have title:null
            n += 1
        log(f"  -> {n} video(s) found")
    return videos

# ------------------------------------------------------------------ captions (same parser as the test script)
VTT_TS = re.compile(r"(\d+):(\d\d):(\d\d)[.,](\d\d\d)\s*-->\s*(\d+):(\d\d):(\d\d)[.,](\d\d\d)")
TAG    = re.compile(r"<[^>]+>")

def parse_vtt(path: Path):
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

def caption_text_between(caps, a, b):
    return " ".join(t for (s, e, t) in caps if e > a and s < b and t).strip()

# ------------------------------------------------------------------ stage 1: download (runs in background threads)
def download_one(video):
    vid = video["id"]
    wav = AUDIO_DIR / f"{vid}.wav"
    if wav.exists():
        log(f"[{vid}] audio already downloaded, skipping download")
    else:
        raw = next(iter(RAW_DIR.glob(f"{vid}.*")), None)
        if raw is None:
            log(f"[{vid}] downloading full audio ({video['title'][:50]})...")
            subprocess.run([
                "yt-dlp", "-f", "bestaudio",
                "--download-archive", str(ARCHIVE),
                "--sleep-requests", "1.5",
                "--min-sleep-interval", "5", "--max-sleep-interval", "15",
                "--retries", "10", "--fragment-retries", "20",
                "-o", str(RAW_DIR / f"{vid}.%(ext)s"),
                video["url"]], check=True)
            raw = next(RAW_DIR.glob(f"{vid}.*"), None)
            if raw is None:
                # yt-dlp thinks this is already downloaded (it's in .archive.txt) but the
                # file isn't here - usually means it was deleted by hand after downloading.
                raise RuntimeError(
                    f"{vid} is marked done in {ARCHIVE.name} but no file exists in raw/. "
                    f"Delete the line for {vid} in {ARCHIVE.name} and rerun.")
        log(f"[{vid}] converting to 16kHz mono wav...")
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(raw), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(wav)], check=True)

    cap_files = list(CAP_DIR.glob(f"{vid}.*.vtt"))
    if not cap_files:
        subprocess.run(["yt-dlp", "--skip-download",
                        "--write-subs", "--write-auto-subs",
                        "--sub-langs", "ar.*", "--sub-format", "vtt",
                        "-o", str(CAP_DIR / vid), video["url"]],
                        capture_output=True, text=True)
        cap_files = list(CAP_DIR.glob(f"{vid}.*.vtt"))
    caps, cap_name = [], None
    if cap_files:
        best = min(cap_files, key=lambda p: ("orig" in p.name, len(p.name)))
        caps, cap_name = parse_vtt(best), best.name
    return wav, caps, cap_name

def is_complete(vid, data_dir=None):
    """True only if a previous run finished this video. Failed runs are retried."""
    p = (data_dir or DATA_DIR) / f"{vid}.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("status") == "complete"
    except (OSError, ValueError):
        return False

def download_worker(work_q, ready_q):
    while True:
        video = work_q.get()
        if video is None:
            ready_q.put(None)      # tells the GPU stage: this worker is done
            return
        vid = video["id"]
        if is_complete(vid):
            log(f"[{vid}] already complete, skipping")
            work_q.task_done()
            continue
        try:
            wav, caps, cap_name = download_one(video)
            ready_q.put((video, wav, caps, cap_name))
        except Exception as e:
            log(f"[{vid}] DOWNLOAD FAILED: {e}")
            (DATA_DIR / f"{vid}.json").write_text(json.dumps(
                {"video_id": vid, "url": video["url"], "status": "download_failed",
                 "error": str(e)}, ensure_ascii=False, indent=2), encoding="utf-8")
        finally:
            work_q.task_done()

# ------------------------------------------------------------------ stage 2: VAD + transcribe (GPU, one video at a time)
def vad_segments(wav: Path, max_s=25.0, min_s=1.0):
    from silero_vad import load_silero_vad, read_audio, get_speech_timestamps
    model = load_silero_vad()
    audio = read_audio(str(wav), sampling_rate=16000)
    # let Silero find the nearest real pause instead of a fixed-time hard cut
    ts = get_speech_timestamps(audio, model, sampling_rate=16000,
                               min_speech_duration_ms=400,
                               min_silence_duration_ms=600,
                               max_speech_duration_s=max_s,
                               speech_pad_ms=250, return_seconds=True)
    segs = [(float(t["start"]), float(t["end"])) for t in ts
            if float(t["end"]) - float(t["start"]) >= min_s]
    return segs, audio

def norm(t):
    t = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]", "", t or "")  # Arabic diacritics only
    t = re.sub(r"[أإآٱ]", "ا", t); t = re.sub(r"[ىی]", "ي", t)
    t = t.replace("ة", "ه").replace("ـ", "")
    return re.sub(r"[^\w\s]", " ", re.sub(r"\s+", " ", t)).strip()

def word_diff(a, b):
    A, B = norm(a).split(), norm(b).split()
    sa, sb = set(A), set(B)
    return [w for w in A if w not in sb], [w for w in B if w not in sa]

def whisper_transcribe(whisper, wav: Path, segs):

    t0 = time.time()
    wsegs, _ = whisper.transcribe(str(wav), batch_size=8, language="ar", task="transcribe",
                                  beam_size=1, condition_on_previous_text=False,
                                  vad_filter=True)
    wsegs = [(s.start, s.end, s.text.strip()) for s in wsegs]
    log(f"  whisper: {len(wsegs)} segments in {time.time()-t0:.0f}s")
    return [" ".join(t for (a, b, t) in wsegs if b > s and a < e).strip() for s, e in segs]

def transcribe_stage(ready_q, n_workers):
    import torch
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration
    from faster_whisper import WhisperModel, BatchedInferencePipeline
    log("loading Cohere Transcribe Arabic (once - stays loaded for every video)...")
    proc = AutoProcessor.from_pretrained(COHERE_MODEL_ID)
    model = CohereAsrForConditionalGeneration.from_pretrained(COHERE_MODEL_ID, device_map="auto")
    log(f"Cohere loaded on {model.device} ({model.dtype})")
    log(f"loading faster-whisper {WHISPER_MODEL_ID} (once - stays loaded for every video)...")
    whisper = BatchedInferencePipeline(model=WhisperModel(
        WHISPER_MODEL_ID, device="cuda", compute_type="float16"))
    log("Whisper loaded. Both models resident - transcribing with both, per video.")

    finished_workers, done, failed = 0, 0, 0
    t_start = time.time()
    while finished_workers < n_workers:
        item = ready_q.get()
        if item is None:
            finished_workers += 1
            continue
        video, wav, caps, cap_name = item
        vid = video["id"]
        try:
            log(f"[{vid}] splitting on speech...")
            segs, audio = vad_segments(wav)
            log(f"[{vid}] {len(segs)} segments, running Whisper first (one pass, whole file)...")
            whisper_texts = whisper_transcribe(whisper, wav, segs)
            log(f"[{vid}] now Cohere, segment by segment...")
            rows, n_disagree, t0 = [], 0, time.time()
            for i, (s, e) in enumerate(segs, 1):
                clip = audio[int(s*16000):int(e*16000)]
                inputs = proc(clip.numpy(), sampling_rate=16000, return_tensors="pt", language="ar")
                inputs = inputs.to(model.device, dtype=model.dtype)
                with torch.inference_mode():
                    ids = model.generate(**inputs, max_new_tokens=256)
                txt = proc.decode(ids, skip_special_tokens=True)
                cohere_text = (txt[0] if isinstance(txt, list) else txt).strip()
                whisper_text = whisper_texts[i - 1]
                yt = caption_text_between(caps, s, e) if caps else ""
                only_c, only_y = word_diff(cohere_text, yt) if yt else ([], [])
                agree = bool(yt) and not only_c and not only_y
                if yt and not agree:
                    n_disagree += 1
                rows.append({"start": round(s, 2), "end": round(e, 2),
                            "cohere": cohere_text, "whisper": whisper_text, "youtube": yt,
                            "agree_with_youtube": agree if yt else None,
                            "only_in_cohere": only_c[:12], "only_in_youtube": only_y[:12]})
                if i % 25 == 0 or i == len(segs):
                    log(f"[{vid}] {i}/{len(segs)} segments ({time.time()-t0:.0f}s)")

            result = {"video_id": vid, "url": video["url"], "title": video["title"],
                      "status": "complete", "captions_source": cap_name,
                      "n_segments": len(segs), "n_disagree_with_youtube": n_disagree,
                      "audio_file": str(wav.relative_to(ROOT)), "segments": rows}
            (DATA_DIR / f"{vid}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            done += 1
            log(f"[{vid}] DONE - {len(segs)} segments, {n_disagree} disagree with YouTube, "
                f"{time.time()-t0:.0f}s  [{done} done / {failed} failed so far]")
        except Exception as e:
            failed += 1
            log(f"[{vid}] TRANSCRIBE FAILED: {e}\n{traceback.format_exc()}")
            (DATA_DIR / f"{vid}.json").write_text(json.dumps(
                {"video_id": vid, "url": video["url"], "status": "transcribe_failed",
                 "error": str(e)}, ensure_ascii=False, indent=2), encoding="utf-8")
        finally:
            ready_q.task_done()
    log(f"transcription stage finished: {done} done, {failed} failed, "
        f"{(time.time()-t_start)/60:.1f} min")

# ------------------------------------------------------------------ main
def main():
    for d in (AUDIO_DIR, RAW_DIR, CAP_DIR, DATA_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    need("ffmpeg")
    videos = expand_urls(load_url_list())
    if not videos:
        sys.exit("No videos found - check urls.txt")
    log(f"{len(videos)} video(s) queued total")

    work_q, ready_q = queue.Queue(), queue.Queue()
    for v in videos:
        work_q.put(v)
    for _ in range(DOWNLOAD_WORKERS):
        work_q.put(None)

    threads = [threading.Thread(target=download_worker, args=(work_q, ready_q), daemon=True)
              for _ in range(DOWNLOAD_WORKERS)]
    for t in threads:
        t.start()

    transcribe_stage(ready_q, DOWNLOAD_WORKERS)   # the GPU - main thread

    for t in threads:
        t.join()

    statuses = []
    for v in videos:
        p = DATA_DIR / f"{v['id']}.json"
        statuses.append(json.loads(p.read_text(encoding="utf-8"))["status"] if p.exists() else "missing")
    log("=" * 60)
    log(f"SUMMARY: {len(videos)} videos")
    for s in sorted(set(statuses)):
        log(f"  {s}: {statuses.count(s)}")
    log(f"output folder: {DATA_DIR}")

if __name__ == "__main__":
    main()
