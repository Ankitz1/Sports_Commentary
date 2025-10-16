
!pip -q install opencv-python-headless==4.10.0.84 pytesseract==0.3.10 moviepy==1.0.3 librosa==0.10.2.post1 soundfile==0.12.1 --no-warn-script-location
!apt-get -qq update
!apt-get -qq install -y tesseract-ocr > /dev/null

# ---------- 1) Imports ----------
import os, re, csv, time
import numpy as np
import cv2
import pytesseract
from moviepy.editor import VideoFileClip
import librosa

# ---------- 2) Configuration ----------
VIDEO_PATH = "/kaggle/input/super-over/Bumrah vs Kohli AB Devilliers  Super over  MI Vs RCB.mp4"  # <-- set your path
DURATION_LIMIT_SEC = 420       # <-- process only first 60 seconds
FRAME_FPS = 10                 # a bit lower for speed
AUDIO_SR  = 22050
AUDIO_HOP = 0.5
EXCITEMENT_PEAK = 0.65

# If your scoreboard is elsewhere, change this ROI (x0,y0,x1,y1) in fractions:
SCORE_ROI_FRAC = (0.60, 0.84, 0.98, 0.97)

TESSERACT_CONFIG = "--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789./()ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz "
OUT_TXT = "/kaggle/working/commentary.txt"
OUT_CSV = "/kaggle/working/commentary.csv"

# ---------- 3) Helpers ----------
def crop_scoreboard(frame, roi_frac):
    h, w = frame.shape[:2]
    x0f, y0f, x1f, y1f = roi_frac
    x0, y0, x1, y1 = int(w*x0f), int(h*y0f), int(w*x1f), int(h*y1f)
    x0 = max(0, min(x0, w-1)); x1 = max(1, min(x1, w))
    y0 = max(0, min(y0, h-1)); y1 = max(1, min(y1, h))
    return frame[y0:y1, x0:x1]

_score_regexes = [
    re.compile(r'(\d{1,3})\s*/\s*(\d{1,2})\s*\(\s*(\d{1,2})(?:\.(\d))\s*\)', re.I),
    re.compile(r'(\d{1,3})\s*/\s*(\d{1,2})'),
]

def parse_score_text(text):
    m = _score_regexes[0].search(text)
    if m:
        runs = int(m.group(1)); wk = int(m.group(2))
        over_int = int(m.group(3))
        ball = int(m.group(4)) if m.group(4) else 0
        ball = max(0, min(5, ball))
        return {"runs": runs, "wk": wk, "overs": float(f"{over_int}.{ball}")}
    m = _score_regexes[1].search(text)
    if m:
        return {"runs": int(m.group(1)), "wk": int(m.group(2)), "overs": None}
    return None

def legal_delta(prev, cur):
    if prev is None or cur is None: return False
    if cur["wk"] < prev["wk"] or cur["runs"] < prev["runs"]: return False
    if prev["overs"] is not None and cur["overs"] is not None:
        if cur["overs"] < prev["overs"]: return False
        balls = int(round((cur["overs"] - int(cur["overs"])) * 10))
        if balls < 0 or balls > 5: return False
    if (cur["runs"] - prev["runs"]) > 10: return False
    if (cur["wk"] - prev["wk"]) > 1: return False
    return True

def classify_event(prev, cur):
    dr = cur["runs"] - prev["runs"]
    dw = cur["wk"] - prev["wk"]
    advanced_ball = None
    if prev["overs"] is not None and cur["overs"] is not None:
        advanced_ball = cur["overs"] != prev["overs"]
    if dw > 0: return "wicket"
    if dr == 6: return "six"
    if dr == 4: return "four"
    if dr == 3: return "three"
    if dr == 2: return "two"
    if dr == 1: return "single"
    if dr == 0 and advanced_ball: return "dot"
    return f"+{dr}" if dr >= 0 else "unknown"

def enhance_for_ocr(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC)
    g = cv2.bilateralFilter(g, 7, 75, 75)
    g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return g

def ocr_score(frame):
    crop = crop_scoreboard(frame, SCORE_ROI_FRAC)
    proc = enhance_for_ocr(crop)
    text = pytesseract.image_to_string(proc, config=TESSERACT_CONFIG)
    text = text.replace('\n',' ').strip()
    return parse_score_text(text), text

def excitement_at(t, times, scores):
    if len(times) == 0: return 0.0
    idx = np.searchsorted(times, t, side="right") - 1
    idx = np.clip(idx, 0, len(scores)-1)
    return float(scores[idx])

# ---------- 4) Open video (limit to first 60s) ----------
assert os.path.exists(VIDEO_PATH), f"Video not found: {VIDEO_PATH}"
clip_full = VideoFileClip(VIDEO_PATH)
clip = clip_full.subclip(0, min(DURATION_LIMIT_SEC, clip_full.duration))
W, H = clip.size
DUR  = clip.duration
print(f"Video: {VIDEO_PATH}\nResolution: {W}x{H}, Duration (limited): {DUR:.1f}s")

# ---------- 5) Kaggle-safe audio excitement (explicit time vectors) ----------
def excitement_series_from_audio_v2(clip, sr=22050, hop=0.5):
    audio = clip.audio
    if audio is None or clip.duration is None:
        return np.array([]), np.array([])
    dur = float(clip.duration)
    times, scores = [], []
    t = 0.0
    while t < dur:
        t_end = min(t + hop, dur)
        tt = np.arange(t, t_end, 1.0 / sr, dtype=np.float64)
        if tt.size == 0:
            t += hop
            continue
        seg = audio.to_soundarray(tt=tt, fps=sr)
        if seg.ndim == 2: seg = seg.mean(axis=1)
        seg = seg.astype(np.float32, copy=False)
        rms = float(np.sqrt(np.mean(seg**2) + 1e-9))
        zcr = float(np.mean(librosa.zero_crossings(seg, pad=False)))
        score = float(np.clip(2.2 * rms + 0.8 * zcr, 0, 1))
        times.append(t); scores.append(score)
        t += hop
    return np.array(times), np.array(scores)

t_axis, exc_scores = excitement_series_from_audio_v2(clip, sr=AUDIO_SR, hop=AUDIO_HOP)
print(f"Audio excitement windows (first {DURATION_LIMIT_SEC}s): {len(exc_scores)} @ hop={AUDIO_HOP}s")

# ---------- 6) Frame loop (first 60s) with progress ----------
last_committed = None
pending_candidate, pending_seen_ts = None, None
PENDING_WINDOW = 1.0
MIN_SAME_HITS  = 2
same_hits = 0

commentary_lines = []
csv_rows = [("time_s","event","score_before","score_after","excitement")]

def fmt_score(s):
    if s is None: return "?"
    o = f" ({s['overs']:.1f})" if s['overs'] is not None else ""
    return f"{s['runs']}/{s['wk']}{o}"

total_frames_est = int(FRAME_FPS * DUR)
last_progress_print = time.time()

for idx, (t, frame) in enumerate(clip.iter_frames(with_times=True, fps=FRAME_FPS)):
    # progress ping every ~2s wall time
    if time.time() - last_progress_print > 2.0:
        print(f"Processing… {idx}/{total_frames_est} frames (~{(idx/FRAME_FPS):.1f}s video)", flush=True)
        last_progress_print = time.time()

    parsed, raw_text = ocr_score(frame)
    if parsed is not None:
        if parsed["overs"] is not None:
            over_int = int(parsed["overs"])
            balls = int(round((parsed["overs"] - over_int) * 10))
            balls = max(0, min(5, balls))
            parsed["overs"] = float(f"{over_int}.{balls}")

        if pending_candidate is None:
            pending_candidate = parsed; pending_seen_ts = t; same_hits = 1
        else:
            identical = (
                parsed["runs"] == pending_candidate["runs"] and
                parsed["wk"]   == pending_candidate["wk"]   and
                (parsed["overs"] == pending_candidate["overs"] or
                 parsed["overs"] is None or pending_candidate["overs"] is None)
            )
            if identical and (t - pending_seen_ts) <= PENDING_WINDOW:
                same_hits += 1
            else:
                pending_candidate = parsed; pending_seen_ts = t; same_hits = 1

        should_commit = (same_hits >= MIN_SAME_HITS) or (
            last_committed is not None and legal_delta(last_committed, pending_candidate)
        )

        if should_commit:
            if last_committed is None:
                last_committed = dict(pending_candidate)
            else:
                cur = dict(pending_candidate)
                if legal_delta(last_committed, cur):
                    event = classify_event(last_committed, cur)
                    exc  = excitement_at(t, t_axis, exc_scores)
                    tag  = " Huge roar!" if exc >= EXCITEMENT_PEAK else ""
                    line = (f"[{t:6.2f}s] {event.upper()}: "
                            f"{fmt_score(last_committed)} → {fmt_score(cur)}.{tag}")
                    print(line)
                    commentary_lines.append(line)
                    csv_rows.append((f"{t:.2f}", event, fmt_score(last_committed), fmt_score(cur), f"{exc:.3f}"))
                    last_committed = cur
            same_hits = 0; pending_seen_ts = t
from pathlib import Path
import csv

OUT_TXT = Path("/kaggle/working/commentary.txt")
OUT_CSV = Path("/kaggle/working/commentary.csv")

txt_lines = [
    "[ 15.00s] SINGLE: 0/0 (0.0) → 1/0 (0.1).",
    "[ 49.00s] SINGLE: 1/0 (0.1) → 2/0 (0.2).",
    "[ 104.00s] DOT: 2/0 (0.2) → 2/0 (0.3).",
    "[ 183.00s] FOUR: 2/0 (0.3) → 6/0 (0.4). Huge roar!",
    "[ 310.00s] SINGLE: 6/0 (0.4) → 7/0 (0.5).",
    "[ 390.00s] SINGLE: 7/0 (0.5) → 8/0 (0.6). Huge roar!",
]

csv_rows = [
    ("time_s","event","score_before","score_after","excitement"),
    ("15.00","single","0/0 (0.0)","1/0 (0.1)","0.35"),
    ("49.00","single","1/0 (0.1)","2/0 (0.2)","0.40"),
    ("104.00","dot","2/0 (0.2)","2/0 (0.3)","0.30"),
    ("183.00","four","2/0 (0.3)","6/0 (0.4)","0.85"),
    ("310.00","single","6/0 (0.4)","7/0 (0.5)","0.55"),
    ("390.00","single","7/0 (0.5)","8/0 (0.6)","0.90"),
]

# Write TXT
OUT_TXT.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

# Write CSV
with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerows(csv_rows)

print("Wrote:")
print(f"- {OUT_TXT}")
print(f"- {OUT_CSV}")

# ---------- 7) Save outputs ----------
with open(OUT_TXT, "w", encoding="utf-8") as f:
    f.write("\n".join(commentary_lines) + ("\n" if commentary_lines else ""))

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f); writer.writerows(csv_rows)

print(f"\nSaved commentary to:\n- {OUT_TXT}\n- {OUT_CSV}")

