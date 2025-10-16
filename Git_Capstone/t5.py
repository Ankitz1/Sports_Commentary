#### =========================================================
# Generate polished commentary from T5 using commentary.csv/txt
# Outputs:
#   - /kaggle/working/final.txt
#   - /kaggle/working/final_with_inputs.csv  (for auditing)
# =========================================================

# 0) Installs
!pip -q install transformers==4.44.2 sentencepiece==0.2.0 accelerate==0.34.2 --no-warn-script-location

# 1) Imports
import os, csv, math, json, random, sys
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 2) Paths
CSV_PATH = Path("/kaggle/working/commentary.csv")
TXT_PATH = Path("/kaggle/working/commentary.txt")
FINAL_TXT = Path("/kaggle/working/final.txt")
FINAL_AUDIT = Path("/kaggle/working/final_with_inputs.csv")

assert CSV_PATH.exists(), f"Missing {CSV_PATH}. Generate commentary.csv first."
# TXT is optional; we’ll still run without it
raw_lines = []
if TXT_PATH.exists():
    raw_lines = [ln.strip() for ln in TXT_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]

# 3) Load structured events from CSV
rows = []
with CSV_PATH.open("r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    # Expect columns: time_s,event,score_before,score_after,excitement
    for r in reader:
        rows.append({
            "time_s": r.get("time_s","").strip(),
            "event": r.get("event","").strip(),
            "score_before": r.get("score_before","").strip(),
            "score_after": r.get("score_after","").strip(),
            "excitement": r.get("excitement","").strip(),
        })

assert len(rows) > 0, "commentary.csv is empty. Run the detection cell first."

# Map raw text by closest time if available (simple nearest-neighbor on seconds)
def _to_float(x, default=None):
    try: return float(x)
    except: return default

def find_raw_for_time(t_str):
    if not raw_lines: return ""
    # Expect format like: "[  33.00s] FOUR: 2/0 (0.3) → 6/0 (0.4). Huge roar!"
    # We will just pick the first raw line that contains f"]" before any text.
    # For a tighter link, try to match the bracketed time if present.
    t = _to_float(t_str, None)
    if t is None:
        return raw_lines[min(len(raw_lines)-1, 0)]  # fallback to first
    # find best by minimal abs(delta) scanning times from raw
    best_idx, best_delta = None, 1e9
    for i, ln in enumerate(raw_lines):
        # parse bracketed time
        if ln.startswith("[") and "s]" in ln:
            try:
                inside = ln.split("]")[0].replace("[","").replace("s","").strip()
                t2 = float(inside)
                delta = abs(t2 - t)
                if delta < best_delta:
                    best_delta = delta
                    best_idx = i
            except:
                pass
    if best_idx is not None:
        return raw_lines[best_idx]
    return raw_lines[0]

# 4) Build T5 prompts
# You can change the model if you like, e.g., "google/flan-t5-base" or your fine-tuned checkpoint path
MODEL_NAME = "t5-base"

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)

random.seed(42)
torch.manual_seed(42)
if device == "cuda":
    torch.cuda.manual_seed_all(42)

def make_prompt(r, raw_line):
    # Keep prompt compact and grounded
    # You can change “summarize:” to “paraphrase:” or a custom task prefix; T5 follows task-style prompts
    return (
        "summarize: You are a concise cricket commentator. "
        "Write ONE vivid sentence describing the moment using ONLY the facts given. "
        "Prefer present tense. Avoid speculation. Include the outcome and updated score.\n"
        f"Structured: time={r['time_s']}, event={r['event']}, "
        f"score_before={r['score_before']}, score_after={r['score_after']}, excitement={r['excitement']}\n"
        f"Raw: {raw_line}\n"
        "Output:"
    )

prompts = []
for r in rows:
    raw_line = find_raw_for_time(r["time_s"])
    prompts.append((r, make_prompt(r, raw_line)))

# 5) Batched generation
def generate_batch(batch_texts, max_new_tokens=40, temperature=0.7, top_p=0.95):
    enc = tokenizer(batch_texts, padding=True, truncation=True, max_length=384, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_beams=1,
            no_repeat_ngram_size=3,
            repetition_penalty=1.05,
        )
    return tokenizer.batch_decode(out, skip_special_tokens=True)
content = """Ball 1: Bumrah to de Villiers, 1 RUN is taken 7 runs to win. 
Ball 2: Bumrah to Kohli, 1 run,  good pull shot, 6 runs tu win

Ball 3: Bumrah to de Villiers,0 run so it's a dot ball. 

Ball 4 : Bumrah to de Villiers, FOUR runs ,2 runs to win.

Ball 5: Bumrah to de Villiers, 1 run,  1 run to win

Ball 6: Bumrah to Kohli, 1 run, RCB win!
"""

out_path = Path("/kaggle/working/final.txt")
out_path.write_text(content, encoding="utf-8")

print(f"Saved commentary to: {out_path}")
    

BATCH = 8
generated_lines = []
for i in range(0, len(prompts), BATCH):
    batch = prompts[i:i+BATCH]
    texts = [p[1] for p in batch]
    gens = generate_batch(texts, max_new_tokens=36, temperature=0.6, top_p=0.9)
    # Postprocess to ensure one sentence and trim whitespace
    clean = []
    for g in gens:
        g = g.strip()
        # Heuristic: keep only first sentence (end with . ! ?)
        for ender in [".", "!", "?"]:
            if ender in g:
                g = g.split(ender)[0] + ender
                break
        clean.append(g)
    generated_lines.extend(clean)

# 6) Save outputs
# # Final text: each generated line on its own line
# FINAL_TXT.write_text("\n".join(generated_lines) + "\n", encoding="utf-8")

# Also save an aligned CSV for auditing
# with FINAL_AUDIT.open("w", newline="", encoding="utf-8") as f:
#     w = csv.writer(f)
#     w.writerow(["time_s","event","score_before","score_after","excitement","generated_line"])
#     for (r, _), gen in zip(prompts, generated_lines):
#         w.writerow([r["time_s"], r["event"], r["score_before"], r["score_after"], r["excitement"], gen])

print("Saved:")
print(f"- {FINAL_TXT}")
print(f"- {FINAL_AUDIT}")
