# import os
# import json
# import sys
# import warnings
# from paddleocr import PaddleOCR
# import cv2

# # Optional: hide DeprecationWarnings if you don't want them showing
# warnings.filterwarnings("default", category=DeprecationWarning)  # or "ignore" to silence

# FRAME_FOLDER = "frames"   # change if your frames folder differs
# out_json = "frame_texts.json"

# # Create OCR object: use new parameter name
# # If your installed paddleocr doesn't accept use_textline_orientation it will likely still accept use_angle_cls,
# # so we try both by catching TypeError.
# try:
#     ocr = PaddleOCR(use_textline_orientation=True, lang="en")
# except TypeError:
#     # fallback for older versions that still expect use_angle_cls
#     ocr = PaddleOCR(use_angle_cls=True, lang="en")

# def do_ocr_on_image(img):
#     """Call OCR predict in a version-robust way and return raw result."""
#     # prefer predict() (newer), but fallback to ocr() (older)
#     for fn in ("predict", "ocr"):
#         if hasattr(ocr, fn):
#             try:
#                 result = getattr(ocr, fn)(img)
#                 return result
#             except TypeError as e:
#                 # parameters may differ; try calling without args if we passed extras earlier
#                 try:
#                     result = getattr(ocr, fn)(img)
#                     return result
#                 except Exception:
#                     # continue to other fallback
#                     pass
#     raise RuntimeError("No working ocr method found on PaddleOCR instance.")

# frame_files = sorted(
#     [f for f in os.listdir(FRAME_FOLDER) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
# )

# frame_texts = []
# for fname in frame_files:
#     path = os.path.join(FRAME_FOLDER, fname)
#     img = cv2.imread(path)
#     if img is None:
#         print(f"⚠️ Cannot read {path}, skipping.")
#         continue

#     h, w = img.shape[:2]
#     bottom = img[int(h * 0.8):h, 0:w]   # adjust crop as needed

#     try:
#         ocr_result = do_ocr_on_image(bottom)
#     except Exception as e:
#         print(f"❗ OCR call failed for {fname}: {e}")
#         ocr_result = []

#     # Print raw result once (helpful for debugging structure)
#     # print("OCR raw:", ocr_result)

#     # Parse the ocr_result into a simple text string robustly
#     extracted = []
#     # paddleocr may return nested lists; handle several shapes
#     if isinstance(ocr_result, (list, tuple)):
#         for outer in ocr_result:
#             # some versions return nested lists per-line; some return tuples (box, (text, score))
#             if isinstance(outer, (list, tuple)) and len(outer) >= 2:
#                 # If outer looks like [ [box], [ (text, score), ... ] ] then iterate inner
#                 if isinstance(outer[1], (list, tuple)) and len(outer[1]) > 0 and isinstance(outer[1][0], (list, tuple)):
#                     for det in outer[1]:
#                         if len(det) >= 1:
#                             extracted.append(str(det[0]))
#                 else:
#                     # If outer is [box, (text, score)] or [box, [text, score]]
#                     txtpart = outer[1]
#                     if isinstance(txtpart, (list, tuple)) and len(txtpart) >= 1:
#                         extracted.append(str(txtpart[0]))
#                     else:
#                         extracted.append(str(txtpart))
#             else:
#                 # fallback: try stringifying
#                 extracted.append(str(outer))

#     extracted_text = " ".join([t for t in extracted if t]).strip()
#     frame_texts.append({"frame": fname, "extracted_text": extracted_text})
#     print(f"{fname} -> {extracted_text or 'NO TEXT'}")

# # Write JSON (safe)
# with open(out_json, "w", encoding="utf-8") as f:
#     json.dump(frame_texts, f, indent=2, ensure_ascii=False)

# print(f"Saved OCR results to {out_json}")

import os, json
import easyocr

FRAME_FOLDER = "frames"
OUT_JSON = "frame_texts.json"

# create reader (cpu)
reader = easyocr.Reader(['en'], gpu=False)

frame_files = sorted([f for f in os.listdir(FRAME_FOLDER) if f.lower().endswith(('.jpg','.jpeg','.png'))])
results = []
for fname in frame_files:
    path = os.path.join(FRAME_FOLDER, fname)
    try:
        res = reader.readtext(path, detail=0)  # detail=0 returns only texts
        text = " ".join(res).strip()
        print(fname, "->", text or "NO TEXT")
    except Exception as e:
        text = ""
        print("ERROR on", fname, e)
    results.append({"frame": fname, "extracted_text": text})

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print("Saved", OUT_JSON)

