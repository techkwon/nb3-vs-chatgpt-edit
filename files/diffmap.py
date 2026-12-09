"""Measure how much of a picture changed outside the area we asked to edit.

usage: python3 diffmap.py ORIGINAL EDITED OUT_PREFIX [--box x0,y0,x1,y1] [--thr 30]
  box: target area as fractions of width/height (the part that SHOULD change), padded by 2% each side.
Prints JSON: outside_pct (share of pixels outside the box that changed), inside_pct, mean_outside, size info.
Writes OUT_PREFIX-heat.png (changed pixels in red over a dimmed original, box drawn in cyan)
and OUT_PREFIX-mask.png (changed pixels white).
Both images are compared at the ORIGINAL's size (the edit is resized if needed) after a light blur,
so JPEG/re-encode noise below the threshold does not count as a change.
"""
import sys, json, argparse
import numpy as np
from PIL import Image, ImageFilter, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("orig"); ap.add_argument("edit"); ap.add_argument("out")
ap.add_argument("--box", default=None); ap.add_argument("--thr", type=int, default=30)
ap.add_argument("--pad", type=float, default=0.02)
ap.add_argument("--align", action="store_true", help="undo a whole-picture integer shift (phase correlation) before measuring")
a = ap.parse_args()

o = Image.open(a.orig).convert("RGB")
e0 = Image.open(a.edit).convert("RGB")
W, H = o.size
e = e0.resize((W, H), Image.LANCZOS) if e0.size != o.size else e0
shift = (0, 0)
gy = np.asarray(o.convert("L")).astype(float); ge = np.asarray(e.convert("L")).astype(float)
F = np.fft.fft2(gy) * np.conj(np.fft.fft2(ge)); r = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
sy, sx = np.unravel_index(r.argmax(), r.shape)
shift = (int(sx if sx < W // 2 else sx - W), int(sy if sy < H // 2 else sy - H))
if a.align and shift != (0, 0):
    e = Image.fromarray(np.roll(np.asarray(e), shift=(shift[1], shift[0]), axis=(0, 1)))
ob = np.asarray(o.filter(ImageFilter.GaussianBlur(1.5))).astype(int)
eb = np.asarray(e.filter(ImageFilter.GaussianBlur(1.5))).astype(int)
d = np.abs(ob - eb).max(axis=2)
ch = d > a.thr
if a.align and shift != (0, 0):  # rolled-in border rows/cols are not real content
    m = max(abs(shift[0]), abs(shift[1])) + 2
    ch[:m, :] = ch[-m:, :] = False; ch[:, :m] = ch[:, -m:] = False

inside = np.zeros((H, W), bool)
bx = None
if a.box:
    x0, y0, x1, y1 = [float(v) for v in a.box.split(",")]
    x0, y0, x1, y1 = max(0, x0 - a.pad), max(0, y0 - a.pad), min(1, x1 + a.pad), min(1, y1 + a.pad)
    bx = (int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H))
    inside[bx[1]:bx[3], bx[0]:bx[2]] = True
out_area = ~inside
res = {
    "orig_size": [W, H], "edit_size": list(e0.size),
    "aspect_changed": abs(e0.size[0] / e0.size[1] - W / H) > 0.01,
    "thr": a.thr, "shift_px": list(shift), "aligned": bool(a.align),
    "outside_pct": round(100 * ch[out_area].mean(), 2),
    "inside_pct": round(100 * ch[inside].mean(), 2) if inside.any() else None,
    "mean_outside": round(float(d[out_area].mean()), 2),
}
dim = (np.asarray(o).astype(float) * 0.35).astype(np.uint8)
heat = dim.copy()
heat[ch] = [255, 40, 60]
hi = Image.fromarray(heat)
if bx:
    ImageDraw.Draw(hi).rectangle(bx, outline=(60, 200, 245), width=max(2, W // 400))
hi.save(a.out + "-heat.png")
Image.fromarray((ch * 255).astype(np.uint8)).save(a.out + "-mask.png")
print(json.dumps(res, ensure_ascii=False))
