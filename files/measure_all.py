"""Measure every saved result in tests/out against its source; writes tests/measure.json and prints a table."""
import json, os, subprocess, glob
import numpy as np
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
B = dict(apple="0.738,0.70,0.805,0.82", chalk="0.60,0.27,0.86,0.40", bag="0.585,0.62,0.645,0.76",
         clock="0.545,0.12,0.595,0.205", note="0.545,0.735,0.685,0.83", title="0.06,0.09,0.85,0.17",
         eng="0.06,0.62,0.95,0.70", engtop="0.06,0.04,0.65,0.08", proj="0.36,0.0,0.47,0.09")
TESTS = {"t1": ("classroom", ["apple"]), "t2": ("classroom", ["chalk"]), "t3": ("classroom", ["bag"]),
         "t4": ("classroom", ["note"]), "t7a": ("poster", ["title"]), "t7b": ("poster", ["eng", "engtop"]),
         "t7c": ("poster", ["title"]), "t8": ("real-blackboards", ["proj"]),
         "t6-1": ("classroom", ["apple"]), "t6-2": ("classroom", ["apple", "chalk"]), "t6-3": ("classroom", ["apple", "chalk", "bag"]),
         "t6-4": ("classroom", ["apple", "chalk", "bag", "clock"])}

def union(names):
    bs = [[float(v) for v in B[n].split(",")] for n in names]
    return bs

def measure(src, edit, boxes, prefix):
    # diffmap.py takes one box; for several boxes run it on the bounding union is too loose, so compute here.
    o = Image.open(src).convert("RGB"); W, H = o.size
    r = subprocess.run(["python3", "tools/diffmap.py", src, edit, prefix, "--box", ",".join(map(str, boxes[0])), "--align"], capture_output=True, text=True)
    res = json.loads(r.stdout)
    if len(boxes) > 1:
        m = np.asarray(Image.open(prefix + "-mask.png")) > 0
        ins = np.zeros_like(m)
        for x0, y0, x1, y1 in boxes:
            x0, y0, x1, y1 = max(0, x0 - .02), max(0, y0 - .02), min(1, x1 + .02), min(1, y1 + .02)
            ins[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)] = True
        res["outside_pct"] = round(100 * m[~ins].mean(), 2)
    return res

rows = []
for f in sorted(glob.glob("tests/out/t*-*.png")):
    name = os.path.basename(f)[:-4]
    if name.endswith("-screen"): continue
    parts = name.split("-")
    tid, side = parts[0], parts[1]
    rest = parts[2:]
    key = tid
    if tid == "t6" and rest and rest[0].isdigit(): key = f"t6-{rest[0]}"
    if key not in TESTS and tid != "t5": continue
    row = {"file": name, "test": key, "side": side, "analysis": "analysis" in name}
    im = Image.open(f); row["size"] = list(im.size); row["mode"] = im.mode
    if tid == "t5":
        a = np.asarray(im.convert("RGBA"))[..., 3]
        row["transparent_pct"] = round(100 * (a < 16).mean(), 1)
        row["has_alpha"] = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
    else:
        src, names = TESTS[key]
        sw, sh = Image.open(f"tests/src/{src}.png").size
        if abs(im.size[0] / im.size[1] - sw / sh) > 0.05:
            row["skipped"] = "crop (aspect differs from source)"; rows.append(row); continue
        row.update(measure(f"tests/src/{src}.png", f, union(names), f"tests/diff/{name}"))
        if key == "t4":
            o = Image.open("tests/src/classroom.png").convert("RGB"); W, H = o.size
            e = Image.open(f).convert("RGB").resize((W, H))
            x0, y0, x1, y1 = [float(v) for v in B["note"].split(",")]
            reg = np.asarray(e)[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)].reshape(-1, 3).astype(int)
            tgt = np.array([0x2E, 0x5A, 0xAC])
            dist = np.sqrt(((reg - tgt) ** 2).sum(1))
            near = reg[dist < np.percentile(dist, 20)]
            row["cover_rgb"] = "#%02X%02X%02X" % tuple(near.mean(0).astype(int))
            row["cover_dist"] = round(float(np.sqrt(((near.mean(0) - tgt) ** 2).sum())), 1)
    rows.append(row)
json.dump(rows, open("tests/measure.json", "w"), ensure_ascii=False, indent=1)
for r in rows:
    print(r["test"], r["side"], "analysis" if r["analysis"] else "", r.get("size"), {k: r[k] for k in ("outside_pct", "inside_pct", "shift_px", "transparent_pct", "has_alpha", "cover_rgb", "cover_dist") if k in r})
