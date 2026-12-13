#!/usr/bin/env python3
"""Evaluate the embedded path model on real hurricane tracks: hide the last 5
points, feed the first 8, predict 4, compare against the erased truth.

Also writes competition-style practice CSVs (Time, Lat DMS, Lon DMS, Wind, Pressure)
for tab 2/3, like the data sheet the judges hand out.

Run: python3 evaluate.py [storm-list]   (dev-only; reads data/, needs numpy)
"""
import csv
import json
import math
import os
import random
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train  # reuse load_storms + feature layout

APP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hurricane_tracker.py")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_data")
HIST, FUT = 8, 4

NAUT_M = 1852.0


def load_model():
    src = open(APP_FILE, encoding="utf-8").read()
    blob = re.search(r"/\*MODEL_JSON_START\*/(.*?)/\*MODEL_JSON_END\*/", src, re.S).group(1)
    M = json.loads(blob)
    return {
        "W1": np.array(M["W1"]).reshape(M["hidden"], M["n_in"]).T,  # (n_in, hidden) for x @ W1
        "b1": np.array(M["b1"]),
        "W2": np.array(M["W2"]).reshape(len(M["osd"]), M["hidden"]).T,  # (hidden, 8) for h @ W2
        "b2": np.array(M["b2"]),
        "mu": np.array(M["mu"]), "sd": np.array(M["sd"]),
        "omu": np.array(M["omu"]), "osd": np.array(M["osd"]),
    }


def predict(model, rows):
    f = []
    for k in range(1, len(rows)):
        a, b = rows[k - 1], rows[k]
        f += [b[0] - a[0], b[1] - a[1], b[2] - a[2], b[3] - a[3], 0.0]
    lat, lon, wind, pres = rows[-1][:4]
    dLat = sum(r[0] for r in rows[1:]) - sum(r[0] for r in rows[:-1])
    dLat /= len(rows) - 1
    dLon = sum(r[1] for r in rows[1:]) - sum(r[1] for r in rows[:-1])
    dLon /= len(rows) - 1
    sp = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(rows, rows[1:])) / (len(rows) - 1)
    f += [lat, lon, wind, pres, 28.0, sp, math.atan2(dLon, dLat)]
    x = (np.array(f) - model["mu"]) / model["sd"]
    h = np.tanh(x @ model["W1"] + model["b1"])
    out = (h @ model["W2"] + model["b2"]) * model["osd"] + model["omu"]
    pts = []
    la, lo = rows[-1][0], rows[-1][1]
    for k in range(FUT):
        la += out[2 * k]
        lo += out[2 * k + 1]
        pts.append((la, lo))
    return pts


def nm(a, b):
    return math.hypot((a[0] - b[0]) * 60, (a[1] - b[1]) * 60 * math.cos(math.radians((a[0] + b[0]) / 2)))


def dms_hms(hemi, v):
    a = abs(v)
    d = int(a)
    m = int((a - d) * 60)
    s = round(((a - d) * 60 - m) * 60)
    if s == 60:
        m += 1
        s = 0
    if m == 60:
        m = 0
        d += 1
    return f"{d}°{m:02d}'{s:02d}\" {hemi}"


from datetime import datetime, timezone


def fmt_time(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M")


def write_csv(path, seg, times):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Time", "Latitude", "Longitude", "Wind Speed", "Pressure"])
        for row, t in zip(seg, times):
            w.writerow([fmt_time(t), dms_hms("N", row[0]), dms_hms("W", row[1]),
                        f"{round(row[2])} km/h", f"{round(row[3])} mb"])


def main():
    storms = []
    for name in train.IN_FILES:
        for arr, ts in train.load_storms(os.path.join(train.DATA_DIR, name)):
            if len(arr) >= HIST + FUT + 1:
                storms.append((name, arr, ts))
    rng = random.Random(int(sys.argv[1]) if len(sys.argv) > 1 else 7)
    rng.shuffle(storms)
    os.makedirs(OUT_DIR, exist_ok=True)
    model = load_model()
    tot_err, tot_pers = [], []
    for idx, (file, arr, ts) in enumerate(storms[:8]):
        i = rng.randint(HIST - 1, len(arr) - FUT - 1)  # window covers i-HIST+1 .. i+FUT
        seg = arr[i - HIST + 1 : i + 1 + FUT]  # 8+5 rows
        tseg = ts[i - HIST + 1 : i + 1 + FUT]
        first = list(seg[:HIST])
        truth = list(seg[HIST:])
        fc = predict(model, first)
        pers_lat, pers_lon = first[-1][0] - first[-2][0], first[-1][1] - first[-2][1]
        errs = [nm(p, t) for p, t in zip(fc, truth)]
        tot_err += errs
        print(f"\n=== {file.split('_')[1][:2]} storm {idx+1} (window @ {arr[i-1,0]:.2f}N {arr[i-1,1]:.2f}E) ===")
        print(f"{'step':<5}{'truth lat':<11}{'fc lat':<11}{'err nm':<8}{'truth lon':<11}{'fc lon':<11}")
        for k, t in enumerate(truth):
            e = errs[k]
            print(f"F{k+1:<4}{t[0]:<11.3f}{fc[k][0]:<11.3f}{e:<8.1f}{t[1]:<11.3f}{fc[k][1]:<11.3f}")
        write_csv(os.path.join(OUT_DIR, f"test_storm_{idx+1}.csv"), first, tseg[:HIST])
    err = np.array(tot_err)
    print(f"\nMEAN forecast error per step: {err.mean():.1f} nm ({err.mean()/60:.2f} deg)")
    print(f"max: {err.max():.1f} nm")

    # persistence baseline on the same segments
    storms2 = []
    for name in train.IN_FILES:
        for arr, ts in train.load_storms(os.path.join(train.DATA_DIR, name)):
            if len(arr) >= HIST + FUT + 1:
                storms2.append((name, arr, ts))
    rng.shuffle(storms2)
    perr = []
    for idx, (file, arr, ts) in enumerate(storms2[:8]):
        i = rng.randint(HIST - 1, len(arr) - FUT - 1)  # window covers i-HIST+1 .. i+FUT
        seg = arr[i - HIST + 1 : i + 1 + FUT]
        first = seg[:HIST]
        truth = seg[HIST:]
        dLa, dLo = first[-1][0] - first[-2][0], first[-1][1] - first[-2][1]
        la, lo = first[-1][:2]
        for k, t in enumerate(truth):
            la, lo = la + dLa, lo + dLo
            perr.append(nm((la, lo), t[:2]))
    p = np.array(perr)
    print(f"persistence MEAN error per step: {p.mean():.1f} nm ({p.mean()/60:.3f} deg)")
    print(f"\nCSVs written to {OUT_DIR}/ (load into tab 2; run tab 3 model, compare with the table above)")


if __name__ == "__main__":
    main()