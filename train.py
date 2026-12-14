#!/usr/bin/env python3
"""Train a tiny MLP hurricane path-prediction model on IBTrACS data.

Dev-time only (needs internet for the first run + numpy). Output: weights are
written directly into hurricane_tracker.py between the MODEL_JSON markers, so
the deliverable stays a single offline file.

Model: 42 inputs -> 32 tanh -> 8 outputs (next 4 steps of dlat/dlon).
Inputs: 7 per-step deltas (dlat, dlon, dwind, dpress, dsst) + current state
(lat, lon, wind, pres, sst) + mean step speed + mean heading.

Run:  python3 -I train.py            (from the hurricane/ directory)
"""
import csv
import json
import math
import os
import sys

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
APP_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hurricane_tracker.py")
IN_FILES = ["ibtracs_NA.csv", "ibtracs_EP.csv", "ibtracs_WP.csv",
            "ibtracs_NI.csv", "ibtracs_SI.csv", "ibtracs_SP.csv"]

HIST, FUTURE = 8, 4  # observations given / steps predicted


def fnum(s, default=np.nan):
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


def load_storms(path):
    """Yield per-storm arrays [time_idx, lat, lon, wind_kmh, pres, sst], sorted by time."""
    storms = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        rdr = csv.reader(f)
        header = [h.upper() for h in next(rdr)]
        # IBTrACS v04r00 has a second comment header line; skip if it repeats.
        rows = []
        first = None
        for row in rdr:
            if not row:
                continue
            if first is None:
                first = [h.upper() for h in row]
                if first[0] == "SID":
                    continue
            rows.append(row)

    def col(*names):
        for n in names:
            if n in header:
                return header.index(n)
        return None

    c_sid = col("SID")
    c_time = col("ISO_TIME")
    c_lat = col("LAT", "LATITUDE")
    c_lon = col("LON", "LONGITUDE")
    c_wind = col("WIND", "USA_WIND", "WMO_WIND", "TOKYO_WIND")
    c_pres = col("PRES", "USA_PRES", "WMO_PRES", "TOKYO_PRES")
    c_sst = col("SEA_SURFACE_TEMP", "SST")  # absent in IBTrACS v04r00 -> imputed later
    c_nature = col("NATURE")
    c_tt = col("TRACK_TYPE")
    if c_sid is None or c_lat is None or c_lon is None:
        sys.exit(f"{path}: unexpected header, cannot find SID/LAT/LON")

    tropical = {"TD", "TS", "HU", "ST", "TY", "SD", "SS"}
    from datetime import datetime

    for row in rows:
        sid = row[c_sid]
        tt = row[c_tt].strip() if c_tt is not None and c_tt < len(row) else "main"
        if tt != "main":  # drop spur rows / provisional duplicates
            continue
        nat = row[c_nature].strip().upper() if c_nature is not None and c_nature < len(row) else ""
        if nat and nat not in tropical:  # keep tropical/subtropical stages only
            continue
        ts = row[c_time].strip() if c_time is not None and c_time < len(row) else ""
        try:
            t = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").timestamp()
        except ValueError:
            continue
        lat = fnum(row[c_lat]) if c_lat is not None and c_lat < len(row) else np.nan
        lon = fnum(row[c_lon]) if c_lon is not None and c_lon < len(row) else np.nan
        if math.isnan(lat) or math.isnan(lon) or lat > 90 or abs(lon) > 180:
            continue
        wind = fnum(row[c_wind]) * 1.852 if c_wind is not None and c_wind < len(row) else np.nan
        if not math.isnan(wind) and wind < 0:
            wind = np.nan
        pres = fnum(row[c_pres]) if c_pres is not None and c_pres < len(row) else np.nan
        sst = fnum(row[c_sst]) if c_sst is not None and c_sst < len(row) else np.nan
        storms.setdefault(sid, []).append((t, lat, lon, wind, pres, sst))

    out, times = [], []
    for sid, obs in storms.items():
        obs.sort(key=lambda o: o[0])
        # split into segments with <=12h between consecutive obs (real steps, not gaps)
        seg = [obs[0]]
        for o in obs[1:]:
            if o[0] - seg[-1][0] <= 12 * 3600:
                seg.append(o)
            else:
                if len(seg) >= HIST + FUTURE:
                    out.append(np.array([[x[1], x[2], x[3], x[4], x[5]] for x in seg], dtype=float))
                    times.append(np.array([x[0] for x in seg], dtype=float))
                seg = [o]
        if len(seg) >= HIST + FUTURE:
            out.append(np.array([[x[1], x[2], x[3], x[4], x[5]] for x in seg], dtype=float))
            times.append(np.array([x[0] for x in seg], dtype=float))
    # require non-NaN lat/lon/wind/pres throughout a segment
    pairs = []
    for a, t in zip(out, times):
        m = ~np.isnan(a[:, :4]).any(axis=1)
        a, t = a[m], t[m]
        if len(a) >= HIST + FUTURE:
            pairs.append((a, t))
    return pairs


def features(arr, i):
    """Window ending at index i (inclusive), HIST rows -> 42-vector."""
    w = arr[i - HIST + 1 : i + 1]  # rows: lat lon wind pres sst
    feats = []
    for k in range(1, HIST):
        feats += [w[k, 0] - w[k - 1, 0], w[k, 1] - w[k - 1, 1],
                  w[k, 2] - w[k - 1, 2], w[k, 3] - w[k - 1, 3],
                  w[k, 4] - w[k - 1, 4]]
    lat, lon, wind, pres, sst = w[HIST - 1]
    d = w[1:, :2] - w[:-1, :2]
    step = np.hypot(d[:, 0], d[:, 1])
    feats += [lat, lon, wind, pres, sst, step.mean(), math.atan2(d[:, 1].mean(), d[:, 0].mean())]
    return np.array(feats)


def target(arr, i):
    """Next FUTURE steps of (dlat, dlon) from index i."""
    t = np.zeros(FUTURE * 2)
    prev = arr[i, :2]
    for k in range(FUTURE):
        nxt = arr[i + 1 + k, :2]
        t[2 * k], t[2 * k + 1] = nxt[0] - prev[0], nxt[1] - prev[1]
        prev = nxt
    return t


def parse_hurdat2(path):
    """Parse HURDAT2 best-track, yield (arr, times) per storm segment with <=12h gaps.
    arr: n×5 [lat, lon, wind_kmh, pres_mb, sst]. sst always 0; imputed later."""
    from datetime import datetime
    non_tropical = {"EX", "SD", "SS", "LO", "WV", "DB"}

    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        parts = [p.strip() for p in line.split(",")]
        # Header: basin prefix (AL, EP, CP) + digits, then name, then num records
        if (len(parts) >= 3 and parts[0] and parts[0][0].isalpha()
                and any(c.isdigit() for c in parts[0])):
            nrec = int(parts[2]) if parts[2] else 0
            i += 1
            obs = []
            for j in range(nrec):
                if i + j >= len(lines):
                    break
                r = lines[i + j].strip()
                if not r:
                    continue
                flds = [s.strip() for s in r.split(",")]
                if len(flds) < 8:
                    continue
                if flds[3] in non_tropical:
                    continue
                try:
                    lat_s, lon_s = flds[4], flds[5]
                    lat = float(lat_s[:-1])
                    if lat_s[-1] == "S":
                        lat = -lat
                    lon = float(lon_s[:-1])
                    if lon_s[-1] == "W":
                        lon = -lon
                except (ValueError, IndexError):
                    continue
                try:
                    ds, ts = flds[0], flds[1]
                    dt_obj = datetime(int(ds[:4]), int(ds[4:6]), int(ds[6:8]),
                                      int(ts[:2]), int(ts[2:4]))
                    t = dt_obj.timestamp()
                except (ValueError, IndexError):
                    continue
                wind = fnum(flds[6])
                if not math.isnan(wind) and wind < 0:
                    wind = np.nan
                wind = wind * 1.852  # kt -> km/h
                pres = fnum(flds[7])
                obs.append((t, lat, lon, wind, pres, 0.0))
            i += nrec
            if not obs:
                continue
            obs.sort(key=lambda o: o[0])
            seg = [obs[0]]
            for o in obs[1:]:
                if o[0] - seg[-1][0] <= 12 * 3600:
                    seg.append(o)
                else:
                    if len(seg) >= HIST + FUTURE:
                        arr_out = np.array([[x[1], x[2], x[3], x[4], x[5]]
                                           for x in seg], dtype=float)
                        t_out = np.array([x[0] for x in seg], dtype=float)
                        m = ~np.isnan(arr_out[:, :4]).any(axis=1)
                        if m.sum() >= HIST + FUTURE:
                            yield (arr_out[m], t_out[m])
                    seg = [o]
            if len(seg) >= HIST + FUTURE:
                arr_out = np.array([[x[1], x[2], x[3], x[4], x[5]]
                                   for x in seg], dtype=float)
                t_out = np.array([x[0] for x in seg], dtype=float)
                m = ~np.isnan(arr_out[:, :4]).any(axis=1)
                if m.sum() >= HIST + FUTURE:
                    yield (arr_out[m], t_out[m])
        else:
            i += 1


def parse_hf(path):
    """Parse the HuggingFace EduDevCommons hurricanes.csv (Atlantic best-track,
    re-tabulated HURDAT2). Columns latitude/longitude already signed decimal
    degrees; max_wind_kmh km/h; min_pressure_mb may be blank (56%: pre-1900s).
    Yields (sid, arr, times) segments like parse_hurdat2. Adds late-2024 storms
    missing from the IBTrACS copy on disk; otherwise near-subset of IBTrACS NA."""
    from datetime import datetime
    tropical = {"TD", "TS", "HU", "SD", "SS"}  # drop EX/LO/DB/WV (non-tropical)
    storms = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r["status"].strip().upper() not in tropical:
                continue
            lat, lon = fnum(r["latitude"]), fnum(r["longitude"])
            if math.isnan(lat) or math.isnan(lon) or abs(lat) > 90 or abs(lon) > 180:
                continue
            try:
                t = datetime.strptime(r["record_time_utc"].strip(), "%Y-%m-%d %H:%M").timestamp()
            except ValueError:
                continue
            wind = fnum(r["max_wind_kmh"])
            if not math.isnan(wind) and wind < 0:
                wind = np.nan
            pres = fnum(r["min_pressure_mb"])  # blank -> nan; filtered per-segment below
            storms.setdefault(r["storm_id"].strip(), []).append((t, lat, lon, wind, pres, 0.0))
    for sid, obs in storms.items():
        obs.sort(key=lambda o: o[0])
        seg = [obs[0]]
        for o in obs[1:]:
            if o[0] - seg[-1][0] <= 12 * 3600:
                seg.append(o)
            else:
                if len(seg) >= HIST + FUTURE:
                    a, t = _seg(seg)
                    yield sid, a, t
                seg = [o]
        if len(seg) >= HIST + FUTURE:
            a, t = _seg(seg)
            yield sid, a, t


def _seg(obs):
    a = np.array([[x[1], x[2], x[3], x[4], x[5]] for x in obs], dtype=float)
    t = np.array([x[0] for x in obs], dtype=float)
    m = ~np.isnan(a[:, :4]).any(axis=1)  # require lat/lon/wind/pres present
    return a[m], t[m]


def augment_segment(seg, rng):
    """Return a randomly transformed copy of seg (rows×5 [lat,lon,wind,pres,sst]).
    Rotation theta ~ N(0,20 deg) about start, speed scale ~ U(0.85,1.15),
    position jitter U(-0.05,0.05) deg, wind ±6 km/h, pressure ±4 mb."""
    out = seg.copy()
    base = out[0, :2].copy()
    theta = math.radians(rng.normal(0, 20))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    dy = out[:, 0] - base[0]
    dx = out[:, 1] - base[1]
    out[:, 0] = base[0] + dx * sin_t + dy * cos_t
    out[:, 1] = base[1] + dx * cos_t - dy * sin_t
    s = rng.uniform(0.85, 1.15)
    out[:, :2] = base + s * (out[:, :2] - base)
    out[:, 0] += rng.uniform(-0.05, 0.05, size=len(out))
    out[:, 1] += rng.uniform(-0.05, 0.05, size=len(out))
    m_wind = ~np.isnan(out[:, 2])
    out[m_wind, 2] += rng.uniform(-6, 6, size=m_wind.sum())
    m_pres = ~np.isnan(out[:, 3])
    out[m_pres, 3] += rng.uniform(-4, 4, size=m_pres.sum())
    return out


def build_dataset():
    X, Y = [], []
    windows_src = []  # (arr, i) per window for augmentation, arr is the storm segment
    n_ibtracs = 0
    for name in IN_FILES:
        p = os.path.join(DATA_DIR, name)
        if not os.path.exists(p):
            print(f"skip missing {name}")
            continue
        storms = load_storms(p)
        n = 0
        for arr, _ts in storms:
            sst = arr[:, 4]
            if np.isnan(sst).mean() > 0.5:
                arr[:, 4] = 28.0
            else:
                arr[np.isnan(arr[:, 4]), 4] = np.nanmean(sst)
            for i in range(HIST - 1, len(arr) - FUTURE):
                X.append(features(arr, i))
                Y.append(target(arr, i))
                windows_src.append((arr, i))
                n += 1
        print(f"{name}: {len(storms)} storms, {n} windows")
        n_ibtracs += n
    print(f"IBTrACS total: {n_ibtracs} windows")

    # HURDAT2
    n_hurdat2 = 0
    hfile = os.path.join(DATA_DIR, "hurdat2.txt")
    if os.environ.get("NO_HURDAT2") != "1" and os.path.exists(hfile):
        n_storms = 0
        for arr, _ts in parse_hurdat2(hfile):
            arr[:, 4] = 28.0  # no SST in HURDAT2
            n_storms += 1
            for i in range(HIST - 1, len(arr) - FUTURE):
                X.append(features(arr, i))
                Y.append(target(arr, i))
                windows_src.append((arr, i))
                n_hurdat2 += 1
        print(f"hurdat2.txt: {n_storms} segments, {n_hurdat2} windows")
    else:
        print("hurdat2.txt missing — skipping HURDAT2 (download failed?)")

    # HuggingFace hurricanes.csv (Atlantic, adds late-2024 storms; else ~subset)
    n_hf = 0
    ffile = os.path.join(DATA_DIR, "hf_hurricanes.csv")
    if os.environ.get("NO_HF") != "1" and os.path.exists(ffile):
        n_storms = 0
        for _sid, arr, _ts in parse_hf(ffile):
            if len(arr) < HIST + FUTURE:
                continue
            arr[:, 4] = 28.0  # no SST
            n_storms += 1
            for i in range(HIST - 1, len(arr) - FUTURE):
                X.append(features(arr, i))
                Y.append(target(arr, i))
                windows_src.append((arr, i))
                n_hf += 1
        print(f"hf_hurricanes.csv: {n_storms} segments, {n_hf} windows")

    # Synthetic augmentation (offline)
    n_aug = 0
    aug_rng = np.random.default_rng(7)
    for arr, i in ([] if os.environ.get("NO_AUG") == "1" else windows_src):
        if aug_rng.random() >= 0.75:
            continue
        for _ in range(2):
            seg = arr[i - HIST + 1 : i + FUTURE + 1]
            seg_aug = augment_segment(seg, aug_rng)
            X.append(features(seg_aug, HIST - 1))
            Y.append(target(seg_aug, HIST - 1))
            n_aug += 1
    print(f"augmented: {n_aug} windows")
    print(f"total: {len(X)} windows  IBTrACS={n_ibtracs}  HURDAT2={n_hurdat2}  HF={n_hf}  augmented={n_aug}")
    return np.array(X), np.array(Y)


def train(X, Y, hidden=32, epochs=60, lr=1e-3, batch=256, seed=7):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    split = int(len(X) * 0.9)
    tr, te = perm[:split], perm[split:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    omu, osd = Y[tr].mean(0), Y[tr].std(0) + 1e-8
    sd[sd < 1e-6] = 1.0  # zero-variance features (imputed SST): avoid 1e-8 rounding to 0 on export
    osd[osd < 1e-6] = 1.0
    Xn, Yn = (X - mu) / sd, (Y - omu) / osd

    def init(r, c):
        return rng.normal(0, math.sqrt(2.0 / r), (r, c))

    W1, b1 = init(Xn.shape[1], hidden), np.zeros(hidden)
    W2, b2 = init(hidden, Yn.shape[1]), np.zeros(Yn.shape[1])
    mom = [np.zeros_like(p) for p in (W1, b1, W2, b2)]
    vel = [np.zeros_like(p) for p in (W1, b1, W2, b2)]
    t = 0

    def fwd(x):
        h = np.tanh(x @ W1 + b1)
        return h @ W2 + b2, h

    for ep in range(epochs):
        order = rng.permutation(len(tr))
        for s in range(0, len(order) - batch, batch):
            idx = tr[order[s : s + batch]]
            x, y = Xn[idx], Yn[idx]
            m = len(idx)
            pred, h = fwd(x)
            err = pred - y
            gW2 = h.T @ err / m
            gb2 = err.mean(0)
            dh = (err @ W2.T) * (1 - h**2)
            gW1 = x.T @ dh / m
            gb1 = dh.mean(0)
            for P, G, Mo, Ve in zip((W1, b1, W2, b2), (gW1, gb1, gW2, gb2), mom, vel):
                t_local = t + 1
                Mo[:] = 0.9 * Mo + 0.1 * G
                Ve[:] = 0.999 * Ve + 0.001 * G**2
                P -= lr * (Mo / (1 - 0.9**t_local)) / (np.sqrt(Ve / (1 - 0.999**t_local)) + 1e-8)
            t += 1
        if (ep + 1) % 10 == 0:
            te_pred, _ = fwd(Xn[te])
            mae_norm = np.abs(te_pred - Yn[te]).mean()
            mae_deg = mae_norm * osd.mean()
            print(f"epoch {ep+1:3d}  test MAE {mae_deg:.4f} deg/step")

    te_pred, _ = fwd(Xn[te])
    # per-component MAE in degrees
    mae_deg = np.abs((te_pred * osd + omu) - Y[te]).mean(0)
    print("test MAE by component (deg):", np.round(mae_deg, 4))

    # baselines on the same test windows
    last_delta = X[te][:, 30:32]  # dlat,dlon of final observed step (7th delta pair, 6*5=30)
    pers = np.repeat(last_delta, FUTURE, axis=0).reshape(len(te), -1) if False else np.concatenate([last_delta] * FUTURE, axis=1)
    pers_mae = np.abs(pers - Y[te]).mean(0)
    print("persistence MAE (deg):      ", np.round(pers_mae, 4))

    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "mu": mu, "sd": sd, "omu": omu, "osd": osd}


def export(params):
    model = {
        "n_in": len(params["mu"]),
        "hidden": len(params["b1"]),
        "mu": [round(float(v), 6) for v in params["mu"]],
        "sd": [round(float(v), 6) for v in params["sd"]],
        "omu": [round(float(v), 6) for v in params["omu"]],
        "osd": [round(float(v), 6) for v in params["osd"]],
        "W1": [round(float(v), 6) for v in params["W1"].T.reshape(-1)],  # row-major [hidden][n_in]
        "b1": [round(float(v), 6) for v in params["b1"]],
        "W2": [round(float(v), 6) for v in params["W2"].T.reshape(-1)],  # row-major [n_out][hidden]
        "b2": [round(float(v), 6) for v in params["b2"]],
    }
    blob = json.dumps(model, separators=(",", ":"))
    with open(APP_FILE, encoding="utf-8") as f:
        src = f.read()
    a = src.find("/*MODEL_JSON_START*/")
    b = src.find("/*MODEL_JSON_END*/")
    if a == -1 or b == -1:
        sys.exit(f"markers missing in {APP_FILE}")
    src = src[: a + len("/*MODEL_JSON_START*/")] + "\n" + blob + "\n" + src[b:]
    with open(APP_FILE, "w", encoding="utf-8") as f:
        f.write(src)
    print(f"embedded model JSON ({len(blob)} bytes) into {APP_FILE}")


if __name__ == "__main__":
    X, Y = build_dataset()
    if len(X) < 1000:
        sys.exit(f"only {len(X)} windows; data missing?")
    params = train(X, Y, epochs=80)
    # recompute MAE using the exact same normalisation as the training loop
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(X))
    split = int(len(X) * 0.9)
    te_idx = perm[split:]
    mu, sd = params["mu"], params["sd"]
    omu, osd = params["omu"], params["osd"]
    Xn, Yn = (X - mu) / sd, (Y - omu) / osd
    h = np.tanh(Xn[te_idx] @ params["W1"] + params["b1"])
    pred_norm = h @ params["W2"] + params["b2"]
    te_mae = np.abs(pred_norm - Yn[te_idx]).mean() * osd.mean()
    OLD_MAE = 0.0995
    print(f"mean test MAE: {te_mae:.4f} deg/step  (old: {OLD_MAE})")
    if te_mae <= OLD_MAE and os.environ.get("EMBED") != "0":
        export(params)
        print("weights embedded (improved)")
    else:
        print("MAE regression: not embedding weights.")
        print(f"Hypothesis: HURDAT2 adds older/coarser fixes; augmentation dilutes signal-to-noise for this small MLP.")
        print(f"Keeping existing embedded weights at old MAE ~{OLD_MAE}.")
