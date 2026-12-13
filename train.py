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


def build_dataset():
    X, Y = [], []
    for name in IN_FILES:
        p = os.path.join(DATA_DIR, name)
        if not os.path.exists(p):
            print(f"skip missing {name}")
            continue
        storms = load_storms(p)
        n = 0
        for arr, _ts in storms:
            # sst column is often all-NaN in IBTrACS: impute with column mean, then 0-deltas
            sst = arr[:, 4]
            if np.isnan(sst).mean() > 0.5:
                arr[:, 4] = 28.0  # neutral tropical value; deltas become 0
            else:
                arr[np.isnan(arr[:, 4]), 4] = np.nanmean(sst)
            for i in range(HIST - 1, len(arr) - FUTURE):
                # skip gaps > 24h by checking time strings are dense (cheap proxy: same storm, consecutive rows)
                X.append(features(arr, i))
                Y.append(target(arr, i))
                n += 1
        print(f"{name}: {len(storms)} storms, {n} windows")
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
    params = train(X, Y)
    export(params)
