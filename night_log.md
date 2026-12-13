# Night log — autonomous improvement session (2026-12-14, ~01:00 → morning)

Mode: user asleep. Everything below ran without questions, per the standing brief:
retest until green, more data against overfitting, model+UX improvements from
self-questioning, revertable via git, every decision logged with its why.

## 00:00 — State on entry

- App `hurricane_tracker.py`: 3 tabs, selftest 27/27. Fixed during the day: label-input
  focus kill (table rebuilt per keystroke), collinear-calibration garbage fit (eigenvalue
  guard rejects near-collinear clicks), model inference NaN (zero-variance SST feature ->
  sd clamped at export), quadratic-fallback replaced by damped persistence (quadratic
  diverged on recurving tracks).
- Model: MLP 42->32->8 trained on IBTrACS v04r00 all 6 basins (~145k windows), test MAE
  0.052..0.143 deg/step, beats persistence.
- Eval harness: `evaluate.py` masks last 5 points of 8 real storms; model mean error
  19.9 nm vs persistence 24.4 nm (per-step across F1-F4). CSVs 8 rows each, real times.
- NASA: `nasa_data.py` enriches eval CSVs with MERRA-2 (POWER API, works) + MUR SST
  (PODAAC/NOAA ERDDAP unreachable from this network -> SST blank + fallback note).
  SSL fix: framework Python has no CA bundle; SSL_CERT_FILE=/etc/ssl/cert.pem.
  Bug fixed earlier: load_storms timeline/NaN filtering misaligned -> empty CSV rows.

## Plan for the night (order matters; recorded here so morning-me can diff intent vs result)

1. App hardening batch (timer, 5' tolerance ring, scale bar, localStorage state,
   ?eval=<csv> selftest, zoom readout). Why: demo runs under a 15-min clock, one
   browser session; resilience and judge-facing polish score marks.
2. Data: delegate HURDAT2 loader + synthetic augmentation to an opus-tier coding agent;
   delegate dataset research + model design review to fable-tier agents (read-only).
   Why: user asked for Opus on code, Mythos-class on reasoning; parallel independent work.
3. Merge data, retrain, compare MAE, keep best weights embedded into the single file.
4. Implement the highest-value review findings.
5. Full retest (selftest across every eval CSV), log, commit each milestone.

Decisions logged as they happen, below.