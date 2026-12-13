#!/usr/bin/env python3
"""Enrich the evaluate.py test CSVs with NASA weather data.

For each of the 8 data points of each eval storm:
  - NASA POWER (MERRA-2 reanalysis), public REST API: T2M, WS50M, PS, precip.
  - NASA MUR SST (1 km GHRSST), via ERDDAP griddap CSV subsetting.
Writes test_storm_<n>_nasa.csv: the competition sheet shape (Time, Latitude,
Longitude, Wind Speed, Pressure, SST oC), plus prints the weather table.

SST may be unreachable on some networks (PO.DAAC/NOAA ERDDAP hosts); the script
then leaves SST blank and names the working URL to run from a full-access
network.  Run: python3 nasa_data.py   (needs internet; dev tool only)
"""
import csv
import glob
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

if os.path.exists("/etc/ssl/cert.pem"):  # framework Pythons lack a CA bundle
    os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/cert.pem")

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(HERE, "eval_data")
POWER = ("https://power.larc.nasa.gov/api/temporal/daily/point?parameters="
         "PS,WS50M,T2M,PRECTOTCORR&community=RE&format=JSON"
         "&longitude={lon}&latitude={lat}&start={d}&end={d}")
MUR_HOSTS = ["https://podaac-tools.jpl.nasa.gov", "https://coastwatch.pfeg.noaa.gov",
             "https://upwell.pfeg.noaa.gov"]


def get(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": "ROV-hurricane-dev/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", "replace")


def power_row(lat, lon, day):
    """MERRA-2 for a point/day: return (t2m C, ws50m m/s, ps mb, precip mm) or None."""
    p = urllib.parse.urlencode({})
    url = POWER.format(lat=lat, lon=lon, d=day) + p
    j = json.loads(get(url))
    prm = j["properties"]["parameter"]
    ps = prm.get("PS", {}).get(day)
    if ps is None or ps == -999.0:
        return None
    return (prm["T2M"][day], prm["WS50M"][day], ps * 10.0, prm["PRECTOTCORR"][day])


def mur_sst(host, lat, lon, day, hour=12):
    """MUR GHRSST at a point: degrees C, or None if the host is unreachable."""
    t = f"{day}T{hour:02d}:00:00Z"
    url = (f"{host}/erddap/griddap/jplMURSST41.csv?"
           f"analysed_sst%5B({t})%5D%5B({lat})%5D%5B({lon})%5D")
    txt = get(url)
    rows = txt.strip().splitlines()
    if len(rows) < 2:
        return None
    last = rows[-1].split(",")[-1]
    try:
        v = float(last)
        return v if abs(v) < 45 else None  # MUR fills +32767 for missing
    except ValueError:
        return None


def parse_csv(path):
    """Return (header, rows) with rows as lists of raw cell strings."""
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = next(rd)
        return header, list(rd)


def parse_dms(s, hemi):
    h = s.strip().upper().rstrip("NSEW").strip()
    parts = [float(x) for x in h.replace("°", " ").replace("'", " ").replace('"', " ").split()]
    v = parts[0] + parts[1] / 60 + (parts[2] / 3600 if len(parts) > 2 else 0)
    return -v if s.strip().upper().endswith(("S", "W")) else v


def main():
    files = sorted(glob.glob(os.path.join(EVAL_DIR, "test_storm_*.csv")))
    if not files:
        sys.exit("no test_storm_*.csv in eval_data/ — run evaluate.py first")
    sst = None
    summary = []
    for path in files:
        header, rows = parse_csv(path)
        out = []
        day = None
        for row in rows:
            t, lat_s, lon_s = row[0], row[1], row[2]
            day = t[:10]
            lat = parse_dms(lat_s, "N")
            lon = parse_dms(lon_s, "W")
            wx = power_row(round(lat, 2), round(lon, 2), day.replace("-", ""))
            sst_v = ""
            if wx is not None:
                if sst is None:  # find a working MUR host on the first point
                    for h in MUR_HOSTS:
                        try:
                            v = mur_sst(h, round(lat, 2), round(lon, 2), day)
                            if v is not None:
                                sst = h
                                sst_v = f"{v:.1f}"
                                break
                        except urllib.error.URLError:
                            continue
                else:
                    try:
                        v = mur_sst(sst, round(lat, 2), round(lon, 2), day)
                        if v is not None:
                            sst_v = f"{v:.1f}"
                    except urllib.error.URLError:
                        pass
                (t2m, ws, ps, pr) = wx
                out.append(row + [sst_v])
                summary.append((os.path.basename(path), t, lat_s, lon_s,
                                f"{t2m:.1f}C", f"{ws * 3.6:.0f} km/h", f"{ps:.0f} mb", f"{pr:.0f} mm", sst_v or "—"))
            else:
                out.append(row + [""])
        day_s = day.replace("-", "")
        with open(path.replace(".csv", "_nasa.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Time", "Latitude", "Longitude", "Wind Speed", "Pressure", "SST °C"])
            w.writerows(out)

    print(f"{'file':<24}{'time':<17}{'lat':<11}{'lon':<11}{'T2M':<8}{'WS50':<9}{'PS':<8}{'precip':<8}{'SST'}")
    for s in summary:
        print(f"{s[0]:<24}{s[1]:<17}{s[2]:<11}{s[3]:<11}{s[4]:<8}{s[5]:<9}{s[6]:<8}{s[7]:<8}{s[8]}")
    print("\nCols: NASA POWER / MERRA-2 (T2M air temp, WS50M wind at 50 m, "
          "PS surface pressure, precipitation) + NASA MUR SST where reachable.")
    if sst:
        print("SST source:", sst, "-> test_storm_*_nasa.csv have SST filled.")
    else:
        print("SST unavailable from this network (checked PODAAC/NOAA ERDDAP). "
              "Run `python3 nasa_data.py` on a full-access network to fill it; "
              "CSVs without SST still load fine in the app.")


if __name__ == "__main__":
    main()