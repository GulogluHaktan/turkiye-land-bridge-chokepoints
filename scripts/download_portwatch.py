#!/usr/bin/env python3
"""Download the IMF PortWatch data used in the study into realdata/.

The raw data are not redistributed in this repository (IMF terms of use:
https://www.imf.org/external/terms.htm). This script queries the public PortWatch
ArcGIS services and writes:

  realdata/chokepoints_daily.csv  date, portid, portname, n_total, n_cargo, n_tanker, n_container
                                  (daily transit calls at 28 chokepoints)
  realdata/ports_daily.csv        date, portid, portname, portcalls_container, export_container, import_container
                                  (Rotterdam, Shanghai, Singapore, Ningbo)

Cite the data as recommended by PortWatch: "Sources: Kpler; UN Global Platform; IMF PortWatch
(portwatch.imf.org)". The study used data downloaded on 27-29 November 2026 (last date
22 November 2026); a later download contains more days, so the event library and all numbers
can change slightly. Use --end 2026-11-22 to cut the series at the date of the study.

Usage:  python scripts/download_portwatch.py [--end 2026-11-22]
"""
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services"
CHOKE = BASE + "/Daily_Chokepoints_Data/FeatureServer/0/query"
PORTS = BASE + "/Daily_Ports_Data/FeatureServer/0/query"
PORT_IDS = ["port1114", "port1188", "port1201", "port824"]      # Rotterdam, Shanghai, Singapore, Ningbo
OUT = Path(__file__).resolve().parents[1] / "realdata"


def query(url, where, fields, page=2000, tries=6):
    rows, offset = [], 0
    while True:
        params = urllib.parse.urlencode({"where": where, "outFields": ",".join(fields), "orderByFields": "ObjectId",
                                         "resultOffset": offset, "resultRecordCount": page,
                                         "returnGeometry": "false", "f": "json"})
        for k in range(tries):
            try:
                req = urllib.request.Request(url + "?" + params, headers={"User-Agent": "research-data-download/1.0"})
                data = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
                if "error" in data:
                    raise RuntimeError(data["error"])
                break
            except Exception as e:                       # the service is sometimes busy: wait and retry
                if k == tries - 1:
                    raise SystemExit(f"PortWatch query failed after {tries} tries: {e}")
                time.sleep(5 * (k + 1))
        feats = data.get("features", [])
        rows += [f["attributes"] for f in feats]
        print(f"  {len(rows)} rows", end="\r", flush=True)
        if not feats or not data.get("exceededTransferLimit", len(feats) == page):
            break
        offset += len(feats)
    print()
    return pd.DataFrame(rows)


def to_date(s):
    return pd.to_datetime(s, unit="ms") if pd.api.types.is_numeric_dtype(s) else pd.to_datetime(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default=None, help="last date to keep, e.g. 2026-11-22 (date of the study)")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    print("chokepoints ...")
    c = query(CHOKE, "1=1", ["date", "portid", "portname", "n_total", "n_cargo", "n_tanker", "n_container"])
    print("ports ...")
    p = query(PORTS, "portid IN (%s)" % ",".join(f"'{x}'" for x in PORT_IDS),
              ["date", "portid", "portname", "portcalls_container", "export_container", "import_container"])
    for df, name in ((c, "chokepoints_daily.csv"), (p, "ports_daily.csv")):
        df["date"] = to_date(df["date"]).dt.normalize()
        if a.end:
            df = df[df["date"] <= pd.Timestamp(a.end)]
        df = df.sort_values(["portid", "date"])
        df.to_csv(OUT / name, index=False, date_format="%Y-%m-%d")
        print(f"wrote {OUT / name}: {len(df)} rows, {df['date'].min().date()} to {df['date'].max().date()}")


if __name__ == "__main__":
    main()
