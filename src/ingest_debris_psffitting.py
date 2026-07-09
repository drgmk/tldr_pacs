#!/usr/bin/env python
"""Ingest the raw DEBRIS PSF-fitting table into a standalone SQLite catalogue.

``debris_psffitting_current.sql`` is a MySQL dump of the DEBRIS pipeline's *raw*
per-observation photometry table (``psffitting_current``): one row per
(observation, source, band), carrying the **uncorrected PSF flux** (``flux``) and
the **aperture (EEF-corrected) flux** (``apflux``) in exactly the same convention
as our own ``psffitting_python`` (``flux_uncorrected`` / ``apflux_corrected``).
It is the raw input that feeds the published DEBRIS full-depth table
(``debris_fulldepth.sqlite``), whose final ``F70/F100/F160`` = PSF flux times the
DEBRIS PSF->total correction factors (~1.16/1.19/1.21).

Because it exposes the uncorrected PSF flux and the aperture flux separately, it
supports a clean pipeline-vs-pipeline comparison against our photometry with *no*
correction factors or colour corrections in the way (unlike the full-depth table).

This parses the dump (no MySQL needed) and writes the PACS rows (70/100/160; the
SPIRE rows are dropped) to ``debris_psffitting.sqlite``, adding an ``hd_num``
pulled from the map filename so notebooks can join by identifier as well as by
position. ``--verify`` cross-checks the raw fluxes against ``debris_fulldepth``.

Idempotent: drops and rebuilds the ``psffitting`` table.

    python src/ingest_debris_psffitting.py [--dump ...] [--out ...] [--verify]
"""
from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXT = ROOT / "databases" / "external"
DEFAULT_DUMP = EXT / "debris_psffitting_current.sql"
DEFAULT_OUT = EXT / "debris_psffitting.sqlite"
DEFAULT_FULLDEPTH = EXT / "debris_fulldepth.sqlite"
TABLE = "psffitting"
PACS = (70, 100, 160)

# dump column -> our-convention output column.
COLS = {
    "ObsId": "obsid", "name": "name", "coverage": "coverage", "wav": "wav",
    "ra": "ra", "de": "de", "flux": "flux_uncorrected", "e_flux": "e_flux",
    "chisq_dof": "chisq_dof", "xoff": "xoff", "yoff": "yoff",
    "apflux": "apflux_corrected", "aprad": "aprad", "rand_e_aper": "rand_e_aper",
}
FLOAT_COLS = {"coverage", "wav", "ra", "de", "flux_uncorrected", "e_flux",
              "chisq_dof", "xoff", "yoff", "apflux_corrected", "aprad", "rand_e_aper"}

SCHEMA = """
CREATE TABLE psffitting (
    obsid INTEGER, name TEXT, coverage REAL, wav REAL, ra REAL, de REAL,
    flux_uncorrected REAL, e_flux REAL, chisq_dof REAL, xoff REAL, yoff REAL,
    apflux_corrected REAL, aprad REAL, rand_e_aper REAL,
    hd_num INTEGER, filename TEXT
)
"""


def _split_tuple(s: str) -> list[str]:
    """Split one SQL VALUES tuple body into fields, honouring quoted strings."""
    out, cur, q, i = [], "", False, 0
    while i < len(s):
        ch = s[i]
        if q:
            if ch == "\\":
                cur += s[i:i + 2]
                i += 2
                continue
            if ch == "'":
                if i + 1 < len(s) and s[i + 1] == "'":
                    cur += "'"
                    i += 2
                    continue
                q = False
                i += 1
                continue
            cur += ch
            i += 1
            continue
        if ch == "'":
            q = True
            i += 1
            continue
        if ch == ",":
            out.append(cur.strip())
            cur = ""
            i += 1
            continue
        cur += ch
        i += 1
    out.append(cur.strip())
    return out


def parse_dump(dump: Path) -> list[dict]:
    txt = dump.read_text(encoding="latin1")
    rows: list[dict] = []
    for block in re.split(r"INSERT INTO `psffitting_current` \(", txt)[1:]:
        sep = ") VALUES" if ") VALUES" in block else ")\nVALUES"
        header, rest = block.split(sep, 1)
        cols = [c.strip("` \n") for c in header.split(",")]
        for line in rest.splitlines():
            line = line.strip()
            if not line.startswith("("):
                continue
            body = line[1:].rstrip(";").rstrip(",")[:-1]
            vals = [None if v in ("NULL", "") else v for v in _split_tuple(body)]
            rows.append(dict(zip(cols, vals)))
    return rows


def _f(v):
    return None if v is None else float(v)


def build_records(rows: list[dict]) -> list[dict]:
    recs = []
    for r in rows:
        wav = _f(r.get("wav"))
        if wav is None or round(wav) not in PACS:
            continue
        fn = r.get("filename")
        m = re.search(r"-HD(\d+)-", fn or "")
        rec = {out: (_f(r.get(src)) if out in FLOAT_COLS else r.get(src))
               for src, out in COLS.items()}
        rec["obsid"] = None if r.get("ObsId") is None else int(r["ObsId"])
        rec["hd_num"] = int(m.group(1)) if m else None
        rec["filename"] = fn
        recs.append(rec)
    return recs


def write_db(out: Path, records: list[dict]) -> None:
    cols = list(COLS.values()) + ["hd_num", "filename"]
    con = sqlite3.connect(out)
    try:
        con.execute(f"DROP TABLE IF EXISTS {TABLE}")
        con.executescript(SCHEMA)
        con.executemany(
            f"INSERT INTO {TABLE} ({', '.join(cols)}) "
            f"VALUES ({', '.join('?' * len(cols))})",
            [tuple(rec[c] for c in cols) for rec in records])
        con.execute(f"CREATE INDEX idx_{TABLE}_hd ON {TABLE} (hd_num, wav)")
        con.commit()
    finally:
        con.close()


def verify(records: list[dict], fulldepth: Path) -> None:
    """Cross-check raw PSF/aperture fluxes against the full-depth final fluxes.

    Full-depth F = raw PSF flux * PSF->total correction (~1.16/1.19/1.21), so
    fulldepth/PSF should sit near those factors and aperture/fulldepth near 1.
    """
    import numpy as np
    import pandas as pd

    if not fulldepth.exists():
        print(f"(skip verify: {fulldepth} not found)")
        return
    with sqlite3.connect(f"file:{fulldepth}?mode=ro", uri=True) as con:
        deb = pd.read_sql_query(
            "SELECT hd_num, f70_mjy, f100_mjy, f160_mjy FROM results "
            "WHERE hd_num IS NOT NULL", con)
    df = pd.DataFrame(records)
    df = df[df.hd_num.notna() & ~df.name.fillna("").str.contains(r"X\d+$", regex=True)]
    df["wav_i"] = df.wav.round().astype(int)
    # Primary per (hd, band): the brightest (aperture) fitted source.
    prim = df.sort_values("apflux_corrected").groupby(["hd_num", "wav_i"], as_index=False).last()
    m = prim.merge(deb, on="hd_num", how="inner")
    fcol = {70: "f70_mjy", 100: "f100_mjy", 160: "f160_mjy"}
    print("\nConsistency vs debris_fulldepth (primary source per HD):")
    print(f"  {'band':>4}  {'n':>4}  {'fulldepth/PSF':>14}  {'aperture/fulldepth':>18}")
    for wav in PACS:
        s = m[m.wav_i.eq(wav)]
        f = s[fcol[wav]].to_numpy(float)
        psf = s.flux_uncorrected.to_numpy(float) * 1e3
        ap = s.apflux_corrected.to_numpy(float) * 1e3
        ok = np.isfinite(f) & (f > 0)
        r_corr = np.nanmedian(f[ok] / psf[ok])
        r_ap = np.nanmedian(ap[ok] / f[ok])
        print(f"  {wav:>4}  {int(ok.sum()):>4}  {r_corr:>14.3f}  {r_ap:>18.3f}")
    print("  (fulldepth/PSF ~ 1.16/1.19/1.21 confirms the raw PSF flux is the "
          "uncorrected DEBRIS PSF flux)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, default=DEFAULT_DUMP)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fulldepth", type=Path, default=DEFAULT_FULLDEPTH)
    ap.add_argument("--dry-run", action="store_true", help="parse only; write nothing")
    ap.add_argument("--verify", action="store_true", help="cross-check vs debris_fulldepth")
    args = ap.parse_args()

    records = build_records(parse_dump(args.dump))
    n_hd = sum(r["hd_num"] is not None for r in records)
    print(f"{len(records)} PACS rows from {args.dump.name}: {n_hd} with an HD number "
          f"(across {len({r['obsid'] for r in records})} observations)")

    if args.verify or args.dry_run:
        verify(records, args.fulldepth)
    if args.dry_run:
        print("\n(dry-run: nothing written)")
        return
    write_db(args.out, records)
    print(f"\nwrote {len(records)} rows to {TABLE} in {args.out}")


if __name__ == "__main__":
    main()
