#!/usr/bin/env python
"""Ingest the final DEBRIS survey results into a standalone SQLite catalogue.

The DEBRIS "full depth" re-reduction (``debris-fulldepth_<date>.sql``, a MySQL
dump from the sdb host) is the survey's *final* photometry + modified-blackbody
disk model for the whole DEBRIS/DUNES target list -- the updated version of the
published Sibthorpe et al. (2018) Table A1. It is our parent survey, so it is the
natural external check on our PACS photometry.

This parses the MySQL dump (no MySQL needed) and writes a curated subset to a
standalone ``debris_fulldepth.sqlite`` -- one row per source, the columns the
published table actually reports (see ``tableA1.pdf``): identifiers, stellar
photosphere, per-band PACS photometry, and the cold-disk model. Fluxes are
converted from Jy to mJy to match our merged catalogue and the published table.

Column check (which SQL columns to keep) and value check (are the numbers right)
are both driven by Table A1: ``PACS70/100/160`` = ``F70/F100/F160``,
``S70/S100/S160`` = ``P70/P100/P160`` (photosphere), ``Ldisk/Lstar`` =
``ldisklstar``, ``Tbb`` = ``tdisk_cold``, ``rbb`` = ``rdisk_cold``. ``--verify``
prints computed-vs-published rows for a handful of FGK stars.

Normalised ``hd_num``/``hip_num`` integer columns are added so notebooks can join
to our sources by identifier (DEBRIS has no per-row coordinates).

Idempotent: drops and rebuilds the ``results`` table.

    python src/ingest_debris_fulldepth.py [--dump ...] [--out ...] [--dry-run] [--verify]
"""
from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXT = ROOT / "databases" / "external"
DEFAULT_DUMP = EXT / "debris-fulldepth_2026-06-28.sql"
DEFAULT_OUT = EXT / "debris_fulldepth.sqlite"
TABLE = "results"

# Jy -> mJy, to match our merged catalogue and the published Table A1 units.
JY_TO_MJY = 1000.0

# Published Table A1 (Sibthorpe et al. 2018) values for spot-checking the 2026
# full-depth re-reduction (expected consistent within errors, not identical).
# hd: (F70_mJy, F100_mJy, F160_mJy, ldisk_lstar_1e5, tbb_K, rbb_AU); None = blank.
PUBLISHED = {
    "HD 693":   (None, 18.0, None, None, None, None),
    "HD 3443":  (None, 9.1, None, None, None, None),
    "HD 3651":  (22.0, 6.1, None, None, None, None),
    "HD 4628":  (None, 15.0, None, None, None, None),
    "HD 10647": (851.0, 825.0, 530.0, 31.1, 49.0, 40.3),   # q1 Eri, bright resolved disk
    "HD 20794": (98.0, None, None, 0.2, None, None),
}


def _split_tuple(s: str) -> list[str]:
    """Split one SQL VALUES tuple body into fields, honouring quoted strings."""
    out: list[str] = []
    cur = ""
    q = False
    i = 0
    while i < len(s):
        ch = s[i]
        if q:
            if ch == "\\":               # backslash escape
                cur += s[i:i + 2]
                i += 2
                continue
            if ch == "'":
                if i + 1 < len(s) and s[i + 1] == "'":   # '' -> literal '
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
    """Parse every ``INSERT INTO results`` row of the MySQL dump into a dict."""
    txt = dump.read_text(encoding="latin1")
    rows: list[dict] = []
    for block in re.split(r"INSERT INTO `results` \(", txt)[1:]:
        sep = ") VALUES" if ") VALUES" in block else ")\nVALUES"
        header, rest = block.split(sep, 1)
        cols = [c.strip("` \n") for c in header.split(",")]
        for line in rest.splitlines():
            line = line.strip()
            if not line.startswith("("):
                continue
            body = line[1:].rstrip(";").rstrip(",")[:-1]   # strip leading ( trailing ),/);
            vals = [None if v in ("NULL", "") else v for v in _split_tuple(body)]
            rows.append(dict(zip(cols, vals)))
    return rows


def _f(v) -> float | None:
    return None if v is None else float(v)


def _mjy(v) -> float | None:
    return None if v is None else round(float(v) * JY_TO_MJY, 4)


def _num(v, pat: str) -> int | None:
    if not v:
        return None
    m = re.search(pat, v)
    return int(m.group(1)) if m else None


# Output column -> value extractor from a parsed DEBRIS row.
BUILDERS: dict = {
    "name":       lambda r: r["NAME"],
    "id":         lambda r: r["ID"],
    "hd":         lambda r: r["HD"],
    "hip":        lambda r: r["HIP"],
    "gj":         lambda r: r["GJ"],
    "hd_num":     lambda r: _num(r["HD"], r"HD\s*0*(\d+)"),
    "hip_num":    lambda r: _num(r["HIP"], r"HIP\s*0*(\d+)"),
    "dist":       lambda r: _f(r["dist"]),
    "survey":     lambda r: r["survey"],
    "teff":       lambda r: _f(r["teff"]),
    "e_teff":     lambda r: _f(r["e_teff"]),
    "lstar":      lambda r: _f(r["lstar"]),
    "e_lstar":    lambda r: _f(r["e_lstar"]),
    "disksig":    lambda r: _f(r["disksig"]),
    "p70_mjy":    lambda r: _mjy(r["P70"]),
    "f70_mjy":    lambda r: _mjy(r["F70"]),
    "e_f70_mjy":  lambda r: _mjy(r["e_F70"]),
    "det70":      lambda r: r["det70"],
    "p100_mjy":   lambda r: _mjy(r["P100"]),
    "f100_mjy":   lambda r: _mjy(r["F100"]),
    "e_f100_mjy": lambda r: _mjy(r["e_F100"]),
    "det100":     lambda r: r["det100"],
    "p160_mjy":   lambda r: _mjy(r["P160"]),
    "f160_mjy":   lambda r: _mjy(r["F160"]),
    "e_f160_mjy": lambda r: _mjy(r["e_F160"]),
    "det160":     lambda r: r["det160"],
    "ldisk_lstar":   lambda r: _f(r["ldisklstar"]),
    "e_ldisk_lstar": lambda r: _f(r["e_ldisklstar"]),
    "tdisk_cold":    lambda r: _f(r["tdisk_cold"]),
    "e_tdisk_cold":  lambda r: _f(r["e_tdisk_cold"]),
    "rdisk_cold":    lambda r: _f(r["rdisk_cold"]),
    "e_rdisk_cold":  lambda r: _f(r["e_rdisk_cold"]),
}

SCHEMA = """
CREATE TABLE results (
    name TEXT, id TEXT, hd TEXT, hip TEXT, gj TEXT,
    hd_num INTEGER, hip_num INTEGER,
    dist REAL, survey TEXT,
    teff REAL, e_teff REAL, lstar REAL, e_lstar REAL,
    disksig REAL,
    p70_mjy REAL, f70_mjy REAL, e_f70_mjy REAL, det70 TEXT,
    p100_mjy REAL, f100_mjy REAL, e_f100_mjy REAL, det100 TEXT,
    p160_mjy REAL, f160_mjy REAL, e_f160_mjy REAL, det160 TEXT,
    ldisk_lstar REAL, e_ldisk_lstar REAL,
    tdisk_cold REAL, e_tdisk_cold REAL, rdisk_cold REAL, e_rdisk_cold REAL
)
"""


def build_records(rows: list[dict]) -> list[dict]:
    return [{col: fn(r) for col, fn in BUILDERS.items()} for r in rows]


def verify(records: list[dict]) -> None:
    """Print computed vs published Table A1 values for a few FGK stars."""
    by_hd = {r["hd"]: r for r in records}
    print("\nConsistency check vs published Table A1 (Sibthorpe+2018);")
    print("full-depth values should agree within errors, not exactly:\n")
    hdr = f"{'HD':10} {'F70':>16} {'F100':>16} {'F160':>16} {'Ld/L*1e5':>10} {'Tbb':>7} {'rbb':>7}"
    print(hdr)
    print("-" * len(hdr))
    for hd, pub in PUBLISHED.items():
        r = by_hd.get(hd)
        if r is None:
            print(f"{hd:10}  MISSING")
            continue

        def cell(val, e, ref):
            if val is None:
                return "  --"
            v = f"{val:.1f}" + (f"±{e:.1f}" if e else "")
            tag = "" if ref is None else (" *" if abs(val - ref) > 3 * (e or 1e9) else "")
            return v + tag

        ld = None if r["ldisk_lstar"] is None else r["ldisk_lstar"] * 1e5
        ld_s = "--" if ld is None else f"{ld:.1f}"
        t_s = "--" if r["tdisk_cold"] is None else f"{r['tdisk_cold']:.0f}"
        rr_s = "--" if r["rdisk_cold"] is None else f"{r['rdisk_cold']:.1f}"
        print(f"{hd:10} "
              f"{cell(r['f70_mjy'], r['e_f70_mjy'], pub[0]):>16} "
              f"{cell(r['f100_mjy'], r['e_f100_mjy'], pub[1]):>16} "
              f"{cell(r['f160_mjy'], r['e_f160_mjy'], pub[2]):>16} "
              f"{ld_s:>10} {t_s:>7} {rr_s:>7}")
        pub_str = "  ".join("--" if p is None else f"{p:g}" for p in pub)
        print(f"{'  (pub)':10} {pub_str}")
    print("\n(* = computed value differs from published by > 3 sigma)")


def write_db(out: Path, records: list[dict]) -> None:
    cols = list(BUILDERS)
    con = sqlite3.connect(out)
    try:
        con.execute(f"DROP TABLE IF EXISTS {TABLE}")
        con.executescript(SCHEMA)
        con.executemany(
            f"INSERT INTO {TABLE} ({', '.join(cols)}) "
            f"VALUES ({', '.join('?' * len(cols))})",
            [tuple(rec[c] for c in cols) for rec in records])
        con.commit()
    finally:
        con.close()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", type=Path, default=DEFAULT_DUMP)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--dry-run", action="store_true", help="parse only; write nothing")
    ap.add_argument("--verify", action="store_true", help="print check vs Table A1")
    args = ap.parse_args()

    rows = parse_dump(args.dump)
    records = build_records(rows)
    n_hd = sum(r["hd_num"] is not None for r in records)
    n_f100 = sum(r["f100_mjy"] is not None for r in records)
    n_disk = sum(r["ldisk_lstar"] is not None for r in records)
    print(f"{len(records)} DEBRIS sources from {args.dump.name}: "
          f"{n_hd} with HD, {n_f100} with F100, {n_disk} with a modelled disk")

    if args.verify or args.dry_run:
        verify(records)
    if args.dry_run:
        print("\n(dry-run: nothing written)")
        return

    write_db(args.out, records)
    print(f"\nwrote {len(records)} rows to {TABLE} in {args.out}")


if __name__ == "__main__":
    main()
