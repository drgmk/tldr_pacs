#!/usr/bin/env python
"""Ingest the sdb SED-fit results into a ``psf_sed_summary`` table in the science DB.

The SED fits (stellar photosphere + debris-disk model) live in the sdb VOTable
``paper/tldr_pacs.xml`` -- one row per (star, disk-component); a source with two
disk components therefore has two rows, each repeating the (identical) stellar
parameters. The validation notebooks otherwise re-parse that file every time they
want stellar or disk parameters. This loads a small summary straight into
``herscheldb.sqlite`` as ``psf_sed_summary``, one row per source keyed by
``simbad_name`` (an exact 1:1 match to the focus sample), so notebooks can join.

Columns: simbad_name, sdbid, and the SED parameters with uncertainties --
stellar ``teff``/``e_teff``, ``lstar``/``e_lstar`` and disk ``temp``/``e_temp``,
``ldisk_lstar``/``e_ldisk_lstar``.

Disk handling:
  - Multi-component disks: keep the COLDEST component (smallest ``temp``); the
    cold component dominates the far-IR that PACS measures.
  - Spurious single-component disks: a lone disk with ``temp > 500 K`` is 
    dropped (disk columns left NULL).
  - Low SNR disks: if ``ldisk_lstar / e_ldisk_lstar < X``, the disk is considered
    poorly detected and is dropped (disk columns left NULL). This may be set at
    zero since the export could already be clean.
  - Diskless sources keep NULL disk columns.

Idempotent: drops and rebuilds only the ``psf_sed_summary`` table.

    python src/ingest_sed_results.py [--votable paper/tldr_pacs.xml] [--db ...] [--dry-run]
"""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io.votable import parse_single_table

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DB = ROOT / "databases" / "herscheldb.sqlite"
DEFAULT_VOTABLE = ROOT / "paper" / "tldr_pacs.xml"
TABLE = "psf_sed_summary"

HOT_DISK_TEMP_K = 500.0      # above this, a well-detected single disk is suspect
DISK_SNR = 0.0               # ldisk_lstar / e_ldisk_lstar threshold for "well-detected"
LSTAR_SNR = 0.0              # lstar / e_lstar threshold for "well-constrained"

STELLAR = ["teff", "e_teff", "lstar", "e_lstar"]
DISK = ["temp", "e_temp", "ldisk_lstar", "e_ldisk_lstar"]
COLUMNS = ["simbad_name", "sdbid", *STELLAR, *DISK]


def _num(series: pd.Series) -> pd.Series:
    """Coerce a VOTable column (often object dtype with 'None' strings) to float."""
    return pd.to_numeric(series.astype(str).replace("None", np.nan), errors="coerce")


def build_table(votable: Path) -> pd.DataFrame:
    t = parse_single_table(str(votable)).to_table().to_pandas()
    t = t.assign(simbad_name=t["name"].astype(str), sdbid=t["sdbid"].astype(str))
    for c in STELLAR + DISK:
        t[c] = _num(t[c])

    # Stellar params: one row per source (identical across its disk-component rows).
    star = (t.drop_duplicates("simbad_name")
              .set_index("simbad_name")[["sdbid", *STELLAR]])

    # Low quality stellar fits
    low_quality = (star["lstar"] / star["e_lstar"]) < LSTAR_SNR
    low_quality |= star["lstar"] <= 0.0
    star.loc[low_quality, STELLAR] = np.nan

    # Disk components: rows that carry a disk. Keep the COLDEST per source.
    disk_rows = t[t["temp"].notna()].copy()
    n_comp = disk_rows.groupby("simbad_name").size()
    disk = (disk_rows.sort_values("temp")
                     .drop_duplicates("simbad_name")
                     .set_index("simbad_name")[DISK])
    disk["n_comp"] = n_comp

    # Spurious hot single-component disks, and low SNR disks: drop the disk record.
    snr = disk["ldisk_lstar"] / disk["e_ldisk_lstar"]
    spurious = (disk["n_comp"] == 1) & (disk["temp"] > HOT_DISK_TEMP_K)
    spurious |= (snr < DISK_SNR)
    disk.loc[spurious, DISK] = np.nan

    out = star.join(disk[DISK], how="left").reset_index()
    return out[COLUMNS], int(spurious.sum()), int(low_quality.sum())


def write_table(con: sqlite3.Connection, df: pd.DataFrame) -> None:
    con.execute(f"DROP TABLE IF EXISTS {TABLE}")
    con.execute(f"""
        CREATE TABLE {TABLE} (
            simbad_name TEXT PRIMARY KEY,
            sdbid TEXT,
            teff REAL, e_teff REAL,
            lstar REAL, e_lstar REAL,
            temp REAL, e_temp REAL,
            ldisk_lstar REAL, e_ldisk_lstar REAL
        )""")
    rows = [tuple(None if (isinstance(v, float) and not np.isfinite(v)) else v
                  for v in rec)
            for rec in df.itertuples(index=False, name=None)]
    con.executemany(
        f"INSERT INTO {TABLE} ({', '.join(COLUMNS)}) "
        f"VALUES ({', '.join('?' * len(COLUMNS))})", rows)
    con.commit()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--votable", type=Path, default=DEFAULT_VOTABLE)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--dry-run", action="store_true", help="compute only; write nothing")
    args = ap.parse_args()

    df, n_spurious, n_low_quality = build_table(args.votable)
    n_disk = int(df["ldisk_lstar"].notna().sum())
    print(f"{len(df)} sources from {args.votable.name}: {n_disk} with a disk "
          f"(coldest component kept), {len(df) - n_disk} diskless; "
          f"{n_spurious} spurious hot single-disk records dropped; "
          f"{n_low_quality} low-quality stellar fits")
    
    if args.dry_run:
        print(df.head(8).to_string(index=False))
        print("(dry-run: nothing written)")
        return

    con = sqlite3.connect(args.db)
    try:
        write_table(con, df)
        n = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
        print(f"wrote {n} rows to {TABLE} in {args.db}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
