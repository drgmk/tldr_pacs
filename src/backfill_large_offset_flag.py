#!/usr/bin/env python
"""Recompute ``large_offset_flag`` in ``psf_observation_review`` from the actual
start-to-fit wander of every fit.

A fit's position is bounded by ``config.POS_LIMIT_ARCSEC`` (the per-axis wander
half-box, 3.2"). When a fit runs all the way to that rail in either axis it is
"pegged" -- the true position is outside the search box, or the source is too
faint to localise. ``large_offset_flag`` marks any observation with such a fit.

Rule (binary): for each ObsID, flag = 1 if ANY fitted source (primary or a
background ``Xn`` extra), in ANY band, has

    |fit_x_arcsec - x0_arcsec| >= peg   OR   |fit_y_arcsec - y0_arcsec| >= peg

where peg = 0.999 * POS_LIMIT_ARCSEC (a hair below the rail, since the constraint
keeps |offset| <= limit). Otherwise flag = 0.

The residual start-to-fit wander is fit minus the fit-start position; this is NOT
``xoff_arcsec``/``yoff_arcsec`` (those are the total epoch->fit displacement and
include any manual ``psf_offset`` nudge). It is read straight from the immutable
fitstate pickles, so this is idempotent. It overwrites the legacy IDL-era flags
seeded from ``DD_classification`` (stale: they predate the Python re-fit).

Re-run after any re-fit (the flag is derived, not curated):

    python src/backfill_large_offset_flag.py [--dry-run]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import pickle
import sqlite3
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from psf_photometry import OUTPUT_DIR
from config import POS_LIMIT_ARCSEC

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DB = ROOT / "databases" / "herscheldb.sqlite"
TABLE = "psf_observation_review"
PEG = 0.999 * POS_LIMIT_ARCSEC


def compute_flags() -> dict[int, int]:
    """ObsId -> large_offset_flag (1 if any source/band pegged, else 0)."""
    flags: dict[int, int] = {}
    for p in sorted(glob.glob(f"{OUTPUT_DIR}/*/*/*-fitstate.pkl.gz")):
        try:
            d = pickle.load(gzip.open(p))
        except Exception as e:                      # corrupt/truncated pickle
            print(f"  skip {p}: {e!r}")
            continue
        obsid = int(d["obsid"])
        pegged = 0
        for rows in d.get("results_by_wav", {}).values():
            for r in rows:
                try:
                    dx = float(r["fit_x_arcsec"]) - float(r["x0_arcsec"])
                    dy = float(r["fit_y_arcsec"]) - float(r["y0_arcsec"])
                except (TypeError, ValueError, KeyError):
                    continue
                if not (np.isfinite(dx) and np.isfinite(dy)):
                    continue
                if abs(dx) >= PEG or abs(dy) >= PEG:
                    pegged = 1
                    break
            if pegged:
                break
        # A later fitstate for the same ObsID should not unset an earlier peg.
        flags[obsid] = max(flags.get(obsid, 0), pegged)
    return flags


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--dry-run", action="store_true",
                    help="compute only; write nothing")
    args = ap.parse_args()

    flags = compute_flags()
    n_set = sum(flags.values())
    print(f"limit={POS_LIMIT_ARCSEC}\", peg-threshold={PEG:.4f}\"")
    print(f"computed flags for {len(flags)} ObsIDs from fitstates; "
          f"{n_set} pegged (flag=1), {len(flags) - n_set} clean (flag=0)")

    con = sqlite3.connect(args.db)
    try:
        have = {int(o) for (o,) in con.execute(f"SELECT obsid FROM {TABLE}")}
        if args.dry_run:
            missing = sorted(o for o in flags if o not in have)
            print(f"  {sum(1 for o in flags if o in have)} ObsIDs have a "
                  f"{TABLE} row; {len(missing)} fitstate ObsIDs have none "
                  f"(left untouched).")
            print("(dry-run: nothing written)")
            return

        updated = 0
        for obsid, flag in flags.items():
            if obsid not in have:
                continue
            cur = con.execute(
                f"UPDATE {TABLE} SET large_offset_flag=? WHERE obsid=?",
                (int(flag), obsid))
            updated += cur.rowcount
        con.commit()
        dist = dict(con.execute(
            f"SELECT large_offset_flag, COUNT(*) FROM {TABLE} "
            f"GROUP BY large_offset_flag").fetchall())
        print(f"updated {updated} rows in {TABLE}; new distribution: {dist}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
