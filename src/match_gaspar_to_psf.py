"""Build nearest Gáspár-et-al.-2013 (DEBRIS/DUNES) matches for the PSF sample.

Gáspár, Rieke & Balog (2013), ApJ 768, 25 — "Photometry of the DEBRIS and DUNES
Surveys" (VizieR ``J/ApJ/768/25/table2``).  These two Herschel key programmes are
our KPOT_bmatthew_1 (DEBRIS) and KPOT_ceiroa_1 (DUNES) observations, so the
overlap with our fitted sample is large.

IMPORTANT — only ``F100`` is Herschel/PACS (100 µm).  ``F70`` is Spitzer/MIPS
70 µm and ``F24`` is MIPS 24 µm; the table has no 160 µm.  So the PACS flux
comparison is 100 µm only; MIPS 70 is kept for a clearly-labelled
cross-instrument aside.  ``P24/P70/P100`` are predicted photosphere fluxes.

The raw VizieR table2 is cached as ``gaspar_debris_dunes`` in the merged
``external/vizier.sqlite`` by ``cache_vizier.py``.  This script reads it from
there and writes one table into ``comparisons.sqlite``:
  - gaspar_nearest      : nearest Gáspár star within --radius of each fitted
                          psffitting_python position (positional match — Gáspár
                          positions are SIMBAD epoch 2000, ours are at the
                          observation epoch, so the separation carries the
                          proper-motion offset; the fields are sparse bright
                          stars, hence the generous default radius).
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE.parent / "databases" / "herscheldb.sqlite"
DEFAULT_COMPARISONS_DB = HERE.parent / "databases" / "comparisons.sqlite"
DEFAULT_VIZIER_DB = HERE.parent / "databases" / "external" / "vizier.sqlite"
RAW_TABLE = "gaspar_debris_dunes"
NEAREST_TABLE = "gaspar_nearest"

# Raw-table columns carried through to the g_-prefixed match output.
RAW_COLS = {
    "S": "survey", "Name": "name", "SpT": "sptype", "Age": "age",
    "P24": "p24", "P70": "p70", "P100": "p100",
    "F24": "f24", "e_F24": "e_f24", "R24": "r24",
    "F70": "f70", "e_F70": "e_f70", "chi70": "chi70",
    "F100": "f100", "f_F100": "f_f100", "e_F100": "e_f100", "chi100": "chi100",
    "FIR?": "fir", "DD": "dd", "_RA": "ra", "_DE": "dec",
}


def load_raw(vizier_db: Path) -> pd.DataFrame:
    """Read the cached Gáspár table from the merged VizieR DB (cache_vizier.py)."""
    with sqlite3.connect(f"file:{vizier_db}?mode=ro", uri=True) as con:
        return pd.read_sql_query(f"SELECT * FROM {RAW_TABLE}", con)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB,
                    help="science DB (read-only; psffitting_python source)")
    ap.add_argument("--comparisons-db", type=Path, default=DEFAULT_COMPARISONS_DB,
                    help="DB the gaspar_nearest output table is written to")
    ap.add_argument("--vizier-db", type=Path, default=DEFAULT_VIZIER_DB,
                    help="merged VizieR cache holding gaspar_debris_dunes "
                         "(rebuild with cache_vizier.py --only gaspar)")
    ap.add_argument("--radius", type=float, default=12.0,
                    help="match radius, arcsec (generous: Gáspár positions are "
                         "epoch 2000, ours are at the observation epoch)")
    args = ap.parse_args()

    from astropy.coordinates import SkyCoord
    import astropy.units as u

    con = sqlite3.connect(args.comparisons_db)        # gaspar_nearest output table
    g = load_raw(args.vizier_db)
    g = g[np.isfinite(g.ra) & np.isfinite(g.dec)].reset_index(drop=True)
    with sqlite3.connect(f"file:{args.db}?mode=ro", uri=True) as main_con:
        p = pd.read_sql_query(
            "SELECT ObsId, name, wav, ra AS ref_ra, de AS ref_dec "
            "FROM psffitting_python WHERE ra IS NOT NULL AND de IS NOT NULL", main_con)
    print(f"Gáspár stars: {len(g)} | fitted rows: {len(p)}")

    scg = SkyCoord(g.ra.values * u.deg, g.dec.values * u.deg)
    scp = SkyCoord(p.ref_ra.values * u.deg, p.ref_dec.values * u.deg)
    idx, sep2d, _ = scp.match_to_catalog_sky(scg)
    sep = sep2d.to(u.arcsec).value
    keep = sep <= args.radius

    out = p[keep].reset_index(drop=True).copy()
    gm = g.iloc[idx[keep]].reset_index(drop=True)
    out["match_sep_arcsec"] = sep[keep]
    out["match_radius_arcsec"] = float(args.radius)
    for c in [v for v in RAW_COLS.values()]:
        out[f"g_{c}"] = gm[c].values

    out.to_sql(NEAREST_TABLE, con, if_exists="replace", index=False)
    con.commit()

    n100 = int((out.wav.round() == 100).sum())
    print(f"matched rows (<= {args.radius:g}\"): {len(out)} "
          f"| unique Gáspár stars: {out.g_name.nunique()} "
          f"| 100 µm rows: {n100}")
    print(f"wrote {NEAREST_TABLE} ({len(out)}) to {args.comparisons_db}")
    con.close()


if __name__ == "__main__":
    main()
