"""Build nearest HPPSC-v2 (Marton+ 2024) matches for the PSF-fitting sample.

The full v2 catalogue is cached in the merged ``external/vizier.sqlite`` (see
``cache_vizier.py``). This writes compact comparison tables into
``comparisons.sqlite``, alongside the v1 ``hppsc_nearest``/``hppsc_subset``:

  - hppsc_nearest_v2 : one nearest v2 source within radius per psffitting_python row
  - hppsc_subset_v2  : the unique v2 rows used by hppsc_nearest_v2

Unlike the v1 match, this is a **positional** cross-match (astropy
``match_to_catalog_sky``), not ObsId-restricted. v2 detections come from L2_5/L3
and parallel-mode maps whose ObsId is a combined-map identifier that does not
generally correspond to our per-observation scan-map ObsIds, so an ObsId
pre-filter would drop most genuine matches. The three bands are matched
separately (v2 has one high-reliability table per band).
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE.parent / "databases" / "herscheldb.sqlite"
DEFAULT_HPPSC_DB = HERE.parent / "databases" / "external" / "vizier.sqlite"
DEFAULT_COMPARISONS_DB = HERE.parent / "databases" / "comparisons.sqlite"

WAV_TABLES = {70: "HPPSC_070_v2", 100: "HPPSC_100_v2", 160: "HPPSC_160_v2"}

# v2 cache column -> output hppsc_* column carried into hppsc_nearest_v2.
CAT_COLS = {
    "name": "hppsc_name", "band": "hppsc_band", "ra": "hppsc_ra",
    "dec_": "hppsc_dec", "raerr": "hppsc_raerr", "decerr": "hppsc_decerr",
    "flux_mJy": "hppsc_flux_mJy", "e_flux_mJy": "hppsc_e_flux_mJy",
    "snr": "hppsc_snr", "strn": "hppsc_strn", "fwhmx": "hppsc_fwhmx",
    "fwhmy": "hppsc_fwhmy", "obsid": "hppsc_obsid", "level": "hppsc_level",
    "mode": "hppsc_mode",
}


def build_matches(main_db: Path, hppsc_db: Path, out_db: Path,
                  radius_arcsec: float = 6.0) -> tuple[int, int, int]:
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    with sqlite3.connect(f"file:{main_db}?mode=ro", uri=True) as main:
        sample = pd.read_sql_query(
            "SELECT ObsId, name, wav, ra AS ref_ra, de AS ref_dec "
            "FROM psffitting_python WHERE ra IS NOT NULL AND de IS NOT NULL", main)

    hppsc = sqlite3.connect(f"file:{hppsc_db}?mode=ro", uri=True)
    parts: list[pd.DataFrame] = []
    for wav, table in WAV_TABLES.items():
        sw = sample[sample["wav"].round().astype(int).eq(wav)].reset_index(drop=True)
        cat = pd.read_sql_query(
            f'SELECT {", ".join(CAT_COLS)} FROM "{table}" '
            f"WHERE ra IS NOT NULL AND dec_ IS NOT NULL", hppsc)
        if sw.empty or cat.empty:
            continue
        scp = SkyCoord(sw.ref_ra.to_numpy() * u.deg, sw.ref_dec.to_numpy() * u.deg)
        scc = SkyCoord(cat.ra.to_numpy() * u.deg, cat.dec_.to_numpy() * u.deg)
        idx, sep2d, _ = scp.match_to_catalog_sky(scc)
        sep = sep2d.to(u.arcsec).value
        keep = sep <= radius_arcsec

        out = sw[keep].reset_index(drop=True).copy()
        cm = cat.iloc[idx[keep]].reset_index(drop=True)
        out["match_radius_arcsec"] = float(radius_arcsec)
        out["match_sep_arcsec"] = sep[keep]
        out["ref_table"] = "psffitting_python"
        for src_col, out_col in CAT_COLS.items():
            out[out_col] = cm[src_col].values
        parts.append(out)

    hppsc.close()
    matches = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    col_order = ["ObsId", "name", "wav", "match_radius_arcsec", "match_sep_arcsec",
                 "ref_ra", "ref_dec", "ref_table", *CAT_COLS.values()]

    out = sqlite3.connect(out_db)
    out.execute("DROP TABLE IF EXISTS hppsc_nearest_v2")
    out.execute("DROP TABLE IF EXISTS hppsc_subset_v2")
    if not matches.empty:
        matches = matches[col_order]
        matches.to_sql("hppsc_nearest_v2", out, if_exists="replace", index=False)
        agg = {c: "first" for c in CAT_COLS.values() if c != "hppsc_name"}
        agg["ObsId"] = "count"
        subset = (matches.groupby(["wav", "hppsc_name"], as_index=False)
                  .agg(agg).rename(columns={"ObsId": "match_count"}))
        subset.to_sql("hppsc_subset_v2", out, if_exists="replace", index=False)
        out.execute("CREATE INDEX IF NOT EXISTS idx_hppsc_nearest_v2_key "
                    "ON hppsc_nearest_v2 (ObsId, name, wav)")
    out.commit()

    n_sample = int(len(sample))
    n_matches = int(len(matches))
    n_subset = int(matches.groupby(["wav", "hppsc_name"]).ngroups if not matches.empty else 0)
    out.close()
    return n_sample, n_matches, n_subset


def main() -> None:
    ap = argparse.ArgumentParser(description="Positional-match HPPSC v2 to psffitting_python.")
    ap.add_argument("--main-db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--hppsc-db", type=Path, default=DEFAULT_HPPSC_DB)
    ap.add_argument("--comparisons-db", type=Path, default=DEFAULT_COMPARISONS_DB,
                    help="DB the hppsc_nearest_v2/hppsc_subset_v2 outputs are written to")
    ap.add_argument("--radius", type=float, default=6.0, help="match radius in arcsec")
    args = ap.parse_args()

    n_sample, n_matches, n_subset = build_matches(
        args.main_db, args.hppsc_db, args.comparisons_db, args.radius)
    print(f"Sample rows: {n_sample}")
    print(f"HPPSC v2 nearest matches within {args.radius:g} arcsec: {n_matches}")
    print(f"Unique HPPSC v2 catalogue rows in subset: {n_subset}")


if __name__ == "__main__":
    main()
