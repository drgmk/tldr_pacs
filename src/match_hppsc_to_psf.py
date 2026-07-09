"""Build nearest HPPSC matches for the Herschel PSF-fitting sample.

The HPPSC v1 catalogue (VizieR VIII/106) is cached in the merged
databases/external/vizier.sqlite by cache_vizier.py. This script writes compact
comparison tables into herscheldb.sqlite:

- hppsc_nearest: one nearest HPPSC source within radius per psffitting_python row
- hppsc_subset: unique HPPSC catalogue rows used by hppsc_nearest

Matching is observation-specific: same ObsID, same wavelength, and within the
requested sky radius of the fitted Python position. The notebook then compares
both Python and IDL positions/fluxes to the same HPPSC source.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd


WAV_TABLES = {
    70: "HPPSC_070_v1",
    100: "HPPSC_100_v1",
    160: "HPPSC_160_v1",
}


NEAREST_SCHEMA = """
CREATE TABLE IF NOT EXISTS hppsc_nearest (
    ObsId INTEGER NOT NULL,
    name TEXT NOT NULL,
    wav REAL NOT NULL,
    match_radius_arcsec REAL NOT NULL,
    match_sep_arcsec REAL,
    ref_ra REAL,
    ref_dec REAL,
    ref_table TEXT,
    hppsc_name TEXT,
    hppsc_band TEXT,
    hppsc_ra REAL,
    hppsc_dec REAL,
    hppsc_raerr REAL,
    hppsc_decerr REAL,
    hppsc_flux_mJy REAL,
    hppsc_snr REAL,
    hppsc_snrnoise REAL,
    hppsc_stn REAL,
    hppsc_rms REAL,
    hppsc_strn REAL,
    hppsc_fratio REAL,
    hppsc_fwhmxfit REAL,
    hppsc_fwhmyfit REAL,
    hppsc_flag_elong REAL,
    hppsc_edgeflag INTEGER,
    hppsc_flag_blend INTEGER,
    hppsc_warmat INTEGER,
    hppsc_obsid INTEGER,
    hppsc_ssomapflag INTEGER,
    PRIMARY KEY (ObsId, name, wav)
)
"""


SUBSET_SCHEMA = """
CREATE TABLE IF NOT EXISTS hppsc_subset (
    wav REAL NOT NULL,
    hppsc_name TEXT NOT NULL,
    hppsc_band TEXT,
    hppsc_ra REAL,
    hppsc_dec REAL,
    hppsc_raerr REAL,
    hppsc_decerr REAL,
    hppsc_flux_mJy REAL,
    hppsc_snr REAL,
    hppsc_snrnoise REAL,
    hppsc_stn REAL,
    hppsc_rms REAL,
    hppsc_strn REAL,
    hppsc_fratio REAL,
    hppsc_fwhmxfit REAL,
    hppsc_fwhmyfit REAL,
    hppsc_flag_elong REAL,
    hppsc_edgeflag INTEGER,
    hppsc_flag_blend INTEGER,
    hppsc_warmat INTEGER,
    hppsc_obsid INTEGER,
    hppsc_ssomapflag INTEGER,
    match_count INTEGER NOT NULL,
    PRIMARY KEY (wav, hppsc_name)
)
"""


def _read_sample(con: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT ObsId, name, wav, ra AS ref_ra, de AS ref_dec
        FROM psffitting_python
        WHERE ra IS NOT NULL AND de IS NOT NULL
        """,
        con,
    )


def _read_hppsc_table(con: sqlite3.Connection, table: str, obsids: np.ndarray) -> pd.DataFrame:
    if len(obsids) == 0:
        return pd.DataFrame()

    chunks = []
    obsids = np.asarray(sorted(set(int(x) for x in obsids)))
    for start in range(0, len(obsids), 900):
        chunk = obsids[start:start + 900]
        marks = ",".join("?" for _ in chunk)
        chunks.append(
            pd.read_sql_query(
                f"""
                SELECT name, band, ra, dec_, raerr, decerr, flux, snr,
                       snrnoise, stn, rms, strn, fratio, fwhmxfit, fwhmyfit,
                       flag_elong, edgeflag, flag_blend, warmat, obsid, ssomapflag
                FROM {table}
                WHERE obsid IN ({marks})
                  AND ra IS NOT NULL
                  AND dec_ IS NOT NULL
                """,
                con,
                params=[int(x) for x in chunk],
            )
        )
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def _nearest_for_row(src: pd.Series, cat: pd.DataFrame, radius_arcsec: float) -> pd.Series | None:
    if cat.empty:
        return None
    dec0 = float(src.ref_dec)
    ra0 = float(src.ref_ra)
    cos_dec = np.cos(np.deg2rad(dec0))
    dra = (cat["ra"].to_numpy(float) - ra0) * cos_dec * 3600.0
    ddec = (cat["dec_"].to_numpy(float) - dec0) * 3600.0
    box = (np.abs(dra) <= radius_arcsec) & (np.abs(ddec) <= radius_arcsec)
    if not np.any(box):
        return None
    idxs = np.flatnonzero(box)
    sep = np.hypot(dra[idxs], ddec[idxs])
    best_local = int(np.argmin(sep))
    if float(sep[best_local]) > radius_arcsec:
        return None
    best = cat.iloc[int(idxs[best_local])].copy()
    best["match_sep_arcsec"] = float(sep[best_local])
    return best


def build_matches(main_db: Path, hppsc_db: Path, out_db: Path,
                  radius_arcsec: float = 6.0) -> tuple[int, int, int]:
    main = sqlite3.connect(f"file:{main_db}?mode=ro", uri=True)   # read psffitting_python
    hppsc = sqlite3.connect(hppsc_db)
    out = sqlite3.connect(out_db)                                 # write hppsc_* outputs

    sample = _read_sample(main)
    rows: list[dict] = []

    for wav, table in WAV_TABLES.items():
        sw = sample[sample["wav"].round().astype(int).eq(wav)].copy()
        cat = _read_hppsc_table(hppsc, table, sw["ObsId"].dropna().unique())
        if cat.empty or sw.empty:
            continue
        by_obsid = {int(obsid): grp.reset_index(drop=True) for obsid, grp in cat.groupby("obsid")}
        for src in sw.itertuples(index=False):
            grp = by_obsid.get(int(src.ObsId))
            if grp is None:
                continue
            src_series = pd.Series(src._asdict())
            best = _nearest_for_row(src_series, grp, radius_arcsec)
            if best is None:
                continue
            rows.append({
                "ObsId": int(src.ObsId),
                "name": str(src.name),
                "wav": float(src.wav),
                "match_radius_arcsec": float(radius_arcsec),
                "match_sep_arcsec": float(best["match_sep_arcsec"]),
                "ref_ra": float(src.ref_ra),
                "ref_dec": float(src.ref_dec),
                "ref_table": "psffitting_python",
                "hppsc_name": best["name"],
                "hppsc_band": best["band"],
                "hppsc_ra": best["ra"],
                "hppsc_dec": best["dec_"],
                "hppsc_raerr": best["raerr"],
                "hppsc_decerr": best["decerr"],
                "hppsc_flux_mJy": best["flux"],
                "hppsc_snr": best["snr"],
                "hppsc_snrnoise": best["snrnoise"],
                "hppsc_stn": best["stn"],
                "hppsc_rms": best["rms"],
                "hppsc_strn": best["strn"],
                "hppsc_fratio": best["fratio"],
                "hppsc_fwhmxfit": best["fwhmxfit"],
                "hppsc_fwhmyfit": best["fwhmyfit"],
                "hppsc_flag_elong": best["flag_elong"],
                "hppsc_edgeflag": best["edgeflag"],
                "hppsc_flag_blend": best["flag_blend"],
                "hppsc_warmat": best["warmat"],
                "hppsc_obsid": best["obsid"],
                "hppsc_ssomapflag": best["ssomapflag"],
            })

    matches = pd.DataFrame(rows)
    out.execute("DROP TABLE IF EXISTS hppsc_nearest")
    out.execute("DROP TABLE IF EXISTS hppsc_subset")
    out.execute(NEAREST_SCHEMA)
    out.execute(SUBSET_SCHEMA)

    if not matches.empty:
        matches.to_sql("hppsc_nearest", out, if_exists="append", index=False)
        subset_cols = [
            "wav", "hppsc_name", "hppsc_band", "hppsc_ra", "hppsc_dec",
            "hppsc_raerr", "hppsc_decerr", "hppsc_flux_mJy", "hppsc_snr",
            "hppsc_snrnoise", "hppsc_stn", "hppsc_rms", "hppsc_strn",
            "hppsc_fratio", "hppsc_fwhmxfit", "hppsc_fwhmyfit",
            "hppsc_flag_elong", "hppsc_edgeflag", "hppsc_flag_blend",
            "hppsc_warmat", "hppsc_obsid", "hppsc_ssomapflag",
        ]
        agg = {c: "first" for c in subset_cols if c not in {"wav", "hppsc_name"}}
        agg["ObsId"] = "count"
        subset = (
            matches.groupby(["wav", "hppsc_name"], as_index=False)
            .agg(agg)
            .rename(columns={"ObsId": "match_count"})
        )
        subset = subset[subset_cols + ["match_count"]]
        subset.to_sql("hppsc_subset", out, if_exists="append", index=False)

    out.execute("CREATE INDEX IF NOT EXISTS idx_hppsc_nearest_obs_name_wav ON hppsc_nearest (ObsId, name, wav)")
    out.execute("CREATE INDEX IF NOT EXISTS idx_hppsc_nearest_hppsc ON hppsc_nearest (wav, hppsc_name)")
    out.execute("CREATE INDEX IF NOT EXISTS idx_hppsc_subset_obs ON hppsc_subset (hppsc_obsid, wav)")
    out.commit()

    n_sample = int(len(sample))
    n_matches = int(len(matches))
    n_subset = int(matches.groupby(["wav", "hppsc_name"]).ngroups if not matches.empty else 0)
    main.close()
    hppsc.close()
    out.close()
    return n_sample, n_matches, n_subset


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Match HPPSC sources to psffitting_python rows.")
    parser.add_argument("--main-db", type=Path,
                        default=here.parent / "databases" / "herscheldb.sqlite")
    parser.add_argument("--hppsc-db", type=Path,
                        default=here.parent / "databases" / "external" / "vizier.sqlite")
    parser.add_argument("--comparisons-db", type=Path,
                        default=here.parent / "databases" / "comparisons.sqlite",
                        help="DB the hppsc_nearest/hppsc_subset outputs are written to")
    parser.add_argument("--radius", type=float, default=6.0, help="match radius in arcsec")
    args = parser.parse_args()

    n_sample, n_matches, n_subset = build_matches(
        args.main_db, args.hppsc_db, args.comparisons_db, args.radius)
    print(f"Sample rows: {n_sample}")
    print(f"HPPSC nearest matches within {args.radius:g} arcsec: {n_matches}")
    print(f"Unique HPPSC catalogue rows in subset: {n_subset}")


if __name__ == "__main__":
    main()
