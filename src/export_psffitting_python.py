#!/usr/bin/env python
"""Export the consolidated PACS PSF-fitting catalogue (``tldr_pacs_all_sources``).

This is the **complete, unvetted** product: one row per (obsid, name, wavelength)
-- every source and every repeat, nothing collapsed. It ships with strong flux
caveats (see ``FLUX_WARNING``): not all fluxes are reliable, and classification 2
sources in high-cirrus fields can be badly contaminated, so the review flags must
be used to screen. The curated, repeat-merged focus sample (classification 1,3)
is the separate primary product ``tldr_pacs`` (``export_merged_catalog.py``).

A single, publication-ready table per (obsid, name, wavelength) that gathers the
things a reader actually needs: the FITS source name, the Simbad name, the
review flags, and the fluxes with the PSF->aperture correction already applied.

Columns, in order:

  - obsid, program (proposal the obsid came from), name (FITS), simbad_name,
    classification_flag
  - review flags from psf_observation_review: cirrus_{70,100,160}_flag,
    confusion_{70,100,160}_flag, large_offset_flag, last_checked
  - per-band geometry: wav, coverage, ra, de
  - converted PSF photometry: psf_flux, e_flux  (each = the raw
    psffitting_python value times the adopted PSF->aperture factor)
  - aperture photometry: apflux_corrected, rand_e_aper, aprad
    (rand_e_aper: if empty for a large-aperture source whose random-aperture
    sample was starved -- only Vega today -- it is estimated at export from
    same-aperture peers scaled by 1/sqrt(coverage); see
    _estimate_rand_e_aper_from_peers)
  - bg_var_flag (0/1/2): objective background-variation flag, rand_e_aper/e_flux
    crossing 1.5 / 2.5 (decision 2; mirrors the visual cirrus flag)
  - psf_aper_factor (the factor applied)
  - final_flux / final_flux_err / final_flux_kind: the adopted measurement --
    the converted PSF flux (and e_flux*factor) by default, or the aperture flux
    (and rand_e_aper) where a non-standard aperture was used.
  - chisq_dof, chisq_model, resid_model_corr, filename, xoff_arcsec, yoff_arcsec
    (chisq_model: model-weighted reduced chi-square, a cirrus-immune poor-fit
    detector ~1 for good fits; resid_model_corr: its signed companion. See
    psf_photometry.model_weighted_chisq. xoff_arcsec/yoff_arcsec: offset from the
    supposed position at the observation epoch to the fitted location, in arcsec
    -- the real source displacement, including any manual psf_offset nudge.)

The single source of truth for the correction is ``psf_calibration``. Two output
formats are supported: a CSV and a MySQL-style dump (CREATE TABLE + INSERTs).
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sqlite3
from pathlib import Path

from psf_calibration import adopted_source_flux, bg_var_flag


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DB = ROOT / "databases" / "herscheldb.sqlite"
DEFAULT_SOURCE_TABLE = "psffitting_python"
DEFAULT_OUT_STEM = ROOT / "products" / "tldr_pacs_all_sources"
CATALOG_TABLE = "tldr_pacs_all_sources"

# Prominent caveat carried in the dump header (this catalogue is everything,
# unvetted; the curated focus product is tldr_pacs / export_merged_catalog.py).
FLUX_WARNING = (
    "WARNING: this is the COMPLETE per-fit table -- one row per (obsid, name, "
    "wav), every source and every repeat, NOT collapsed.\n"
    "-- Fluxes are NOT all reliable: use classification_flag, the cirrus_* and "
    "confusion_* review flags, large_offset_flag, and bg_var_flag to screen.\n"
    "-- bg_var_flag (0/1/2) is an objective per-row background-variation flag "
    "(rand_e_aper/e_flux >= 1.5/2.5): >=1 means clear field structure.\n"
    "-- In particular classification_flag=2 sources (PPD/CTTS, in cirrus-rich "
    "clouds) in high-cirrus fields can be badly contaminated; we make no attempt "
    "to model cirrus, so those fluxes are likely unsuitable.\n"
    "-- For the curated, repeat-merged focus sample (classification 1,3) use "
    "tldr_pacs (export_merged_catalog.py)."
)

# (column, mysql type, value kind). Order defines the exported table layout.
COLUMNS = [
    ("obsid", "BIGINT", "int"),
    ("program", "VARCHAR(64)", "text"),
    ("name", "VARCHAR(255)", "text"),
    ("simbad_name", "VARCHAR(255)", "text"),
    ("classification_flag", "INT", "int"),
    ("cirrus_70_flag", "INT", "int"),
    ("cirrus_100_flag", "INT", "int"),
    ("cirrus_160_flag", "INT", "int"),
    ("confusion_70_flag", "INT", "int"),
    ("confusion_100_flag", "INT", "int"),
    ("confusion_160_flag", "INT", "int"),
    ("large_offset_flag", "INT", "int"),
    ("last_checked", "VARCHAR(40)", "text"),
    ("wav", "DOUBLE", "float"),
    ("coverage", "DOUBLE", "float"),
    ("ra", "DOUBLE", "float"),
    ("de", "DOUBLE", "float"),
    ("psf_flux", "DOUBLE", "float"),
    ("e_flux", "DOUBLE", "float"),
    ("apflux_corrected", "DOUBLE", "float"),
    ("rand_e_aper", "DOUBLE", "float"),
    ("bg_var_flag", "INT", "int"),
    ("aprad", "DOUBLE", "float"),
    ("psf_aper_factor", "DOUBLE", "float"),
    ("final_flux", "DOUBLE", "float"),
    ("final_flux_err", "DOUBLE", "float"),
    ("final_flux_kind", "VARCHAR(10)", "text"),
    ("chisq_dof", "DOUBLE", "float"),
    ("chisq_model", "DOUBLE", "float"),
    ("resid_model_corr", "DOUBLE", "float"),
    ("filename", "TEXT", "text"),
    ("xoff_arcsec", "DOUBLE", "float"),
    ("yoff_arcsec", "DOUBLE", "float"),
]
COLUMN_NAMES = [c[0] for c in COLUMNS]
COLUMN_KINDS = {c[0]: c[2] for c in COLUMNS}

SOURCE_QUERY = """
    SELECT p.ObsId, p.name, p.coverage, p.wav, p.ra, p.de,
           p.flux_uncorrected, p.e_flux, p.chisq_dof,
           p.chisq_model, p.resid_model_corr, p.filename,
           p.xoff_arcsec, p.yoff_arcsec, p.apflux_corrected, p.aprad,
           p.rand_e_aper,
           s.simbad_name, c.classification_flag, r.proposal AS program,
           r.cirrus_70_flag, r.cirrus_100_flag, r.cirrus_160_flag,
           r.confusion_70_flag, r.confusion_100_flag, r.confusion_160_flag,
           r.large_offset_flag, r.last_checked,
           pa.aperture AS ap_override
    FROM {table} AS p
    LEFT JOIN psf_source_simbad AS s
      ON p.ObsId = s.obsid AND p.name = s.name
    LEFT JOIN psf_source_classification AS c
      ON p.ObsId = c.obsid AND p.name = c.name
    LEFT JOIN psf_observation_review AS r
      ON p.ObsId = r.obsid
    LEFT JOIN psf_ap AS pa
      ON p.ObsId = pa.ObsId AND p.wav = pa.wav
    ORDER BY p.ObsId, p.name, p.wav
"""


def sql_table_name(out_stem: Path) -> str:
    """SQL table name = the output stem, sanitised to a valid identifier."""
    name = re.sub(r"[^A-Za-z0-9_]", "_", out_stem.name) or "catalog"
    if name[0].isdigit():
        name = "t_" + name
    return name


def quote_sqlite_identifier(name: str) -> str:
    text = str(name)
    if not text or "\x00" in text:
        raise ValueError(f"Unsafe SQLite identifier: {name!r}")
    return '"' + text.replace('"', '""') + '"'


def finite_float_or_none(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _estimate_rand_e_aper_from_peers(target_aprad, target_cov, donor_pool,
                                     exclude_obsid):
    """Estimate a missing ``rand_e_aper`` from other fits at the SAME aperture.

    ``rand_e_aper`` can come back empty when a very large aperture starves the
    coverage-matched random-aperture sample: the source-exclusion zone
    (1.2x the aperture radius) swallows the whole high-coverage region, leaving
    no clear sky to drop apertures on.  The only catalogue case is Vega (* alf
    Lyr), whose 50" aperture exceeds its small deep region (see the
    rand-e-aper memory note).

    As a pragmatic stand-in we take every *other* fit that used the same aperture
    radius, scale its noise to the target's depth assuming white-noise
    ``noise ~ 1/sqrt(coverage)`` (so ``re_scaled = re_donor *
    sqrt(cov_donor / cov_target)``), and robust-average (median).

    DELIBERATELY SIMPLE -- this WILL be wrong in some future cases; revisit if
    new starved sources appear (the principled fix is per-source
    1/sqrt(coverage) scaling done in the pipeline):
      - Donors are matched on aperture size ONLY, not band, so e.g. a 70um donor
        can scale a 100um estimate.  Fine when the only donor is the same star
        (Vega: its other obsid supplies 70 + 160um at 50"), crude in general
        because sky brightness, beam and pixel scale differ per band.
      - Pure 1/sqrt(coverage) ignores correlated noise and cirrus structure.
      - Returns ``None`` (error stays blank, as before) when no same-aperture
        donor with a usable coverage exists.
    """
    if target_aprad is None or target_cov is None or not (target_cov > 0):
        return None
    scaled = []
    for obsid, cov, re in donor_pool.get(round(float(target_aprad), 3), ()):
        if obsid == exclude_obsid or not (cov > 0) or not (re > 0):
            continue
        scaled.append(re * math.sqrt(cov / target_cov))
    if not scaled:
        return None
    scaled.sort()
    n = len(scaled)
    return scaled[n // 2] if n % 2 else 0.5 * (scaled[n // 2 - 1] + scaled[n // 2])


def build_rows(con: sqlite3.Connection, table: str = DEFAULT_SOURCE_TABLE):
    """Yield one catalogue row (a dict keyed by COLUMN_NAMES) per fit row."""

    query = SOURCE_QUERY.format(table=quote_sqlite_identifier(table))
    con.row_factory = sqlite3.Row
    raw = con.execute(query).fetchall()

    # Donor pool for the missing-rand_e_aper fallback below: every fit with a
    # usable random-aperture error, keyed by aperture size -> (obsid, cov, re).
    donor_pool: dict[float, list] = {}
    for r in raw:
        re = finite_float_or_none(r["rand_e_aper"])
        cov = finite_float_or_none(r["coverage"])
        ap = finite_float_or_none(r["aprad"])
        if re and re > 0 and cov and cov > 0 and ap is not None:
            donor_pool.setdefault(round(ap, 3), []).append((int(r["ObsId"]), cov, re))

    for r in raw:
        wav = r["wav"]
        flux_uncorrected = finite_float_or_none(r["flux_uncorrected"])
        e_flux = finite_float_or_none(r["e_flux"])
        apflux = finite_float_or_none(r["apflux_corrected"])
        rand_e_aper = finite_float_or_none(r["rand_e_aper"])
        override = r["ap_override"] is not None

        # Fallback: an aperture (resolved) source whose own random-aperture error
        # is missing -- estimate it from same-aperture peers scaled to its depth.
        # See _estimate_rand_e_aper_from_peers for the (fragile) assumptions.
        if override and (rand_e_aper is None or rand_e_aper <= 0):
            est = _estimate_rand_e_aper_from_peers(
                finite_float_or_none(r["aprad"]),
                finite_float_or_none(r["coverage"]), donor_pool, int(r["ObsId"]))
            if est is not None:
                rand_e_aper = est
                print(f"NOTE: estimated missing rand_e_aper for obsid "
                      f"{int(r['ObsId'])} {r['name']} {wav:g}um "
                      f"(aprad {finite_float_or_none(r['aprad'])}): {est * 1e3:.2f} mJy "
                      f"from same-aperture peers scaled to its coverage")

        final_flux, final_err, kind, factor = adopted_source_flux(
            wav, flux_uncorrected, apflux, e_flux, rand_e_aper,
            aperture_override=override,
        )
        # Convert the PSF-scale columns onto the aperture scale by the same factor.
        psf_flux = None if flux_uncorrected is None else flux_uncorrected * factor
        e_flux_c = None if e_flux is None else e_flux * factor

        yield {
            "obsid": int(r["ObsId"]),
            "program": r["program"],
            "name": r["name"],
            "simbad_name": r["simbad_name"],
            "classification_flag": r["classification_flag"],
            "cirrus_70_flag": r["cirrus_70_flag"],
            "cirrus_100_flag": r["cirrus_100_flag"],
            "cirrus_160_flag": r["cirrus_160_flag"],
            "confusion_70_flag": r["confusion_70_flag"],
            "confusion_100_flag": r["confusion_100_flag"],
            "confusion_160_flag": r["confusion_160_flag"],
            "large_offset_flag": r["large_offset_flag"],
            "last_checked": r["last_checked"],
            "wav": finite_float_or_none(wav),
            "coverage": finite_float_or_none(r["coverage"]),
            "ra": finite_float_or_none(r["ra"]),
            "de": finite_float_or_none(r["de"]),
            "psf_flux": psf_flux,
            "e_flux": e_flux_c,
            "apflux_corrected": apflux,
            "rand_e_aper": rand_e_aper,
            "bg_var_flag": bg_var_flag(rand_e_aper, e_flux),
            "aprad": finite_float_or_none(r["aprad"]),
            "psf_aper_factor": factor,
            "final_flux": finite_float_or_none(final_flux),
            "final_flux_err": finite_float_or_none(final_err),
            "final_flux_kind": kind,
            "chisq_dof": finite_float_or_none(r["chisq_dof"]),
            "chisq_model": finite_float_or_none(r["chisq_model"]),
            "resid_model_corr": finite_float_or_none(r["resid_model_corr"]),
            "filename": r["filename"],
            "xoff_arcsec": finite_float_or_none(r["xoff_arcsec"]),
            "yoff_arcsec": finite_float_or_none(r["yoff_arcsec"]),
        }


def _csv_value(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return value


def write_csv(rows, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(COLUMN_NAMES)
        for row in rows:
            writer.writerow([_csv_value(row[c]) for c in COLUMN_NAMES])
            count += 1
    return count


def _mysql_literal(value, kind: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NULL"
    if kind == "int":
        try:
            return str(int(value))
        except (TypeError, ValueError):
            return "NULL"
    if kind == "float":
        f = float(value)
        return repr(f) if math.isfinite(f) else "NULL"
    text = (
        str(value)
        .replace("\\", "\\\\")
        .replace("'", "\\'")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )
    return "'" + text + "'"


def write_mysql_dump(rows, out_path: Path, table: str = CATALOG_TABLE,
                     rows_per_insert: int = 500) -> int:
    """Write a mysqldump-style file: CREATE TABLE then batched INSERTs."""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    col_defs = ",\n".join(
        f"  `{name}` {sql_type} DEFAULT NULL" for name, sql_type, _ in COLUMNS
    )
    count = 0
    with out_path.open("w", newline="") as fh:
        fh.write("-- Consolidated PACS PSF catalogue (export_psffitting_python.py)\n")
        for line in FLUX_WARNING.splitlines():
            fh.write(line if line.startswith("--") else f"-- {line}")
            fh.write("\n")
        fh.write("SET NAMES utf8mb4;\n\n")
        fh.write(f"DROP TABLE IF EXISTS `{table}`;\n")
        fh.write(f"CREATE TABLE `{table}` (\n{col_defs}\n);\n\n")
        fh.write(f"LOCK TABLES `{table}` WRITE;\n")

        batch: list[str] = []

        def flush():
            if not batch:
                return
            fh.write(f"INSERT INTO `{table}` VALUES\n")
            fh.write(",\n".join(batch))
            fh.write(";\n")
            batch.clear()

        for row in rows:
            tuple_sql = "(" + ",".join(
                _mysql_literal(row[c], COLUMN_KINDS[c]) for c in COLUMN_NAMES
            ) + ")"
            batch.append(tuple_sql)
            count += 1
            if len(batch) >= rows_per_insert:
                flush()
        flush()

        fh.write(f"UNLOCK TABLES;\n")
    return count


def export(db_path: Path, out_stem: Path, fmt: str,
           table: str = DEFAULT_SOURCE_TABLE) -> None:
    db_uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    targets = ("csv", "sql") if fmt == "both" else (fmt,)
    for target in targets:
        with sqlite3.connect(db_uri, uri=True) as con:
            rows = build_rows(con, table)
            if target == "csv":
                out = out_stem.with_suffix(".csv")
                n = write_csv(rows, out)
            else:
                out = out_stem.with_suffix(".sql")
                n = write_mysql_dump(rows, out, table=sql_table_name(out_stem))
        print(f"Wrote {n} rows to {out}")
    print(f"NOTE: {FLUX_WARNING.splitlines()[0].replace('WARNING: ', '')}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the consolidated PACS PSF catalogue (CSV and/or MySQL dump)."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB,
                        help=f"SQLite DB path (default: {DEFAULT_DB})")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_STEM,
                        help=("Output path stem; .csv/.sql are appended per format, "
                              "and the SQL table is named after the stem "
                              f"(default: {DEFAULT_OUT_STEM})"))
    parser.add_argument("--format", choices=("csv", "sql", "both"), default="both",
                        help="Output format(s) to write (default: both)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export(args.db, args.out, args.format)


if __name__ == "__main__":
    main()
