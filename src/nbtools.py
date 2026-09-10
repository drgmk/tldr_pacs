"""Shared helpers for the validation notebook series (hdbpy/notebooks).

Keeps the notebooks short and consistent: one DB connector, one source loader
(psffitting_python joined to per-source classification and per-observation
cirrus, with a sample mask), the common constants, and the shared stats /
coordinate helpers (nmad, rsig, angular_sep_arcsec, pct_diff, flux_snr,
rolling_median). Notebooks add hdbpy to sys.path via their bootstrap cell, so
``import nbtools`` works from notebooks/.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# Critical numbers live in config (the single store, shared with the pipeline and
# the lightweight exporter); re-exported here for the notebooks, never redefined.
from config import (  # noqa: E402,F401
    WAVS, SAMPLE_FLAGS, COLOR_CORRECTION, MIPS_EFF_WAV,
    DEFAULT_APRAD as _APRAD_ALL,
)
from psf_calibration import PSF_APER_CORRECTION, adopted_source_flux  # noqa: E402,F401

__all__ = [
    "WAVS", "SAMPLE_FLAGS", "FOCUS_FLAGS", "COLOR_CORRECTION", "MIPS_EFF_WAV",
    "PSF_APER_CORRECTION", "adopted_source_flux", "DEFAULT_APRAD", "DB_PATH",
    "DEBRIS_DB", "nmad", "median_ci", "rsig", "angular_sep_arcsec",
    "pct_diff", "flux_snr", "rolling_median", "connect_ro",
    "is_xn_source_name", "merged_catalog", "sed_summary", "debris_catalog",
    "source_simbad_map", "load_fit_sources",
]

# Absolute so notebooks resolve the DB regardless of their working directory.
DB_PATH = str(Path(__file__).resolve().parent.parent / "databases" / "herscheldb.sqlite")
DEBRIS_DB = str(Path(__file__).resolve().parent.parent / "databases" / "external" / "debris_fulldepth.sqlite")
# Notebooks work in PACS only; expose the PACS subset of the aperture radii.
DEFAULT_APRAD = {w: _APRAD_ALL[w] for w in WAVS}   # arcsec
FOCUS_FLAGS = SAMPLE_FLAGS   # back-compat alias


# --- Common stats / coordinate helpers (consolidated from the notebooks) -------

def nmad(values):
    """Normalised median absolute deviation (a robust sigma). NaN-safe."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    return 1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v)))


def median_ci(values, confidence: float = 0.95, n_boot: int = 10000, seed: int = 0):
    """Bootstrap confidence interval for the median. NaN-safe, deterministic.

    Returns ``(lo, hi)`` at the given confidence level (default 95%), or
    ``(nan, nan)`` for empty input. Percentile bootstrap with a fixed seed so the
    interval is reproducible across runs; makes no normality assumption.
    """
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boot = np.median(rng.choice(v, size=(n_boot, v.size), replace=True), axis=1)
    tail = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot, [tail, 1.0 - tail])
    return (float(lo), float(hi))


def rsig(x, min_n: int = 20):
    """Robust sigma from the 16-84 percentile half-width (NaN if too few points)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (np.percentile(x, 84) - np.percentile(x, 16)) / 2.0 if len(x) > min_n else np.nan


def angular_sep_arcsec(ra1, dec1, ra2, dec2):
    """Small-angle separation in arcsec (cos(dec) on the RA term, mid-declination)."""
    dec_mid = np.deg2rad((np.asarray(dec1, float) + np.asarray(dec2, float)) / 2.0)
    dra = (np.asarray(ra1, float) - np.asarray(ra2, float)) * np.cos(dec_mid) * 3600.0
    ddec = (np.asarray(dec1, float) - np.asarray(dec2, float)) * 3600.0
    return np.hypot(dra, ddec)


def pct_diff(a, b):
    """Percent difference 100*(a-b)/b."""
    return 100.0 * (np.asarray(a, float) - np.asarray(b, float)) / np.asarray(b, float)


def flux_snr(flux, err):
    """|flux/err|, NaN where either is missing or err <= 0."""
    flux = np.asarray(flux, float)
    err = np.asarray(err, float)
    out = np.full_like(flux, np.nan, dtype=float)
    good = np.isfinite(flux) & np.isfinite(err) & (err > 0)
    out[good] = np.abs(flux[good] / err[good])
    return out


def rolling_median(x, y, window_factor=1.5, min_points=3, grid_points=80):
    """Moving median of y in a multiplicative [x/f, x*f] window on a log x-grid.

    Returns (xgrid, median) over the points where the window holds >= min_points.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0)
    x, y = x[ok], y[ok]
    if len(x) < min_points:
        return np.array([]), np.array([])
    xmin, xmax = np.nanmin(x), np.nanmax(x)
    if not (np.isfinite(xmin) and np.isfinite(xmax)) or xmin <= 0 or xmax <= xmin:
        return np.array([]), np.array([])
    xgrid = np.geomspace(xmin, xmax, grid_points)
    med = np.full_like(xgrid, np.nan)
    for i, x0 in enumerate(xgrid):
        in_win = (x >= x0 / window_factor) & (x <= x0 * window_factor)
        if int(in_win.sum()) >= min_points:
            med[i] = np.nanmedian(y[in_win])
    good = np.isfinite(med)
    return xgrid[good], med[good]


def connect_ro(db: str = DB_PATH) -> sqlite3.Connection:
    """Read-only SQLite connection."""
    return sqlite3.connect(f"file:{db}?mode=ro", uri=True)


def is_xn_source_name(name) -> bool:
    """True for manually added background extras (Target X1, X12, ...)."""
    return re.fullmatch(r".+X\d+", str(name).strip()) is not None


def merged_catalog(db: str = DB_PATH, classes=SAMPLE_FLAGS,
                   exclude_obsids=None) -> pd.DataFrame:
    """The merged catalogue (``tldr_pacs``): one adopted flux per (source, band).

    Wraps ``export_merged_catalog.build_merged`` so external-catalogue comparisons
    use the *same* deduplicated, inverse-variance-combined final flux as the
    published product (repeat observations merged). ``classes`` filters
    ``classification_flag`` before grouping (default the {1,3} sample; None keeps
    all). ``exclude_obsids`` drops specific observations before grouping for
    calibration-only diagnostics. Adds ``wav_i`` and mJy flux columns; flux
    columns stay in Jy too.
    """
    from export_merged_catalog import build_merged, Tol  # local import (heavy deps)
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        merged, _ = build_merged(con, Tol(),
                                 classes=tuple(classes) if classes else None,
                                 exclude_obsids=exclude_obsids)
    df = pd.DataFrame(merged)
    df["wav_i"] = df["wav"].round().astype(int)
    df["final_flux_mJy"] = pd.to_numeric(df["final_flux"], errors="coerce") * 1e3
    df["final_flux_err_mJy"] = pd.to_numeric(df["final_flux_err"], errors="coerce") * 1e3
    # per-estimator combined fluxes (PSF fit vs aperture, same source and scale)
    # so external comparisons can separate the two measurements.
    for src, dst in (("psf_flux", "psf_flux_mJy"), ("psf_flux_err", "psf_flux_err_mJy"),
                     ("apflux", "apflux_mJy"), ("apflux_err", "apflux_err_mJy")):
        if src in df.columns:
            df[dst] = pd.to_numeric(df[src], errors="coerce") * 1e3
    return df


def sed_summary(db: str = DB_PATH) -> pd.DataFrame:
    """The sdb SED-fit summary (``psf_sed_summary``), one row per source.

    Stellar (``teff``/``e_teff``, ``lstar``/``e_lstar``) and disk
    (``temp``/``e_temp``, ``ldisk_lstar``/``e_ldisk_lstar``) parameters keyed by
    ``simbad_name`` (an exact match to the focus sample). Populated by
    ``ingest_sed_results.py`` from ``paper/tldr_pacs.xml``: the coldest disk
    component is kept, spurious hot single-component disks (active binaries) are
    dropped, and diskless sources have NaN disk columns. Join to the catalogue on
    ``simbad_name``.
    """
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        return pd.read_sql_query(
            # """SELECT * FROM psf_sed_summary""",
            """SELECT sed.*, GROUP_CONCAT(obsid) AS obsids FROM psf_sed_summary AS sed
              left join psf_source_simbad using (simbad_name) 
              left join psf_source_classification using (name, obsid)
              group by sed.simbad_name""",
              con)


def debris_catalog(db: str = DEBRIS_DB) -> pd.DataFrame:
    """The final DEBRIS survey results (``debris_fulldepth.sqlite``), one row per
    source. Our parent survey's final PACS photometry + cold-disk model, the
    updated Sibthorpe et al. (2018) Table A1. Fluxes are in mJy
    (``f70_mjy``/``f100_mjy``/``f160_mjy`` measured, ``p*_mjy`` photosphere).
    Join to our sources by ``hd_num``/``hip_num`` (DEBRIS has no per-row
    coordinates). Built by ``ingest_debris_fulldepth.py``."""
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        return pd.read_sql_query("SELECT * FROM results", con)


def source_simbad_map(db: str = DB_PATH, table: str = "psffitting_python") -> pd.DataFrame:
    """Map (ObsId, name, wav_i) -> simbad_name, for attaching identities to the
    per-observation external-catalogue match tables (which key on FITS name)."""
    from export_psffitting_python import build_rows  # local import (heavy deps)
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        rows = list(build_rows(con, table))
    return pd.DataFrame([
        {"ObsId": r.get("obsid"), "name": r.get("name"),
         "wav_i": int(round(r["wav"])) if r.get("wav") is not None else None,
         "simbad_name": r.get("simbad_name")}
        for r in rows
    ])


def load_fit_sources(con: sqlite3.Connection,
                     default_aperture_only: bool = True,
                     drop_xn: bool = True) -> pd.DataFrame:
    """Return psffitting_python with per-source class and per-obs cirrus.

    Adds:
      sample      : classification_flag in SAMPLE_FLAGS (the analysis sample);
                    also exposed as ``focus`` for back-compat
      cirrus_flag : the cirrus flag for that row's wavelength (0/1/2)
    Error/flux columns are coerced to numeric. By default restricts to the
    default aperture per band and drops Xn background extras.
    """
    df = pd.read_sql_query(
        """SELECT p.ObsId, p.name, p.wav, p.ra, p.de,
                  p.flux_uncorrected, p.e_flux, p.apflux_corrected,
                  p.rand_e_aper, p.coverage, p.aprad, p.chisq_dof,
                  p.chisq_model, c.classification_flag,
                  r.cirrus_70_flag, r.cirrus_100_flag, r.cirrus_160_flag
           FROM psffitting_python p
           LEFT JOIN psf_source_classification c
                  ON p.ObsId = c.obsid AND p.name = c.name
           LEFT JOIN psf_observation_review r ON p.ObsId = r.obsid""", con)
    for col in ("ra", "de", "flux_uncorrected", "e_flux", "apflux_corrected",
                "rand_e_aper", "coverage", "aprad", "chisq_dof"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if drop_xn:
        df = df[~df.name.map(is_xn_source_name)]
    if default_aperture_only:
        df = df[df.wav.isin(DEFAULT_APRAD)]
        df = df[[abs(a - DEFAULT_APRAD[w]) < 1e-6 for a, w in zip(df.aprad, df.wav)]]
    df = df.copy()

    df["sample"] = df.classification_flag.isin(SAMPLE_FLAGS)
    df["focus"] = df["sample"]   # back-compat alias
    df["cirrus_flag"] = np.select(
        [df.wav == 70, df.wav == 100, df.wav == 160],
        [df.cirrus_70_flag, df.cirrus_100_flag, df.cirrus_160_flag],
        default=np.nan)
    return df.reset_index(drop=True)
