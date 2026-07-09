"""Find candidate sources to add to the fitting: cached Simbad stars that
coincide with an HPPSC PACS detection (within 6") but are not yet fitted.

Workflow:
  1. cross-match the cached ``simbad_sources`` against the full HPPSC v1 catalogue
     (``external/vizier.sqlite``, all bands) within ``--radius`` (default 6");
  2. for each matched Simbad star, check whether it is already fitted
     (nearest ``psffitting_python`` source) and which of our maps it sits in
     (nearest ``AllFits`` nominal pointing, emitted as a single joinable
     ``obsid``);
  3. score each candidate (``ms_score`` = likelihood of being a main-sequence
     star from ``otype``/``sp_type``; ``pacs_score`` = likelihood of being
     PACS-detectable from ``flux_v``/``flux_g`` and proper motion;
     ``priority = ms_score * pacs_score``);
  4. report the un-fitted matches as candidates and write them to a table.

This only finds candidates where the Simbad cache covers the field, so run
``cache_external_catalogs.py --all --footprint`` first to widen the cache.

NOTE ON USAGE: this was a one-off used to *look for extra sources to add* to the
fitting (Simbad stars sitting on an HPPSC detection but not yet fitted); it
writes the ``hppsc_simbad_candidates`` table in ``comparisons.sqlite`` for that
review. It is not part of the routine catalogue build and nothing downstream
reads its output -- kept (and promoted from archive/ to src/) so the candidate
table stays reproducible if the search is ever repeated.
"""

from __future__ import annotations

import argparse
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
import astropy.units as u

HERE = Path(__file__).resolve().parent
DEFAULT_DB = HERE.parent / "databases" / "herscheldb.sqlite"
DEFAULT_HPPSC = HERE.parent / "databases" / "external" / "vizier.sqlite"
HPPSC_TABLES = {70: "HPPSC_070_v1", 100: "HPPSC_100_v1", 160: "HPPSC_160_v1"}


def load_hppsc(hppsc_db: Path) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{hppsc_db}?mode=ro", uri=True)
    frames = []
    for wav, table in HPPSC_TABLES.items():
        df = pd.read_sql_query(
            f'SELECT name AS hppsc_name, ra AS hppsc_ra, dec_ AS hppsc_dec, '
            f'flux AS hppsc_flux, snr AS hppsc_snr FROM "{table}"', con)
        df["band"] = wav
        frames.append(df)
    con.close()
    h = pd.concat(frames, ignore_index=True)
    return h[np.isfinite(h.hppsc_ra) & np.isfinite(h.hppsc_dec)].reset_index(drop=True)


def nearest(src: SkyCoord, cat: SkyCoord):
    """Return (index, sep_arcsec) of the nearest cat entry for each src."""
    idx, sep2d, _ = src.match_to_catalog_sky(cat)
    return np.asarray(idx), sep2d.to(u.arcsec).value


# --- candidate scoring (heuristic) -----------------------------------------
# Two scores in [0, 1] per candidate (see _ms_score / _pacs_score):
#   ms_score   - likelihood the SIMBAD source is a main-sequence star
#   pacs_score - likelihood such a star is bright/near enough for PACS to detect
# Both are deliberately simple, transparent priors from the SIMBAD columns; the
# raw features are kept in the output so the scores can be audited/retuned.

# SIMBAD object types that are clearly NOT main-sequence stars.
_OT_NONSTELLAR = {
    'G', 'GiC', 'GiG', 'GiP', 'BiC', 'IG', 'PaG', 'GrG', 'ClG', 'SCG', 'EmG',
    'SBG', 'H2G', 'rG', 'LIN', 'AGN', 'Sy1', 'Sy2', 'Sy*', 'QSO', 'Bla', 'BLL',
    'Q?', 'AG?', 'Bz?', 'PN', 'PN?', 'HII', 'ISM', 'Cld', 'GNe', 'RNe', 'MoC',
    'DNe', 'glb', 'cor', 'SFR', 'HH', 'out', 'SNR', 'SN*', 'bub', 'sh', 'HVC',
    'Rad', 'mR', 'cm', 'mm', 'smm', 'HI', 'Mas', 'X', 'ULX', 'UX?', 'gam',
    'grb', 'ev', 'grv', 'gLe', 'gLS', 'LeG', 'LeQ',
}
# Pre-main-sequence / young stellar objects.
_OT_YOUNG = {'Y*O', 'Y*?', 'TT*', 'Or*', 'Ae*', 'FU*', 'pr*', 'pr?'}
# Evolved / post-MS / compact stars.
_OT_EVOLVED = {
    'WD*', 'WD?', 'RG*', 'RG?', 'AGB*', 'AB?', 'C*', 'C*?', 'S*', 'S*?', 'HB*',
    'HS*', 'HS?', 'sg*', 's*r', 's*b', 's*y', 'pA*', 'pA?', 'RR*', 'RR?', 'Ce*',
    'Ce?', 'cC*', 'Mi*', 'Mi?', 'OH*', 'OH?', 'LP*', 'LP?', 'Pu*', 'RV*', 'WV*',
    'WR*', 'WR?', 'BS*', 'gD*',
}
# Reasonably normal stars (single, binary, variable) -> plausibly MS.
_OT_STARS = {
    '*', '**', 'EB*', 'SB*', 'V*', 'V*?', 'BY*', 'RS*', 'Er*', 'Fl*', 'dS*',
    'Ro*', 'a2*', 'Em*', 'Be*', 'El*', 'bC*', 'Pe*', 'No*', 'LM*', 'BD*', 'BD?',
    '*?', 'Ir*', 'SX*',
}
_OT_HIGHPM = {'PM*', 'HPM*', 'PM?'}   # high proper-motion: very likely MS dwarf

# A luminosity class roman numeral preceded by a subclass digit (so peculiarity
# codes like the 'si' in 'B9si' don't masquerade as class I).
_LUM = re.compile(r'[0-9.]\s*(III|II|IV|VI|V|I)')
_LUM_SCORE = {'V': 0.95, 'IV': 0.70, 'VI': 0.30,
              'III': 0.08, 'II': 0.06, 'I': 0.05}


def _ms_prior_otype(ot: str) -> float:
    ot = (ot or '').strip()
    if not ot:
        return 0.3
    if ot in _OT_HIGHPM:
        return 0.85
    if ot in _OT_NONSTELLAR:
        return 0.02
    if ot in _OT_YOUNG:
        return 0.10
    if ot in _OT_EVOLVED:
        return 0.05
    if ot in _OT_STARS:
        return 0.6
    if ot.endswith('G') or ot.startswith('Gi'):
        return 0.05
    if ot.endswith('*'):
        return 0.5
    return 0.3


def _ms_prior_sptype(sp: str):
    """MS prior from an MK spectral type, or None if uninformative."""
    raw = (sp or '').strip()
    if not raw:
        return None
    if raw.startswith('sd') or raw.startswith('esd'):
        return 0.30                                   # subdwarf
    if raw[0] == 'd' and len(raw) > 1 and raw[1] in 'OBAFGKM':
        return 0.95                                   # dwarf (old notation)
    if raw[0] == 'g' and len(raw) > 1 and raw[1] in 'OBAFGKM':
        return 0.08                                   # giant (old notation)
    s = raw.upper()
    if re.match(r'D[ABCOQZX]', s):
        return 0.02                                   # white dwarf
    if not re.match(r'[OBAFGKML]', s):
        return None
    m = _LUM.search(s)
    if m:
        return _LUM_SCORE[m.group(1)]
    return 0.60                                        # spectral class only


def _ms_score(otype, sp_type) -> float:
    o = _ms_prior_otype(otype)
    s = _ms_prior_sptype(sp_type)
    if s is None:
        return round(o, 3)
    return round(0.25 * o + 0.75 * s, 3)               # spectral type dominates


def _mag_score(mag) -> float:
    # logistic in V (or g) magnitude: brighter -> more likely PACS-detectable
    if mag is None or not np.isfinite(mag):
        return 0.3
    return float(1.0 / (1.0 + np.exp((mag - 8.5) / 2.0)))


def _pm_score(pmra, pmdec) -> float:
    # high total proper motion -> nearby star -> brighter far-IR photosphere
    if pmra is None or pmdec is None or not (np.isfinite(pmra) and np.isfinite(pmdec)):
        return 0.3
    return float(1.0 - np.exp(-float(np.hypot(pmra, pmdec)) / 50.0))


def _pacs_score(flux_v, flux_g, pmra, pmdec) -> float:
    mag = flux_v if (flux_v is not None and np.isfinite(flux_v)) else flux_g
    return round(0.6 * _mag_score(mag) + 0.4 * _pm_score(pmra, pmdec), 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--hppsc-db", type=Path, default=DEFAULT_HPPSC)
    ap.add_argument("--radius", type=float, default=6.0,
                    help="Simbad-HPPSC match radius, arcsec (default 6)")
    ap.add_argument("--fitted-radius", type=float, default=6.0,
                    help="treat as already fitted if a psffitting source is within this, arcsec")
    ap.add_argument("--map-radius-arcmin", type=float, default=8.0,
                    help="treat as 'in one of our maps' if within this of an AllFits pointing")
    ap.add_argument("--hppsc-min-snr", type=float, default=3.0)
    ap.add_argument("--comparisons-db", type=Path,
                    default=HERE.parent / "databases" / "comparisons.sqlite",
                    help="DB the candidate table is written to")
    ap.add_argument("--out-table", default="hppsc_simbad_candidates",
                    help="table written to --comparisons-db (empty string to skip writing)")
    args = ap.parse_args()

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    sim = pd.read_sql_query(
        "SELECT main_id, ra, dec, otype, sp_type, flux_v, flux_g, pmra, pmdec "
        "FROM simbad_sources WHERE ra IS NOT NULL AND dec IS NOT NULL", con)
    fit = pd.read_sql_query("SELECT ObsId, name, ra, de FROM psffitting_python", con)
    af = pd.read_sql_query(
        "SELECT obsid, object, proposal, ra_nom, dec_nom FROM AllFits "
        "WHERE ra_nom IS NOT NULL", con).drop_duplicates("obsid")
    con.close()
    hp = load_hppsc(args.hppsc_db)
    hp = hp[hp.hppsc_snr >= args.hppsc_min_snr].reset_index(drop=True)
    print(f"cached simbad: {len(sim)} | HPPSC (S/N>={args.hppsc_min_snr:g}): {len(hp)} | "
          f"fitted sources: {len(fit)}")

    sc_sim = SkyCoord(sim.ra.values * u.deg, sim.dec.values * u.deg)
    sc_hp = SkyCoord(hp.hppsc_ra.values * u.deg, hp.hppsc_dec.values * u.deg)
    sc_fit = SkyCoord(fit.ra.values * u.deg, fit.de.values * u.deg)
    sc_af = SkyCoord(af.ra_nom.values * u.deg, af.dec_nom.values * u.deg)

    # 1) Simbad star <-> nearest HPPSC detection
    hi, hsep = nearest(sc_sim, sc_hp)
    matched = hsep <= args.radius
    m = sim[matched].copy()
    m["hppsc_sep"] = hsep[matched]
    for c in ("hppsc_name", "band", "hppsc_flux", "hppsc_snr"):
        m[c] = hp.iloc[hi[matched]][c].values

    # 2) already fitted? which of our maps?
    fi, fsep = nearest(SkyCoord(m.ra.values * u.deg, m.dec.values * u.deg), sc_fit)
    m["fit_sep"] = fsep
    m["fitted"] = fsep <= args.fitted_radius
    ai, asep = nearest(SkyCoord(m.ra.values * u.deg, m.dec.values * u.deg), sc_af)
    # AllFits.obsid is a comma-joined scan pair ("1342203715,1342203716"); the
    # first element is the single ObsId used by psffitting_python / the products,
    # so emit just that as the joinable key.
    m["obsid"] = [int(str(o).split(",")[0])
                  for o in af.iloc[ai]["obsid"].astype(str).values]
    m["map_object"] = af.iloc[ai]["object"].values
    m["map_sep_arcmin"] = asep / 60.0
    m["in_our_map"] = m.map_sep_arcmin <= args.map_radius_arcmin

    print(f"\nSimbad stars with an HPPSC match within {args.radius:g}\": {len(m)}")
    print(f"  already fitted (<= {args.fitted_radius:g}\"): {int(m.fitted.sum())}")
    cand = m[~m.fitted & m.in_our_map].copy()
    print(f"  CANDIDATES to add (un-fitted, within {args.map_radius_arcmin:g}' of a map): {len(cand)}")
    print(f"  un-fitted but outside our maps: {int((~m.fitted & ~m.in_our_map).sum())}")

    # 3) heuristic scores: P(main-sequence star) and P(detected by PACS)
    cand["ms_score"] = [_ms_score(o, s)
                        for o, s in zip(cand.otype, cand.sp_type)]
    cand["pacs_score"] = [_pacs_score(v, g, pr, pd_)
                          for v, g, pr, pd_ in zip(cand.flux_v, cand.flux_g,
                                                   cand.pmra, cand.pmdec)]
    cand["priority"] = (cand.ms_score * cand.pacs_score).round(3)
    cand = cand.sort_values(["priority", "ms_score"], ascending=False)

    cols = ["main_id", "obsid", "map_object", "ra", "dec",
            "otype", "sp_type", "flux_v", "flux_g", "pmra", "pmdec",
            "band", "hppsc_flux", "hppsc_snr", "hppsc_sep", "fit_sep",
            "map_sep_arcmin", "ms_score", "pacs_score", "priority"]
    if len(cand):
        with pd.option_context("display.width", 240, "display.max_columns", 30,
                               "display.max_rows", 60):
            print("\nCandidate sources to add to the fitting (by priority):")
            print(cand[cols].round({"ra": 5, "dec": 5, "flux_v": 1, "flux_g": 1,
                                    "pmra": 1, "pmdec": 1, "hppsc_sep": 2,
                                    "fit_sep": 1, "map_sep_arcmin": 2}).to_string(index=False))

    if args.out_table and len(cand):
        w = sqlite3.connect(args.comparisons_db)
        cand2 = cand[cols].copy()
        cand2["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cand2.to_sql(args.out_table, w, if_exists="replace", index=False)
        w.close()
        print(f"\nWrote {len(cand2)} candidate(s) to {args.comparisons_db}::{args.out_table}")


if __name__ == "__main__":
    main()
