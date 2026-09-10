#!/usr/bin/env python
"""Export the *merged* PACS catalogue: one adopted flux per (source, band).

The per-fit catalogue (``export_psffitting_python.py``) has one row per
(obsid, name, wavelength).  A physical source is usually observed many times --
every 70- and 100-µm AOR also yields a 160-µm (red-channel) map, and bright
fiducials (e.g. * gam Dra) are revisited dozens of times -- so a single star
carries many rows of the *same* band that should be presented as one number.

This script collapses those repeats.  Only sources with a ``simbad_name`` are
merged (rows without one are field extras added to individual maps -- not the
focus here -- so they are skipped rather than matched on the unreliable FITS
name).  Sources are grouped by ``simbad_name`` and band, and the per-row adopted
fluxes (``final_flux`` / ``final_flux_err`` from
``export_psffitting_python.build_rows`` -- the single source of truth for the
PSF->aperture correction) are combined by inverse-variance weighting::

    F   = Σ wᵢ fᵢ / Σ wᵢ          wᵢ = 1 / eᵢ²
    σ_f = 1 / sqrt(Σ wᵢ)          (formal IVW error)
    s   = sqrt( Σ wᵢ (fᵢ−F)² / Σ wᵢ )     (weighted scatter of the points;
                                            = |Δ|/2 for two equal-weight points)
    σ   = sqrt( σ_f² + s² )       (reported error)

The scatter term ``s`` (the "flux difference" added in quadrature) keeps the
reported error sensible when repeats disagree by more than their formal errors.

The merged table keeps only what survives averaging: identity, combined review
flags, band, mean position, aprad, and the merged flux.  Per-fit detail that
does not average -- offsets, filenames, chisq, the PSF/aperture factor, the raw
PSF/aperture fluxes, coverage -- is dropped.  If a group mixes PSF and aperture
rows (it should not, once the upstream overrides are reconciled) the aperture
rows win: a default-aperture PSF flux on an extended source is the wrong
estimator.

This is the **primary** published product (default stem ``tldr_pacs``): by
default it keeps only the focus stellar/disk sample (``classification_flag`` in
{1, 3}; ``--classes`` to change, ``--classes all`` to keep everything).  The
full per-fit table with every source and its flux caveats is the separate
``tldr_pacs_all_sources`` export (``export_psffitting_python.py``).

A ``--dry-run`` pass writes nothing and instead reports, per group, whether the
constituents are mutually consistent: identity columns (simbad_name, flags,
aprad) should be uniform; measurements (ra, dec, chisq, flux, err) should be
similar.  Rows that look like outliers are flagged so the thresholds can be
tuned before a real export.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

from export_psffitting_python import (
    build_rows,
    finite_float_or_none,
    sql_table_name,
    _mysql_literal,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_DB = ROOT / "databases" / "herscheldb.sqlite"
DEFAULT_OUT_STEM = ROOT / "products" / "tldr_pacs"
DEFAULT_CLASSES = (1, 3)        # the focus stellar/disk sample

# Merged-table layout.  (column, mysql type, value kind).
COLUMNS = [
    ("simbad_name", "VARCHAR(255)", "text"),
    ("name", "VARCHAR(255)", "text"),          # distinct FITS name(s), '|'-joined
    ("program", "VARCHAR(128)", "text"),       # distinct proposal(s), '|'-joined
    ("classification_flag", "INT", "int"),
    ("wav", "DOUBLE", "float"),
    ("n_obs", "INT", "int"),
    ("obsids", "TEXT", "text"),                # comma-joined obsids that went in
    ("ra", "DOUBLE", "float"),
    ("de", "DOUBLE", "float"),
    ("aprad", "DOUBLE", "float"),
    ("cirrus_flag", "INT", "int"),             # this band's cirrus flag, OR-combined
    ("confusion_flag", "INT", "int"),          # this band's confusion flag, OR-combined
    ("large_offset_flag", "INT", "int"),       # OR-combined
    ("last_checked", "VARCHAR(40)", "text"),   # latest
    ("final_flux", "DOUBLE", "float"),
    ("final_flux_err", "DOUBLE", "float"),
    ("final_flux_kind", "VARCHAR(10)", "text"),  # 'psf', 'aper', or 'mixed'
    ("n_flagged", "INT", "int"),               # constituents flagged by the checks
]
COLUMN_NAMES = [c[0] for c in COLUMNS]
COLUMN_KINDS = {c[0]: c[2] for c in COLUMNS}


# ---------------------------------------------------------------------------
# tunable consistency thresholds (defaults; overridable on the CLI)
# ---------------------------------------------------------------------------
class Tol:
    pos_arcsec = 5.0      # position outlier: sep from group median position
    flux_nsigma = 5.0     # flux outlier: |f-med| / scale  >  nsigma
    flux_frac = 0.02      # ...where scale = max(nmad, eᵢ, flux_frac*|med|)
    err_factor = 5.0      # err outlier: eᵢ/median(e) outside [1/f, f]
    chisq_factor = 5.0    # chisq outlier: chisq_dof/median(chisq) above this
    chisq_max = math.inf  # ...or an absolute chisq_dof cap (off by default:
                          # bright sources are intrinsically hard everywhere,
                          # so the relative check is the meaningful one)


def _angsep_arcsec(ra, de, ra0, de0):
    cd = math.cos(math.radians(de0))
    return math.hypot((ra - ra0) * cd, de - de0) * 3600.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return None
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def _nmad(xs, med):
    if not xs:
        return 0.0
    return 1.4826 * _median([abs(x - med) for x in xs])


# ---------------------------------------------------------------------------
# grouping
# ---------------------------------------------------------------------------
def collect_groups(rows):
    """rows -> {(simbad_name, band): [row, ...]}.

    Only sources with a ``simbad_name`` are merged.  Rows without one are field
    extras added to individual maps; they would only ever form single-row "merged"
    groups, so we skip them rather than match on the (unreliable) FITS name.
    """
    groups = defaultdict(list)
    for r in rows:
        wav = r.get("wav")
        sid = r.get("simbad_name")
        if wav is None or sid in (None, ""):
            continue
        groups[(str(sid), int(round(wav)))].append(r)
    return groups


# ---------------------------------------------------------------------------
# merge maths
# ---------------------------------------------------------------------------
def combine_flux(fluxes, errs):
    """Inverse-variance combine; return (F, sigma, n_used).

    Rows with a non-finite or non-positive error are excluded from the weight
    (they still inform nothing reliable).  If no row has a usable error, fall
    back to a plain mean with the population scatter as the error.
    """
    pairs = [(f, e) for f, e in zip(fluxes, errs)
             if f is not None and math.isfinite(f)
             and e is not None and math.isfinite(e) and e > 0]
    if not pairs:
        vals = [f for f in fluxes if f is not None and math.isfinite(f)]
        if not vals:
            return None, None, 0
        F = sum(vals) / len(vals)
        s = math.sqrt(sum((v - F) ** 2 for v in vals) / len(vals)) if len(vals) > 1 else None
        return F, s, len(vals)

    w = [1.0 / e ** 2 for _, e in pairs]
    W = sum(w)
    F = sum(wi * f for wi, (f, _) in zip(w, pairs)) / W
    sigma_formal = 1.0 / math.sqrt(W)
    if len(pairs) > 1:
        var = sum(wi * (f - F) ** 2 for wi, (f, _) in zip(w, pairs)) / W
        scatter = math.sqrt(max(var, 0.0))
    else:
        scatter = 0.0
    sigma = math.hypot(sigma_formal, scatter)
    return F, sigma, len(pairs)


# ---------------------------------------------------------------------------
# consistency checks (dry run)
# ---------------------------------------------------------------------------
def check_group(rows, tol: Tol):
    """Return (uniformity_problems, per_row_flags).

    uniformity_problems: list of strings for identity columns that disagree.
    per_row_flags: list (one per input row) of lists of reason strings.
    """
    flags = [[] for _ in rows]
    problems = []

    # --- identity columns that must be uniform -----------------------------
    def distinct(col):
        return sorted({r.get(col) for r in rows if r.get(col) not in (None, "")})

    for col in ("simbad_name", "aprad", "classification_flag"):
        d = distinct(col)
        if len(d) > 1:
            problems.append(f"{col} not uniform: {d}")

    # --- positions ---------------------------------------------------------
    ras = [r["ra"] for r in rows if r.get("ra") is not None]
    des = [r["de"] for r in rows if r.get("de") is not None]
    if ras and des:
        ra0, de0 = _median(ras), _median(des)
        for i, r in enumerate(rows):
            if r.get("ra") is None or r.get("de") is None:
                continue
            sep = _angsep_arcsec(r["ra"], r["de"], ra0, de0)
            if sep > tol.pos_arcsec:
                flags[i].append(f"pos {sep:.1f}\"")

    # --- flux --------------------------------------------------------------
    fs = [(i, r["final_flux"]) for i, r in enumerate(rows)
          if r.get("final_flux") is not None and math.isfinite(r["final_flux"])]
    if len(fs) > 1:
        vals = [f for _, f in fs]
        med = _median(vals)
        nmad = _nmad(vals, med)
        for i, f in fs:
            e = rows[i].get("final_flux_err") or 0.0
            scale = max(nmad, e, tol.flux_frac * abs(med))
            if scale > 0 and abs(f - med) / scale > tol.flux_nsigma:
                flags[i].append(f"flux {f:.4g} vs med {med:.4g}")

    # --- err ---------------------------------------------------------------
    es = [(i, r["final_flux_err"]) for i, r in enumerate(rows)
          if r.get("final_flux_err") not in (None,) and r["final_flux_err"]
          and math.isfinite(r["final_flux_err"]) and r["final_flux_err"] > 0]
    if len(es) > 1:
        med = _median([e for _, e in es])
        if med and med > 0:
            for i, e in es:
                ratio = e / med
                if ratio > tol.err_factor or ratio < 1.0 / tol.err_factor:
                    flags[i].append(f"err x{ratio:.1f}")

    # --- chisq -------------------------------------------------------------
    cs = [(i, r["chisq_dof"]) for i, r in enumerate(rows)
          if r.get("chisq_dof") is not None and math.isfinite(r["chisq_dof"])]
    if cs:
        med = _median([c for _, c in cs]) or 0.0
        for i, c in cs:
            if c > tol.chisq_max or (med > 0 and c / med > tol.chisq_factor):
                flags[i].append(f"chisq {c:.1f}")

    return problems, flags


# ---------------------------------------------------------------------------
# build merged rows
# ---------------------------------------------------------------------------
_BAND_FLAG = {70: ("cirrus_70_flag", "confusion_70_flag"),
              100: ("cirrus_100_flag", "confusion_100_flag"),
              160: ("cirrus_160_flag", "confusion_160_flag")}


def _or_flag(rows, col):
    vals = [r.get(col) for r in rows if r.get(col) is not None]
    return max(vals) if vals else None


def _join_distinct(rows, col, sep="|"):
    seen = []
    for r in rows:
        v = r.get(col)
        if v not in (None, "") and v not in seen:
            seen.append(v)
    return sep.join(str(v) for v in seen) if seen else None


def merge_group(key, rows, n_flagged):
    ident, band = key
    cirrus_col, conf_col = _BAND_FLAG.get(band, (None, None))

    # When a group mixes PSF and aperture rows (should not happen once the
    # upstream aperture overrides are reconciled), default to the aperture rows:
    # a default-aperture PSF flux on a source someone flagged as extended is the
    # wrong estimator, so the PSF rows are dropped from the combine.
    kinds = sorted({r.get("final_flux_kind") for r in rows
                    if r.get("final_flux_kind") not in (None, "")})
    flux_rows = rows
    if len(kinds) > 1 and "aperture" in kinds:
        flux_rows = [r for r in rows if r.get("final_flux_kind") == "aperture"]
    flux_kind = kinds[0] if len(kinds) == 1 else ("aperture" if kinds else None)

    F, sigma, _ = combine_flux(
        [r.get("final_flux") for r in flux_rows],
        [r.get("final_flux_err") for r in flux_rows],
    )

    # Per-estimator combines over *all* rows (not just the adopted kind), on the
    # common aperture-corrected scale (build_rows already scaled psf_flux/e_flux
    # by psf_aper_factor). These are NOT published columns -- they exist so the
    # external-catalogue comparison can show the PSF and aperture measurements
    # side by side (same source, both estimators) rather than only the adopted
    # one. For point sources the two agree; for resolved sources they diverge.
    Fpsf, sigpsf, _ = combine_flux(
        [r.get("psf_flux") for r in rows],
        [r.get("e_flux") for r in rows],
    )
    Faper, sigaper, _ = combine_flux(
        [r.get("apflux_corrected") for r in rows],
        [r.get("rand_e_aper") for r in rows],
    )

    ras = [r["ra"] for r in rows if r.get("ra") is not None]
    des = [r["de"] for r in rows if r.get("de") is not None]
    aprads = sorted({r.get("aprad") for r in rows if r.get("aprad") is not None})
    cflags = sorted({r.get("classification_flag") for r in rows
                     if r.get("classification_flag") is not None})
    checks = [r.get("last_checked") for r in rows if r.get("last_checked")]

    return {
        "simbad_name": ident,
        "name": _join_distinct(rows, "name"),
        "program": _join_distinct(rows, "program"),
        "classification_flag": cflags[0] if cflags else None,
        "wav": float(band),
        "n_obs": len(rows),
        "obsids": ",".join(str(r["obsid"]) for r in rows),
        "ra": sum(ras) / len(ras) if ras else None,
        "de": sum(des) / len(des) if des else None,
        "aprad": aprads[0] if aprads else None,
        "cirrus_flag": _or_flag(rows, cirrus_col) if cirrus_col else None,
        "confusion_flag": _or_flag(rows, conf_col) if conf_col else None,
        "large_offset_flag": _or_flag(rows, "large_offset_flag"),
        "last_checked": max(checks) if checks else None,
        "final_flux": finite_float_or_none(F),
        "final_flux_err": finite_float_or_none(sigma),
        "final_flux_kind": flux_kind,
        "n_flagged": n_flagged,
        # per-estimator combines (not published; for the external comparison)
        "psf_flux": finite_float_or_none(Fpsf),
        "psf_flux_err": finite_float_or_none(sigpsf),
        "apflux": finite_float_or_none(Faper),
        "apflux_err": finite_float_or_none(sigaper),
    }


def build_merged(con, tol: Tol, table="psffitting_python", classes=DEFAULT_CLASSES,
                 exclude_obsids=None):
    """Return (merged_rows, report) where report is a list of group findings.

    ``classes`` filters fit rows by ``classification_flag`` *before* grouping
    (default {1,3}, the focus stellar/disk sample); pass ``None`` to keep all.
    ``exclude_obsids`` optionally drops specific observations before grouping,
    useful for calibration-only checks that need to omit non-standard products
    without changing the published catalogue default.
    """
    rows = build_rows(con, table)
    if classes is not None:
        keep = set(classes)
        rows = [r for r in rows if r.get("classification_flag") in keep]
    if exclude_obsids:
        drop = {int(o) for o in exclude_obsids}
        rows = [r for r in rows if int(r.get("obsid")) not in drop]
    groups = collect_groups(rows)
    merged, report = [], []
    for key in sorted(groups, key=lambda k: (k[0], k[1])):
        rows = groups[key]
        problems, flags = check_group(rows, tol)
        n_flagged = sum(1 for f in flags if f)
        merged.append(merge_group(key, rows, n_flagged))
        if problems or n_flagged:
            report.append((key, rows, problems, flags))
    return merged, report


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def write_csv(rows, out_path):
    import csv
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(COLUMN_NAMES)
        for r in rows:
            w.writerow(["" if r[c] is None or (isinstance(r[c], float) and math.isnan(r[c]))
                        else r[c] for c in COLUMN_NAMES])
    return len(rows)


def write_mysql_dump(rows, out_path, table, rows_per_insert=500):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    col_defs = ",\n".join(f"  `{n}` {t} DEFAULT NULL" for n, t, _ in COLUMNS)
    with out_path.open("w", newline="") as fh:
        fh.write("-- Merged PACS PSF catalogue (export_merged_catalog.py)\n")
        fh.write("SET NAMES utf8mb4;\n\n")
        fh.write(f"DROP TABLE IF EXISTS `{table}`;\n")
        fh.write(f"CREATE TABLE `{table}` (\n{col_defs}\n);\n\n")
        fh.write(f"LOCK TABLES `{table}` WRITE;\n")
        batch = []

        def flush():
            if not batch:
                return
            fh.write(f"INSERT INTO `{table}` VALUES\n")
            fh.write(",\n".join(batch))
            fh.write(";\n")
            batch.clear()

        for r in rows:
            batch.append("(" + ",".join(_mysql_literal(r[c], COLUMN_KINDS[c])
                                        for c in COLUMN_NAMES) + ")")
            if len(batch) >= rows_per_insert:
                flush()
        flush()
        fh.write("UNLOCK TABLES;\n")
    return len(rows)


def print_report(report, tol: Tol, limit=None):
    n_groups = len(report)
    n_uniform = sum(1 for _, _, p, _ in report if p)
    n_rowflag = sum(sum(1 for f in flags if f) for _, _, _, flags in report)
    print(f"\n=== consistency report ({n_groups} groups with findings) ===")
    print(f"groups with non-uniform identity columns: {n_uniform}")
    print(f"individual rows flagged as outliers      : {n_rowflag}")
    cap = "off" if not math.isfinite(tol.chisq_max) else f"{tol.chisq_max:g}"
    print(f"thresholds: pos<={tol.pos_arcsec}\" flux>{tol.flux_nsigma}sig|"
          f"{tol.flux_frac:.0%} err x{tol.err_factor} "
          f"chisq x{tol.chisq_factor} (abs {cap})\n")
    shown = report if limit is None else report[:limit]
    for (ident, band), rows, problems, flags in shown:
        tag = f"{ident} [{band}µm] n={len(rows)}"
        print(f"- {tag}")
        for p in problems:
            print(f"    ! {p}")
        for r, fl in zip(rows, flags):
            if fl:
                print(f"    obs {r['obsid']}: {', '.join(fl)}")
    if limit is not None and len(report) > limit:
        print(f"\n(... {len(report) - limit} more groups; raise --report-limit)")


def print_obsids(report):
    """Comma-delimited obsid list for the flagged groups, grouped by source.

    Each source's obsids are de-duplicated across its bands, sorted, and kept
    adjacent, so the list can be pasted into fitinspector to step through all
    observations of one merged source before moving to the next.
    """
    from collections import OrderedDict
    by_src = OrderedDict()                       # report is already sorted by source
    for (ident, _band), rows, _problems, _flags in report:
        seen = by_src.setdefault(ident, [])
        for r in rows:
            o = int(r["obsid"])
            if o not in seen:
                seen.append(o)
    ordered = [o for obs in by_src.values() for o in sorted(obs)]
    print(f"# {len(by_src)} flagged sources, {len(ordered)} obsids "
          f"(grouped by source):")
    print(",".join(str(o) for o in ordered))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_STEM,
                    help=f"output stem (default: {DEFAULT_OUT_STEM})")
    ap.add_argument("--format", choices=("csv", "sql", "both"), default="both")
    ap.add_argument("--classes", default=",".join(str(c) for c in DEFAULT_CLASSES),
                    help="comma-separated classification_flag values to keep "
                         f"(default {','.join(str(c) for c in DEFAULT_CLASSES)}; "
                         "'all' keeps every class)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report consistency only; write nothing")
    ap.add_argument("--obsids", action="store_true",
                    help="dry-run sub-mode: print a comma-delimited obsid list for "
                         "the flagged groups (grouped by source) for fitinspector")
    ap.add_argument("--report-limit", type=int, default=40,
                    help="max groups to list in the dry-run report (default 40)")
    ap.add_argument("--pos-arcsec", type=float, default=Tol.pos_arcsec)
    ap.add_argument("--flux-nsigma", type=float, default=Tol.flux_nsigma)
    ap.add_argument("--flux-frac", type=float, default=Tol.flux_frac)
    ap.add_argument("--err-factor", type=float, default=Tol.err_factor)
    ap.add_argument("--chisq-max", type=float, default=Tol.chisq_max)
    ap.add_argument("--chisq-factor", type=float, default=Tol.chisq_factor)
    return ap.parse_args()


def main():
    args = parse_args()
    tol = Tol()
    tol.pos_arcsec = args.pos_arcsec
    tol.flux_nsigma = args.flux_nsigma
    tol.flux_frac = args.flux_frac
    tol.err_factor = args.err_factor
    tol.chisq_max = args.chisq_max
    tol.chisq_factor = args.chisq_factor

    if args.classes.strip().lower() in ("all", ""):
        classes = None
    else:
        classes = tuple(int(c) for c in args.classes.split(",") if c.strip())

    db_uri = f"file:{args.db.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(db_uri, uri=True) as con:
        merged, report = build_merged(con, tol, classes=classes)

    sel = "all" if classes is None else ",".join(str(c) for c in classes)
    n_multi = sum(1 for r in merged if r["n_obs"] > 1)
    print(f"merged groups: {len(merged)}  (classes={sel}; "
          f"from repeats: {n_multi} have n_obs>1)")

    if args.obsids:                              # dry-run sub-mode
        print_obsids(report)
        return
    if args.dry_run:
        print_report(report, tol, limit=args.report_limit)
        print("\n(dry-run: nothing written)")
        return

    targets = ("csv", "sql") if args.format == "both" else (args.format,)
    for t in targets:
        if t == "csv":
            out = args.out.with_suffix(".csv")
            n = write_csv(merged, out)
        else:
            out = args.out.with_suffix(".sql")
            n = write_mysql_dump(merged, out, table=sql_table_name(args.out))
        print(f"Wrote {n} rows to {out}")


if __name__ == "__main__":
    main()
