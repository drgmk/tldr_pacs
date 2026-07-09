"""Empty-field uncertainty test.

Re-runs the *exact* fitting/photometry method on source-free data: on the
residual crop of each clean, faint, isolated source it injects one source at a
corner offset (default +15", +15" from the crop centre), fits it with
fit_psf_multi (as the pipeline does), measures aperture photometry the same way,
and writes the results to a SEPARATE database with the psffitting_python schema.
Using one source avoids the blending/covariance introduced by the earlier four-
source square. The fitted zero-flux sources are pure-noise samples whose
flux/error ratios test whether the uncertainties are correct (analysis in
notebooks/ideal_uncertainties.ipynb).

Clean sample: single fitted source, no cirrus/confusion flag, standard aperture
in every band, peak aperture flux < 100 mJy.

Usage:
    python run_error_test.py [--out errtest.sqlite] [--limit N] [--half 15]
"""

from __future__ import annotations

import argparse
import gzip
import pickle
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.wcs import WCS

from psf_photometry import (
    DEFAULT_APRAD,
    fit_psf_multi, build_source_model_components,
    measure_aperture_flux, random_aperture_diagnostics, pixel_offset_to_radec,
)
from run_psf_pipeline import _estimate_clipped_crop_median, _effective_annulus_radii
from db_access import psf_results_table_for_product
from config import POS_LIMIT_ARCSEC, ANNULUS_RADII, psf_output_dir  # same search box / annulus radii as the pipeline

MODEL_BUILDER = "default"
RESULT_TABLE = "psffitting_python"   # same schema as the main table

_SCHEMA = """CREATE TABLE IF NOT EXISTS psffitting_python (
    ObsId INTEGER NOT NULL, name TEXT NOT NULL DEFAULT '', coverage REAL,
    wav REAL NOT NULL, ra REAL NOT NULL, de REAL NOT NULL,
    flux_uncorrected REAL, flux_injected REAL, e_flux REAL, chisq_dof REAL, filename TEXT,
    xoff_arcsec REAL, yoff_arcsec REAL, apflux_corrected REAL, aprad REAL,
    rand_e_aper REAL,
    PRIMARY KEY (ObsId, name, wav))"""

_COLS = ["ObsId", "name", "coverage", "wav", "ra", "de", "flux_uncorrected",
         "flux_injected", "e_flux", "chisq_dof", "filename", "xoff_arcsec", "yoff_arcsec",
         "apflux_corrected", "aprad", "rand_e_aper"]


def clean_obsids(db: str, b_min: float = 0.0,
                 table: str = "psffitting_python") -> list[int]:
    """Clean, isolated, faint single-source ObsIDs for the empty-field test.

    Cuts: single fitted source, no cirrus/confusion flag, standard aperture in
    every band, and peak aperture flux < 100 mJy. ``b_min`` optionally applies
    |Galactic latitude| >= b_min; its default is 0 (off), matching the CLI and
    documented validation builds. Cirrus/confusion and the residual-pixel cut
    are the primary background-quality criteria, rather than Galactic latitude.

    ``table`` selects the fit-result table the clean sample is drawn from (the
    ``psffitting_python`` view by default, or a concrete product table for the
    per-map-product blank-field test).
    """
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute(f"""
        WITH agg AS (
          SELECT p.ObsId,
                 COUNT(DISTINCT p.name) nsrc,
                 MAX(p.apflux_corrected) maxap,
                 MIN(CASE WHEN (p.wav=70  AND ABS(p.aprad-4.0)<1e-6)
                            OR (p.wav=100 AND ABS(p.aprad-5.0)<1e-6)
                            OR (p.wav=160 AND ABS(p.aprad-8.0)<1e-6)
                          THEN 1 ELSE 0 END) all_std_ap
          FROM "{table}" p GROUP BY p.ObsId),
          pos AS (SELECT ObsId, AVG(ra) ra, AVG(de) de
                  FROM "{table}" GROUP BY ObsId)
        SELECT a.ObsId, pos.ra, pos.de FROM agg a
        JOIN psf_observation_review r ON a.ObsId = r.obsid
        JOIN pos ON a.ObsId = pos.ObsId
        WHERE a.nsrc=1 AND a.all_std_ap=1 AND a.maxap < 0.1
          AND COALESCE(r.cirrus_70_flag,0)=0 AND COALESCE(r.cirrus_100_flag,0)=0
          AND COALESCE(r.cirrus_160_flag,0)=0
          AND COALESCE(r.confusion_70_flag,0)=0 AND COALESCE(r.confusion_100_flag,0)=0
          AND COALESCE(r.confusion_160_flag,0)=0
        ORDER BY a.ObsId""").fetchall()
    con.close()
    obsids = [int(r[0]) for r in rows]
    if b_min and b_min > 0 and rows:
        from astropy.coordinates import SkyCoord
        ra = np.array([r[1] for r in rows], float)
        de = np.array([r[2] for r in rows], float)
        b = SkyCoord(ra, de, unit="deg", frame="icrs").galactic.b.deg
        obsids = [o for o, bb in zip(obsids, b) if abs(bb) >= b_min]
    return obsids


def fitstate_index(root: Path) -> dict[int, Path]:
    idx = {}
    for p in root.rglob("*-fitstate.pkl.gz"):
        try:
            idx[int(p.name.split("-")[0])] = p
        except ValueError:
            continue
    return idx


def update_coverage_from_allfits(out_path: str, db_path: str) -> int:
    """Overwrite the `coverage` column with the map-level AllFits coverage per
    (ObsId, wav).  The per-row value computed during the run is the coverage at the
    injection *corner*, which is offset from (and lower than) the map/primary depth
    a real central source sees; AllFits.coverage is the clean characteristic depth.
    AllFits obsid is a 'scan,crossscan' pair whose first element is the ObsId.
    rand_e_aper still uses the local corner coverage internally for aperture matching.
    """
    af = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cov = {}
    for o, w, c in af.execute("SELECT obsid, wavelnth, coverage FROM AllFits "
                              "WHERE coverage IS NOT NULL").fetchall():
        try:
            cov[(int(str(o).split(",")[0]), int(w))] = float(c)
        except (ValueError, TypeError):
            continue
    af.close()
    con = sqlite3.connect(out_path)
    pairs = con.execute("SELECT DISTINCT ObsId, wav FROM psffitting_python").fetchall()
    upd = [(cov[(int(o), int(round(float(w))))], o, w)
           for o, w in pairs if (int(o), int(round(float(w)))) in cov]
    con.executemany("UPDATE psffitting_python SET coverage=? WHERE ObsId=? AND wav=?", upd)
    con.commit(); con.close()
    return len(upd)


def update_rand_e_aper_from_catalogue(out_path: str, db_path: str,
                                      table: str = "psffitting_python") -> int:
    """Overwrite rand_e_aper with the main-pipeline FULL-MAP value per (ObsId, wav).

    rand_e_aper is a per-map noise property (the method rejects bright sources, so it
    is ~the same for any injected source), and run_psf_pipeline computes it on the
    FULL image over the whole coverage band.  The errtest's own values are from the
    small residual CROP (~50 apertures -> sampling noise, biased low), so we replace
    them with the catalogue's full-map values rather than recomputing. ``table`` is
    the source fit table (the product table for the per-product blank-field test).
    """
    cat = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    val = {}
    for o, w, r in cat.execute(
            f'SELECT ObsId, wav, rand_e_aper '
            f'FROM "{table}" WHERE rand_e_aper IS NOT NULL').fetchall():
        try:
            val[(int(o), int(round(float(w))))] = float(r)
        except (ValueError, TypeError):
            continue
    cat.close()
    con = sqlite3.connect(out_path)
    pairs = con.execute("SELECT DISTINCT ObsId, wav FROM psffitting_python").fetchall()
    upd = [(val[k], o, w)
           for o, w in pairs if (k := (int(o), int(round(float(w))))) in val]
    con.executemany("UPDATE psffitting_python SET rand_e_aper=? "
                    "WHERE ObsId=? AND wav=?", upd)
    con.commit(); con.close()
    return len(upd)


def _fit_recover(obsid, fs_name, base_resids, errors, psfs, aspp_list, wav_list,
                 covs, wcss, center0, source_specs, inj_fluxes, injecting,
                 background, pos_limit, fit_annulus_r_out=None) -> list[dict]:
    """Inject `source_specs` (with `inj_fluxes` Jy per source per wav) into a copy
    of the source-free crops, run the standard fit + aperture photometry, and
    return one row per (source, wav).  Shared by every injection mode.

    `background` mirrors the pipeline's internal mode: '*-nodc' pre-subtract the
    clipped-median crop scalar (the annulus per-source sky is an aperture-time step
    that does not affect the PSF fit tested here); '*-dc' do NOT pre-subtract and
    instead fit a per-wavelength DC over an r_out disk (fit_background=True); 'none'
    does nothing."""
    nwav = len(wav_list)
    resids = [np.array(r, copy=True) for r in base_resids]
    if injecting:
        inj_fit = {"sources": [{"name": s["name"], "xs_arcsec": s["x0"], "ys_arcsec": s["y0"],
                                "fluxes": list(inj_fluxes[i])}
                               for i, s in enumerate(source_specs)],
                   "model_builder": MODEL_BUILDER}
        inj_comps = build_source_model_components(
            inj_fit, psfs, [r.shape for r in resids], aspp_list, wav_list=wav_list,
            image_center_offsets_arcsec=center0, model_builder=MODEL_BUILDER)
        resids = [resids[w] + sum(inj_comps[w]) for w in range(nwav)]

    # Scalar pre-subtraction for the '*-nodc' modes; '*-dc' and 'none' do none
    # ('*-dc' solves a DC instead).
    if background in ("crop-nodc", "annulus-nodc"):
        for w in range(nwav):
            valid = np.isfinite(resids[w]) & np.isfinite(covs[w]) & (covs[w] > 0)
            if not np.any(valid):
                continue
            bg = _estimate_clipped_crop_median(resids[w], valid)[0]
            if np.isfinite(bg):
                resids[w] = resids[w] - bg

    fit_bg = background.endswith("-dc")
    sources = [{"name": s["name"], "x0": s["x0"], "y0": s["y0"], "dbltie": False}
               for s in source_specs]
    fit = fit_psf_multi(images=resids, errors=errors, psfs=psfs, aspp_list=aspp_list,
                        sources=sources, pos_limit_arcsec=pos_limit, wav_list=wav_list,
                        image_center_offsets_arcsec=center0, model_builder=MODEL_BUILDER,
                        fit_background=fit_bg,
                        fit_annulus_r_out=(fit_annulus_r_out if fit_bg else None))
    comps = build_source_model_components(
        fit, psfs, [r.shape for r in resids], aspp_list, wav_list=wav_list,
        image_center_offsets_arcsec=center0, model_builder=MODEL_BUILDER)

    out = []
    for w_idx, wav in enumerate(wav_list):
        img, cov, aspp, wcs = resids[w_idx], covs[w_idx], aspp_list[w_idx], wcss[w_idx]
        ny, nx = img.shape
        cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
        aprad = DEFAULT_APRAD[int(wav)]
        # rand_e_aper from a source-free map when injecting (so injected flux/wings
        # cannot leak into the random apertures); else the others-subtracted map.
        # NOTE: rand_e_aper here is drawn from the residual CROP (~50 independent
        # apertures -> sampling noise), but the real pipeline draws it from the FULL
        # image over the whole coverage band. rand_e_aper is a per-map noise property
        # (the method rejects bright sources, so it is approximately the same for any
        # injected source), so all three crop values are placeholders here;
        # update_rand_e_aper_from_catalogue() below overwrites rand_e_aper with the
        # pipeline's full-map value.
        source_free = img - sum(comps[w_idx]) if injecting else None
        for s_idx, src in enumerate(fit["sources"]):
            others = [comps[w_idx][k] for k in range(len(fit["sources"])) if k != s_idx]
            ap_img = img - sum(others) if others else img
            noise_img = source_free if injecting else ap_img
            xs, ys = src["xs_arcsec"], src["ys_arcsec"]
            xs_px, ys_px = xs / aspp, ys / aspp
            ra, de = pixel_offset_to_radec(wcs, img.shape, xs_px, ys_px)
            apflux = measure_aperture_flux(ap_img, wcs, ra, de, aprad, wav, aspp)
            rpix = (cy + ys_px, cx + xs_px)
            r0, c0 = int(round(rpix[0])), int(round(rpix[1]))
            cref = float(cov[r0, c0]) if (0 <= r0 < ny and 0 <= c0 < nx) else None
            rdiag = random_aperture_diagnostics(noise_img, cov, aspp, aprad, rpix,
                                                wav, coverage_ref=cref)
            out.append({
                "ObsId": obsid, "name": src["name"], "coverage": cref,
                "wav": float(wav), "ra": float(ra), "de": float(de),
                "flux_uncorrected": float(src["fluxes"][w_idx]),
                "flux_injected": float(inj_fluxes[s_idx][w_idx]),
                "e_flux": float(src["e_fluxes"][w_idx]),
                "chisq_dof": float(fit["chisq_dof"]),
                "filename": fs_name, "xoff_arcsec": float(xs), "yoff_arcsec": float(ys),
                "apflux_corrected": float(apflux), "aprad": float(aprad),
                "rand_e_aper": float(rdiag["rand_e_aper"]),
            })
    return out


def process(obsid: int, fs_path: Path, half: float,
            pos_limit: float = POS_LIMIT_ARCSEC,
            background: str = "none",
            resid_clip: float = 5.0,
            flux_max_mjy: float = 100.0,
            inject_flux_mjy: float | None = None,
            inject_160_scale: float = 2.0,
            inject_levels_mjy: tuple | None = None) -> list[dict]:
    fs = pickle.load(gzip.open(fs_path))
    # Reject contaminated empty fields: skip the ObsID if any band's residual has
    # a pixel beyond +-resid_clip sigma of zero (unfitted source / cirrus /
    # bad subtraction). fs["residuals"] is the NORMALISED (data-model)/error,
    # so it is already in sigma units.
    if resid_clip and resid_clip > 0:
        for rr in fs["residuals"]:
            rrf = np.asarray(rr)[np.isfinite(rr)]
            if rrf.size and np.max(np.abs(rrf)) > resid_clip:
                return []
    wav_list = [int(w) for w in fs["wav_list"]]
    aspp_list = list(fs["aspp_list"])
    nwav = len(wav_list)
    center0 = [(0.0, 0.0)] * nwav   # injected positions are relative to crop centre
    # fs["residuals"] is the NORMALISED residual; the source-free flux map is data - model.
    base_resids = [np.asarray(im, float) - np.asarray(mo, float)
                   for im, mo in zip(fs["images"], fs["models"])]
    # Per-wav outer annulus radius for the fit-annulus DC (standard aperture, since
    # the clean sample is standard-aperture in every band); aperture-clamped.
    fit_annulus_r_out = [float(_effective_annulus_radii(
        w, DEFAULT_APRAD[w], ANNULUS_RADII)[1]) for w in wav_list]
    common = dict(obsid=obsid, fs_name=fs_path.name, base_resids=base_resids,
                  errors=fs["errors"], psfs=fs["psfs"], aspp_list=aspp_list,
                  wav_list=wav_list, covs=fs["coverages"],
                  wcss=[WCS(h) for h in fs["wcs_headers"]], center0=center0,
                  background=background, pos_limit=pos_limit,
                  fit_annulus_r_out=fit_annulus_r_out)

    def fjy(level):   # per-wav injected flux (Jy) for a level given in mJy
        return np.array([(level * (inject_160_scale if w == 160 else 1.0)) / 1000.0
                         for w in wav_list], float)

    # MODE 1 (--inject-levels): one source per map, fit separately for each flux
    # level (no neighbours -> no blending at any band).  Injected at a corner
    # offset (`half`,`half`), NOT the crop centre: the centre is where the original
    # source was fit and subtracted, which removes the PSF-mode noise there and
    # would give an artificially small recovered-flux scatter.  The cross-map
    # scatter per level is the empirical detected-source uncertainty; `coverage` is
    # stored per row so this extends to std as a function of (flux, coverage).
    if inject_levels_mjy:
        rows = []
        for L in inject_levels_mjy:
            rows += _fit_recover(**common, source_specs=[{"name": f"L{L:g}", "x0": half, "y0": half}],
                                 inj_fluxes=[fjy(L)], injecting=True)
        return rows

    # MODE 2/3: one isolated source at the same off-centre position used above.
    # The former multi-corner mode coupled sources that were too close together.
    specs = [{"name": "EF1", "x0": half, "y0": half}]
    if inject_flux_mjy is not None:                # FIXED single-source flux
        inj_fluxes = [fjy(inject_flux_mjy)]
        injecting = True
    else:                                          # UNIFORM U(-F,F), or empty (F=0)
        fmax = max(0.0, flux_max_mjy) / 1000.0
        rng = np.random.default_rng(int(obsid))
        inj_fluxes = [rng.uniform(-fmax, fmax, nwav)]
        injecting = fmax > 0
    return _fit_recover(**common, source_specs=specs, inj_fluxes=inj_fluxes, injecting=injecting)


def _worker(task):
    (obsid, fs_path, half, pos_limit, background, resid_clip, flux_max_mjy,
     inject_flux, inject_160_scale, inject_levels) = task
    try:
        return obsid, process(obsid, Path(fs_path), half, pos_limit, background,
                              resid_clip, flux_max_mjy, inject_flux,
                              inject_160_scale, inject_levels), None
    except Exception as exc:  # noqa: BLE001
        return obsid, None, repr(exc)


def main() -> None:
    _root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=str(_root / "databases" / "herscheldb.sqlite"))
    ap.add_argument("--out", default=str(_root / "databases" / "validation" / "errtest.sqlite"))
    ap.add_argument("--output-dir", default=None,
                    help="directory of *-fitstate.pkl.gz to read (default: the "
                         "product folder mirroring the source table, e.g. "
                         ".../tldr_pacs_jsmap_annulus_dc).")
    ap.add_argument("--map-product", choices=["jsmap", "hpf"], default="jsmap",
                    help="which map product's fit table the clean sample + full-map "
                         "rand_e_aper are drawn from (default jsmap, the science "
                         "product). The fitstate dir defaults to match.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--half", type=float, default=15.0,
                    help="x/y offset of the single injected source from crop centre "
                         "in arcsec (default 15)")
    ap.add_argument("--pos-limit", type=float, default=POS_LIMIT_ARCSEC,
                    help="max fit position movement in arcsec (default = method value; "
                         "pass ~0 for forced photometry at the injected location)")
    ap.add_argument("--background",
                    choices=["crop", "annulus", "none"],
                    default="none",
                    help="background region for the re-fit (default none). crop/annulus "
                         "pre-subtract the clipped-median crop scalar for the PSF fit "
                         "(unless the DC term is fit); none does nothing. Independent of "
                         "the DC term (see --no-fit-dc).")
    ap.add_argument("--no-fit-dc", dest="fit_dc", action="store_false", default=True,
                    help="pre-subtract the clipped-median scalar instead of floating a "
                         "per-wavelength DC over the r_out disk. By default the fit DOES "
                         "float a DC (the adopted pipeline method); forced off with "
                         "--background none.")
    ap.add_argument("--resid-clip", type=float, default=5.0,
                    help="skip an ObsID if any residual pixel exceeds +-this many sigma "
                         "(default 5; 0 disables). Rejects unfitted sources / cirrus.")
    ap.add_argument("--galactic-lat", type=float, default=0.0,
                    help="skip ObsIDs within this many deg of the Galactic plane (default 0 = off)")
    ap.add_argument("--flux-max-mjy", type=float, default=100.0,
                    help="inject one point-source flux per band, uniform over "
                         "+/-this many mJy (default 100; 0 = pure noise, the old behaviour)")
    ap.add_argument("--programme", default=None,
                    help="restrict to one programme (e.g. KPOT_bmatthew_1, the same-depth "
                         "DEBRIS maps), matched on the fitstate directory")
    ap.add_argument("--inject-flux-mjy", type=float, default=None,
                    help="fixed flux for the single injected source in mJy; overrides "
                         "--flux-max-mjy")
    ap.add_argument("--inject-160-scale", type=float, default=2.0,
                    help="multiply --inject-flux-mjy/--inject-levels by this at 160um "
                         "(default 2)")
    ap.add_argument("--inject-levels", default=None,
                    help="ONE source per map at the crop centre, fit separately for each "
                         "comma-separated flux level in mJy (e.g. 1,2,5,10,20). No blending "
                         "at any band; cross-map scatter per level vs coverage is the goal. "
                         "Overrides --inject-flux-mjy/--flux-max-mjy.")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    if args.background == "none":
        args.fit_dc = False
    background_mode = ("none" if args.background == "none"
                       else f"{args.background}-{'dc' if args.fit_dc else 'nodc'}")
    src_table = psf_results_table_for_product(args.map_product, args.background, args.fit_dc)
    # Fitstates live in the product folder that mirrors the source table (the
    # pipeline's auto-derived default); --output-dir overrides.
    output_dir = Path(args.output_dir) if args.output_dir else psf_output_dir(src_table)
    print(f"map product: {args.map_product} (background {background_mode}); "
          f"clean sample + rand_e_aper from {src_table}; fitstates from {output_dir}")

    obsids = clean_obsids(args.db, b_min=args.galactic_lat, table=src_table)
    fs_idx = fitstate_index(output_dir)
    if args.programme:
        keep = {o for o, p in fs_idx.items() if p.parent.parent.name == args.programme}
        obsids = [o for o in obsids if o in keep]
        print(f"restricted to programme {args.programme}: {len(obsids)} clean ObsIDs")
    if args.limit:
        obsids = obsids[:args.limit]
    inject_levels = (tuple(float(x) for x in args.inject_levels.split(","))
                     if args.inject_levels else None)
    print(f"clean ObsIDs: {len(obsids)}; fitstates found: {len(fs_idx)}"
          + (f"; single-source levels {inject_levels} mJy (x{args.inject_160_scale} at 160)"
             if inject_levels else
             f"; fixed injection {args.inject_flux_mjy} mJy (x{args.inject_160_scale} at 160)"
             if args.inject_flux_mjy is not None else ""))

    out_path = Path(args.out)
    if out_path.exists():
        out_path.unlink()
    con = sqlite3.connect(out_path)
    con.execute(_SCHEMA)
    ins = f"INSERT OR REPLACE INTO {RESULT_TABLE} ({','.join(_COLS)}) VALUES ({','.join('?'*len(_COLS))})"

    tasks = [(o, str(fs_idx[o]), args.half, args.pos_limit, background_mode,
              args.resid_clip, args.flux_max_mjy, args.inject_flux_mjy,
              args.inject_160_scale, inject_levels)
             for o in obsids if o in fs_idx]
    n_skip = len(obsids) - len(tasks)
    n_ok = n_err = n_cut = n_rows = 0

    def _store(rows):
        nonlocal n_rows
        con.executemany(ins, [[r[c] for c in _COLS] for r in rows])
        con.commit()
        n_rows += len(rows)

    done = 0
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for obsid, rows, err in pool.map(_worker, tasks):
                done += 1
                if err is not None:
                    print(f"  [ERR] {obsid}: {err}"); n_err += 1
                elif not rows:
                    n_cut += 1                       # rejected by residual clip
                else:
                    _store(rows); n_ok += 1
                if done % 100 == 0:
                    print(f"  {done}/{len(tasks)} done ({n_rows} rows)", flush=True)
    else:
        for (obsid, fp, half, pos_limit, background, resid_clip, flux_max_mjy,
             inject_flux, inject_160_scale, inject_levels) in tasks:
            done += 1
            try:
                rows = process(obsid, Path(fp), half, pos_limit, background,
                               resid_clip, flux_max_mjy, inject_flux,
                               inject_160_scale, inject_levels)
            except Exception as exc:  # noqa: BLE001
                print(f"  [ERR] {obsid}: {exc!r}"); n_err += 1; continue
            if rows:
                _store(rows); n_ok += 1
            else:
                n_cut += 1
            if done % 100 == 0:
                print(f"  {done}/{len(tasks)} done ({n_rows} rows)", flush=True)
    con.close()
    ncov = update_coverage_from_allfits(str(out_path), args.db)
    nra = update_rand_e_aper_from_catalogue(str(out_path), args.db, table=src_table)
    print(f"Done: {n_ok} ok, {n_cut} residual-clipped, {n_skip} no-fitstate, "
          f"{n_err} errors, {n_rows} rows -> {out_path}")
    print(f"coverage from AllFits for {ncov} groups; rand_e_aper from catalogue (full-map) for {nra} groups")


if __name__ == "__main__":
    main()
