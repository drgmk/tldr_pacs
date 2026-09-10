"""Pipeline orchestrator for PACS PSF photometry.

Reads config from SQLite, runs psf_photometry.fit_psf_multi for each observation
(simultaneous multi-wavelength fit with shared position), writes results back to
SQLite, and saves per-fit FITS output files.

Key design choices vs IDL:
  - psf_offset.xoff/yoff are arcsecond corrections to the target RA/Dec (proper
    motion offsets etc.), NOT pixel offsets for the fit initial position.
  - psf_extra.xoff/yoff are arcsecond offsets from the fitted primary source
    position, rebuilt from the IDL reference fits.
  - All wavelengths are fitted simultaneously with a shared sky position,
    matching IDL's imtie=1 behaviour.  Fluxes are independent per wavelength.

Usage
-----
# Single ObsID:
python run_psf_pipeline.py --obsid 1342214157

# Specific ObsIDs:
python run_psf_pipeline.py --obsid 1342188473 1342188887 1342189193

# All IDL-style AllFits map groups:
python run_psf_pipeline.py --all

# Only AllFits map groups that have no rows in the selected result table:
python run_psf_pipeline.py --all --missing-only

# Default science run (jsmap maps, annulus sky, DC-in-fit). The results table and
# the product folder are both derived from the configuration
# (tldr_pacs_jsmap_annulus_dc); pass --results-table / --output only to override:
python run_psf_pipeline.py --all

# HPF product for comparison (own beam auto-selected; folder + table
# tldr_pacs_hpf_annulus_dc / _nodc):
python run_psf_pipeline.py --all --map-product hpf --background annulus
python run_psf_pipeline.py --all --map-product hpf --background annulus --no-fit-dc

# Dry-run (load images, skip actual fitting):
python run_psf_pipeline.py --obsid 1342214157 --dry-run
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import logging
import pickle
import re
import traceback
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits

from db_access import PSF_RESULTS_TABLE, psf_results_table_for_product, HerschelDB
from catalog_positions import (
    CatalogMatchStore,
    allfits_nominal_to_epoch,
    apply_idl_offset,
    decimal_year,
    radec_to_offsets_arcsec,
)
from diagnostics import (
    make_diagnostic_figure,
    make_image_error_figure,
    make_random_aperture_figure,
)
from psf_photometry import (
    OUTPUT_DIR,
    DEFAULT_APRAD,
    load_herschel_image,
    load_psf,
    select_psf,
    fit_psf_multi,
    build_source_model_components,
    measure_aperture_flux,
    annulus_background,
    random_aperture_diagnostics,
    random_aperture_error,
    pixel_offset_to_radec,
    remap_path,
    save_fit_output,
)
import psf_photometry as _psfmod


def _psf_beam_set() -> str:
    """Current PACS beam set (read live so worker overrides are reflected)."""
    return getattr(_psfmod, 'DEFAULT_BEAM_SET', 'jsmap')


# All PACS map products whose result tables a product-independent (level-2
# photProject) fit should be mirrored into.  Keep in sync with the --map-product
# choices / db_access.PSF_PRODUCT_TABLES.
_ALL_MAP_PRODUCTS = ('hpf', 'jsmap')


def _parse_background_mode(background_mode: str) -> tuple[str, bool]:
    """Split an internal background_mode into (region, fit_dc).

    Vocabulary: {none, crop-nodc, crop-dc, annulus-nodc, annulus-dc}."""
    if background_mode == 'none':
        return 'none', False
    region, _, dc = background_mode.partition('-')
    return region, (dc == 'dc')


def _is_level2_result(results: list[dict]) -> bool:
    """True if these fit rows came from a level-2 photProject (``hpppmap``) map.

    Self-describing from the stored ``filename`` so the DB-write side needs no
    extra plumbing from the fit."""
    if not results:
        return False
    return 'hpppmap' in str(results[0].get('filename', '')).lower()


def _result_target_tables(results_table: str, background_mode: str,
                          results: list[dict]) -> list[str]:
    """DB tables these results should be written to.

    A level-2 photProject fit is product-independent (same map, full-skirt jsmap
    beam), so it is mirrored into EVERY product's table for this background/DC
    config -- so the level-2 obsids appear identically in all products no matter
    which single --map-product run produced them.  Normal fits go only to the
    run's nominal table."""
    tables = [results_table]
    if _is_level2_result(results):
        region, fit_dc = _parse_background_mode(background_mode)
        for product in _ALL_MAP_PRODUCTS:
            t = psf_results_table_for_product(product, region, fit_dc)
            if t not in tables:
                tables.append(t)
    return tables


def _write_results(db: 'HerschelDB', results: list[dict], results_table: str,
                   background_mode: str, verbose: bool = False) -> None:
    """Write fit rows to the nominal table (+ every product table for level-2)."""
    for t in _result_target_tables(results_table, background_mode, results):
        db.write_psf_results(results, table=t)
        if verbose:
            print(f'  Wrote {len(results)} result(s) to DB table {t}.')


from psf_calibration import bg_var_flag
from config import (
    PIXEL_SCALE, CHISQ_DOF_WARN, POS_LIMIT_ARCSEC,
    ANNULUS_RADII, ANNULUS_NEIGHBOUR_EXCLUDE, ANNULUS_MIN_PIX,
    ANNULUS_APERTURE_GAP, psf_output_dir,
)
from fit_logging import (
    FitLog,
    FITLOG_SUFFIX,
    ERROR_LOG_DIRNAME,
    configure_console_logging,
)

log = logging.getLogger('herschel_psf.pipeline')


# Nominal map pixel scales (config.PIXEL_SCALE) — used to estimate crop size
# before loading images. Aliased for back-compat with this module's callers.
_PACS_ASPP = PIXEL_SCALE


def _safe_output_component(value: object, fallback: str = 'unknown') -> str:
    """Sanitise a path component the same way the IDL output folders did."""
    text = '' if value is None else str(value).strip()
    if text.lower() in {'', 'nan', 'none', 'null'}:
        text = fallback
    text = text.replace(' ', '_').replace('*', '_')
    text = re.sub(r'[/:]+', '_', text)
    text = re.sub(r'_+', '_', text).strip('_')
    return text or fallback


def _fit_output_dir(output_root: Path,
                    programme: object,
                    target_name: object,
                    obsid: int) -> Path:
    """IDL-like output folder: programme / target-name-obsid."""
    prog = _safe_output_component(programme, 'unknown_programme')
    target = _safe_output_component(target_name, 'unknown_target')
    return output_root / prog / f'{target}-{int(obsid)}'


def _compute_idl_ref_crop_half(sources: list[dict],
                               ref_aspp: float,
                               ap_overrides: dict[int, float]) -> int:
    """IDL-compatible reference-band crop half-size in pixels.

    Mirrors generic_psf_fitting_hsa.pro before mdisk_prepare:
      cs = max source separation / 2 + 20/sqrt(aspp)
      cs = floor(cs > max(30/aspp, 1.75*apmax/sqrt(aspp)))

    Source coordinates are in arcsec relative to the reference crop centre.
    """
    if ref_aspp <= 0:
        ref_aspp = 1.6

    if len(sources) > 1:
        x0 = float(sources[0].get('x0', 0.0))
        y0 = float(sources[0].get('y0', 0.0))
        max_sep_arcsec = max(
            max(abs(float(s.get('x0', 0.0)) - x0),
                abs(float(s.get('y0', 0.0)) - y0))
            for s in sources
        )
        cs = max_sep_arcsec / ref_aspp / 2.0 + 20.0 / np.sqrt(ref_aspp)
    else:
        cs = 1.0

    apmax = max(ap_overrides.values(), default=0.0)
    min_cs = max(30.0 / ref_aspp, 1.75 * apmax / np.sqrt(ref_aspp))
    return int(np.floor(max(cs, min_cs, 1.0)))


def _scale_idl_crop_half(ref_crop_half: int,
                         ref_aspp: float,
                         aspp: float) -> int:
    """Scale the IDL reference crop half-size to another wavelength."""
    if aspp <= 0:
        aspp = ref_aspp
    crop_half = int(np.floor(ref_crop_half * ref_aspp / aspp))
    if crop_half % 2 == 1:
        crop_half += 1
    return max(crop_half, 1)


def _fits_image_aspp(path: Path, fallback: float) -> float:
    """Read the actual image pixel scale in arcsec/pixel from a FITS file."""
    try:
        with fits.open(path, memmap=False) as hdul:
            cdelt2 = float(hdul['image'].header.get('CDELT2', np.nan))
        aspp = abs(cdelt2) * 3600.0
        if np.isfinite(aspp) and aspp > 0:
            return float(aspp)
        log.warning('CDELT2 missing/invalid in %s; using fallback %.3f"/px',
                    path.name, fallback)
    except Exception as exc:
        log.warning('Could not read pixel scale from %s (%s); using fallback '
                    '%.3f"/px', path.name, exc, fallback)
    return float(fallback)


def _ensure_aperture_crop_half(crop_half: int,
                               sources: list[dict],
                               aspp: float,
                               aperture_arcsec: float | None,
                               pos_limit_arcsec: float,
                               margin_px: int = 2) -> int:
    """Expand a crop so a specified aperture fits inside it.

    The IDL crop rule is retained as the baseline.  This adds an explicit
    containment check for manual aperture overrides, allowing for each source's
    starting offset from the crop anchor plus the maximum fitted displacement.
    """
    if aperture_arcsec is None:
        return int(crop_half)
    try:
        aperture_arcsec = float(aperture_arcsec)
        aspp = float(aspp)
    except (TypeError, ValueError):
        return int(crop_half)
    if not np.isfinite(aperture_arcsec) or aperture_arcsec <= 0 or aspp <= 0:
        return int(crop_half)

    max_source_offset_arcsec = 0.0
    for src in sources:
        try:
            max_source_offset_arcsec = max(
                max_source_offset_arcsec,
                abs(float(src.get('x0', 0.0))),
                abs(float(src.get('y0', 0.0))),
            )
        except (TypeError, ValueError):
            continue

    required = int(np.ceil(
        (max_source_offset_arcsec + float(pos_limit_arcsec) + aperture_arcsec)
        / aspp
    )) + int(margin_px)
    return max(int(crop_half), required)


def _effective_annulus_radii(wav: int,
                             aprad: float,
                             annulus_radii: dict,
                             gap: float = ANNULUS_APERTURE_GAP
                             ) -> tuple[float, float]:
    """Per-band annulus (r_in, r_out) pushed outside the aperture if needed.

    The configured radii suit the common small apertures; for the large manual
    apertures on resolved disks the inner radius is bumped to ``aprad + gap`` so
    the sky annulus never overlaps the aperture, keeping the configured width.
    Returns ``(nan, nan)`` if the band has no configured annulus.
    """
    if int(wav) not in annulus_radii:
        return (float('nan'), float('nan'))
    r_in, r_out = annulus_radii[int(wav)]
    r_in = float(r_in)
    r_out = float(r_out)
    width = max(r_out - r_in, 1.0)
    try:
        floor = float(aprad) + float(gap)
    except (TypeError, ValueError):
        floor = r_in
    if r_in < floor:
        r_in = floor
        r_out = r_in + width
    return (r_in, r_out)


def _apply_coord_offset(ra: float, dec: float,
                        xoff_arcsec: float, yoff_arcsec: float
                        ) -> tuple[float, float]:
    """Apply an arcsecond RA/Dec correction (matches IDL psf_offset logic).

    IDL: ra -= xoff / cos(dec) / 3600
         dec += yoff / 3600
    """
    cos_dec = np.cos(np.radians(dec))
    if cos_dec == 0:
        cos_dec = 1e-10
    ra_new  = ra  - xoff_arcsec / cos_dec / 3600.0
    dec_new = dec + yoff_arcsec / 3600.0
    return float(ra_new), float(dec_new)


def _crop_center_offset_arcsec(img_data: dict,
                               anchor_radec: tuple[float, float]
                               ) -> tuple[float, float]:
    """Sky offset of a crop's geometric centre from the shared fit anchor."""
    img = img_data['image']
    ny, nx = img.shape
    cx = (nx - 1) / 2.0
    cy = (ny - 1) / 2.0
    center_ra, center_dec = img_data['wcs'].wcs_pix2world([[cx, cy]], 0)[0]
    return radec_to_offsets_arcsec(
        center_ra, center_dec,
        float(anchor_radec[0]), float(anchor_radec[1]))


def _full_image_with_sources_subtracted(full_image: np.ndarray,
                                        crop_origin: np.ndarray | tuple[int, int],
                                        source_components: list[np.ndarray],
                                        subtract_indices: list[int]
                                        ) -> np.ndarray:
    """Return full image with selected crop-frame source models subtracted."""
    if not subtract_indices:
        return full_image
    cleaned = np.array(full_image, copy=True)
    r0, c0 = (int(crop_origin[0]), int(crop_origin[1]))
    model = np.zeros_like(source_components[0])
    for idx in subtract_indices:
        model += source_components[idx]
    r1 = r0 + model.shape[0]
    c1 = c0 + model.shape[1]
    cleaned[r0:r1, c0:c1] -= model
    return cleaned


def build_sources(primary_name: str,
                  ra_nom: float, dec_nom: float,
                  catalog_match: dict | None,
                  psf_config: dict) -> list[dict]:
    """Construct the sources list for fit_psf_multi.

    The primary source starts from the cached ra_nom/dec_nom Simbad match
    propagated to the observation epoch.  If no catalog match exists, fall
    back to the nominal pointing propagated with the AllFits proper motion.
    psf_extra entries are offsets from the final primary source coordinate.  In
    practice they are applied before psf_offset and then shifted with the
    primary, so the stored offsets must be relative to the IDL-fitted primary,
    not the original AllFits/catalog coordinate frame.

    Sign convention (matches fitter and diagnostic plots):
      x0 > 0 → source is west  (+column direction, PACS CDELT1 < 0)
      y0 > 0 → source is north (+row direction,    PACS CDELT2 > 0)
    """
    dbltie_flag = (bool(psf_config['offset']['dbltie'])
                   if psf_config['offset'] else False)

    if catalog_match:
        primary_ra = float(catalog_match['ra'])
        primary_dec = float(catalog_match['de'])
        origin = f'{catalog_match["catalog"]}:{catalog_match["source_id"]}'
    else:
        primary_ra = float(ra_nom)
        primary_dec = float(dec_nom)
        origin = 'AllFits:ra_nom'

    sky_sources = [{
        'name': primary_name,
        'ra': primary_ra,
        'de': primary_dec,
        'dbltie': False,
        'origin': origin,
    }]

    for ex in psf_config['extra']:
        cos_primary = np.cos(np.radians(primary_dec))
        if cos_primary == 0:
            cos_primary = 1e-10
        sky_sources.append({
            'name': ex['name'],
            'ra': primary_ra - float(ex['xoff']) / cos_primary / 3600.0,
            'de': primary_dec + float(ex['yoff']) / 3600.0,
            'dbltie': dbltie_flag,
            'origin': 'psf_extra',
        })

    # Record the supposed position at the observation epoch (catalogue/PM-
    # propagated, before any manual psf_offset nudge).  The stored fit offset is
    # measured from this position, not from the nudged fit-start, so it reflects
    # the real displacement of the source from where it was predicted to be.
    for src in sky_sources:
        src['ra_epoch'], src['de_epoch'] = src['ra'], src['de']

    if psf_config['offset']:
        off = psf_config['offset']
        cos_primary = np.cos(np.radians(primary_dec))
        if cos_primary == 0:
            cos_primary = 1e-10
        for src in sky_sources:
            src['ra'], src['de'] = apply_idl_offset(
                src['ra'], src['de'], off['xoff'], off['yoff'],
                cos_dec_ref=cos_primary)

    sources = []
    for src in sky_sources:
        x0, y0 = radec_to_offsets_arcsec(src['ra'], src['de'], ra_nom, dec_nom)
        x0_epoch, y0_epoch = radec_to_offsets_arcsec(
            src['ra_epoch'], src['de_epoch'], ra_nom, dec_nom)
        sources.append({
            'name': src['name'],
            'x0': x0,
            'y0': y0,
            'x0_epoch': x0_epoch,
            'y0_epoch': y0_epoch,
            'dbltie': src['dbltie'],
            'origin': src['origin'],
            'ra_start': src['ra'],
            'de_start': src['de'],
        })
    return sources


def _build_fitstate(obsid: int,
                    primary_name: str,
                    programme: str,
                    output_target_name: str,
                    fit_dir: Path,
                    anchor_radec: tuple[float, float] | None,
                    wav_list: list[int],
                    aspp_list: list[float],
                    images_data: list[dict],
                    psfs: list[np.ndarray],
                    sources: list[dict],
                    fit: dict,
                    results: list[dict],
                    observation_epoch: float | None = None,
                    psf_method: str = 'idl',
                    model_builder: str = 'default',
                    random_aperture_diagnostics_by_wav: dict | None = None) -> dict:
    """Pack all per-fit arrays and metadata into a serialisable dict."""
    results_by_wav: dict = {}
    for r in results:
        w = int(r['wav'])
        results_by_wav.setdefault(w, []).append(r)

    filename_by_wav = {}
    for r in results:
        filename_by_wav.setdefault(int(r['wav']), r.get('filename', ''))

    return {
        'obsid':           obsid,
        'primary_name':    primary_name,
        'programme':       programme,
        'output_target_name': output_target_name,
        'fit_dir':         str(fit_dir),
        'anchor_radec':    anchor_radec,
        'observation_epoch': observation_epoch,
        'wav_list':        wav_list,
        'aspp_list':       aspp_list,
        'images':          [d['image'] for d in images_data],
        'errors':          [d['error'] for d in images_data],
        'coverages':       [d['coverage'] for d in images_data],
        'full_images':     [d['full_image'] for d in images_data],
        'full_errors':     [d['full_error'] for d in images_data],
        'full_coverages':  [d['full_coverage'] for d in images_data],
        'full_wcs_headers': [d['full_wcs'].to_header() for d in images_data],
        'psfs':            psfs,
        'wcs_headers':     [d['wcs'].to_header() for d in images_data],
        'sources':         [dict(s) for s in sources],
        'results_by_wav':  results_by_wav,
        'fit':             fit,
        'models':          fit['models'],
        'residuals':       fit['residuals'],
        'psf_method':      psf_method,
        'model_builder':   model_builder,
        'source_pix_list': [d.get('source_pix') for d in images_data],
        'background_mode':  images_data[0].get('background_mode', 'none') if images_data else 'none',
        'background_levels': [d.get('background_level', 0.0) for d in images_data],
        'background_sigmas': [d.get('background_sigma', np.nan) for d in images_data],
        'random_aperture_diagnostics_by_wav': (
            random_aperture_diagnostics_by_wav or {}),
        'image_center_offsets_arcsec': [
            d.get('crop_center_offset_arcsec', (0.0, 0.0))
            for d in images_data
        ],
        'filename_by_wav': filename_by_wav,
    }


def _save_fitstate_pickle(fitstate: dict, fit_dir: Path) -> None:
    """Write fitstate as a gzip'd pickle alongside the per-wavelength FITS files."""
    obsid = fitstate['obsid']
    p = fit_dir / f'{obsid}-fitstate.pkl.gz'
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(p, 'wb') as fh:
        pickle.dump(fitstate, fh, protocol=4)


def catalog_sources_for_fitstate(db, fitstate: dict) -> list[dict]:
    """Cached Tycho-2/Simbad sources covering the map footprint, for diagnostics.

    The largest full map sets the query centre/radius (falling back to the crop
    frames for pickles that predate the full-map fields); positions are
    propagated to the observation epoch. Returns [] on any failure so plotting
    never breaks.
    """
    try:
        from astropy.wcs import WCS
        hdrs = fitstate.get('full_wcs_headers') or fitstate.get('wcs_headers') or []
        imgs = fitstate.get('full_images') or fitstate.get('images') or []
        aspp_list = fitstate.get('aspp_list') or []
        if not hdrs or not imgs:
            return []
        i = max(range(len(imgs)), key=lambda k: imgs[k].size)
        wcs = WCS(hdrs[i])
        ny, nx = imgs[i].shape
        ra, dec = wcs.wcs_pix2world([[(nx - 1) / 2.0, (ny - 1) / 2.0]], 0)[0]
        aspp = float(aspp_list[i]) if i < len(aspp_list) else 1.6
        radius = 0.5 * float(np.hypot(nx, ny)) * aspp + 30.0
        epoch = fitstate.get('observation_epoch') or 2011.5
        return db.get_external_catalog_sources_near(
            float(ra), float(dec), radius, catalogs=('tycho2', 'simbad'),
            observation_epoch=float(epoch))
    except Exception:
        return []


def save_diagnostic_pdf(obsid: int,
                        fitstate: dict,
                        fit_dir: Path) -> None:
    """Save a 3-column × n_wav-row diagnostic PDF using make_diagnostic_figure.

    The PDF is written next to the per-wavelength FITS files.
    Columns: Obs data with WCS labels | PSF model | (data−model)/σ residuals.
    """
    fig = make_diagnostic_figure(
        fitstate['obsid'],
        fitstate['wav_list'],
        fitstate['images'],
        fitstate['models'],
        fitstate['residuals'],
        fitstate['wcs_headers'],
        fitstate['aspp_list'],
        fitstate['results_by_wav'],
        primary_name=fitstate['primary_name'],
        catalog_sources=fitstate.get('catalog_sources'),
    )
    pdf_path = fit_dir / f'{obsid}-psffit.pdf'
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches='tight', dpi=110)
    plt.close(fig)


def save_image_error_diagnostic_pdf(obsid: int,
                                    fitstate: dict,
                                    fit_dir: Path) -> None:
    """Save a full/crop image+coverage footprint diagnostic PDF."""
    required = ('full_images', 'full_coverages', 'full_wcs_headers', 'coverages')
    if not all(k in fitstate for k in required):
        # Older fitstates predate the stored coverage maps; a re-fit repopulates
        # them. Skip rather than fall back to the (now removed) error panels.
        return

    # Random-aperture reference coverage and +/-20% band, per wavelength.
    diags = fitstate.get('random_aperture_diagnostics_by_wav') or {}
    coverage_levels_by_wav = {}
    for w, d in diags.items():
        cref = d.get('coverage_ref')
        lo, hi = d.get('cov_range', (0.8, 1.2))
        if cref is not None and np.isfinite(cref) and cref > 0:
            coverage_levels_by_wav[int(w)] = (cref * lo, cref, cref * hi)

    fig = make_image_error_figure(
        fitstate['obsid'],
        fitstate['wav_list'],
        fitstate['full_images'],
        fitstate['full_coverages'],
        fitstate['full_wcs_headers'],
        fitstate['images'],
        fitstate['coverages'],
        fitstate['wcs_headers'],
        fitstate['aspp_list'],
        fitstate['results_by_wav'],
        primary_name=fitstate['primary_name'],
        catalog_sources=fitstate.get('catalog_sources'),
        coverage_levels_by_wav=coverage_levels_by_wav,
    )
    pdf_path = fit_dir / f'{obsid}-full-crop-coverage.pdf'
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches='tight', dpi=110)
    plt.close(fig)


def save_random_aperture_diagnostic_pdf(obsid: int,
                                        fitstate: dict,
                                        fit_dir: Path) -> None:
    """Save the random-aperture flux histogram diagnostic PDF."""
    diags = fitstate.get('random_aperture_diagnostics_by_wav') or {}
    if not diags:
        return
    fig = make_random_aperture_figure(
        fitstate['obsid'],
        fitstate['wav_list'],
        diags,
        primary_name=fitstate['primary_name'],
    )
    pdf_path = fit_dir / f'{obsid}-random-aperture-distribution.pdf'
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, bbox_inches='tight', dpi=110)
    plt.close(fig)


def _estimate_clipped_crop_median(image: np.ndarray,
                                  valid: np.ndarray,
                                  clip_sigma: float = 3.0) -> tuple[float, float]:
    """Estimate a scalar background after clipping positive source pixels.

    The noise estimate uses only pixels below the first-pass median.  For a
    Gaussian, the 31.731% quantile of that lower half sits one sigma below the
    median, because Phi(-1) / Phi(0) = 0.31731.
    """
    data = np.asarray(image[valid], dtype=float)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return 0.0, np.nan

    med0 = float(np.nanmedian(data))
    lower = data[data <= med0]
    if lower.size >= 3:
        one_sigma_quantile = float(np.nanpercentile(lower, 31.7310508))
        sigma = med0 - one_sigma_quantile
    else:
        sigma = np.nan

    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(1.4826 * np.nanmedian(np.abs(data - med0)))
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.nanstd(data))

    if np.isfinite(sigma) and sigma > 0:
        clipped = data[data <= med0 + clip_sigma * sigma]
        if clipped.size:
            return float(np.nanmedian(clipped)), float(sigma)
    return med0, float(sigma) if np.isfinite(sigma) else np.nan


def _apply_background_mode(images_data: list[dict],
                           mode: str,
                           verbose: bool = False) -> None:
    """Apply optional scalar background subtraction to loaded images in-place.

    background_mode encodes the two axes: {none, crop-nodc, crop-dc,
    annulus-nodc, annulus-dc}. Without a DC term (``-nodc``) the crop
    clipped-median scalar is pre-subtracted for the fit; with ``-dc`` the fit
    floats the level instead, so nothing is pre-subtracted here (the crop scalar
    is still computed and stored, for the aperture sky when region == crop).
    The ``annulus`` per-source local sky is measured/subtracted later, at
    aperture time.
    """
    if mode not in {'none', 'crop-nodc', 'crop-dc', 'annulus-nodc', 'annulus-dc'}:
        raise ValueError(
            "background mode must be 'none', 'crop-nodc', 'crop-dc', "
            "'annulus-nodc', or 'annulus-dc'")

    fit_dc = mode.endswith('-dc')
    # Compute the crop clipped-median for every non-'none' mode; only subtract it
    # from the image when there is no DC term to absorb the level.
    compute_scalar = mode != 'none'
    presubtract = compute_scalar and not fit_dc

    for img_data in images_data:
        if not compute_scalar:
            bg_level = 0.0
            bg_sigma = np.nan
        else:
            valid = (
                np.isfinite(img_data['image'])
                & np.isfinite(img_data['coverage'])
                & (img_data['coverage'] > 0)
            )
            bg_level, bg_sigma = _estimate_clipped_crop_median(
                img_data['image'], valid)
            if not np.isfinite(bg_level):
                bg_level = 0.0
            if presubtract:
                img_data['image'] = img_data['image'] - bg_level
                img_data['full_image'] = img_data['full_image'] - bg_level

        img_data['background_mode'] = mode
        img_data['background_level'] = bg_level
        img_data['background_sigma'] = bg_sigma
        if verbose and mode != 'none':
            sigma_text = (
                f', sigma={bg_sigma * 1000:.4g} mJy/pixel'
                if np.isfinite(bg_sigma) else ''
            )
            # -dc modes don't pre-subtract (the DC term absorbs the level); the
            # crop scalar is only estimated (used at aperture time for crop-dc).
            verb = 'subtracted' if presubtract else 'estimated (crop scalar)'
            print(f'    {img_data["wav"]}μm background {mode} {verb}: '
                  f'{bg_level * 1000:.4g} mJy/pixel{sigma_text}')


def run_one_obsid(obsid: int,
                  db: HerschelDB,
                  output_dir: Path | None = None,
                  catalog_matches: CatalogMatchStore | None = None,
                  pos_limit_arcsec: float = POS_LIMIT_ARCSEC,
                  background_mode: str = 'annulus-dc',
                  annulus_radii: dict | None = None,
                  psf_method: str = 'idl',
                  model_builder: str = 'default',
                  results_table: str = PSF_RESULTS_TABLE,
                  map_product: str = 'jsmap',
                  dry_run: bool = False,
                  write_db: bool = True,
                  write_products: bool = True,
                  verbose: bool = True) -> list[dict]:
    """Run simultaneous multi-wavelength PSF fitting for one ObsID.

    Returns a list of result dicts (one per wavelength / source),
    suitable for write_psf_results().  A per-target structured log is captured
    and, when products are written, saved as ``<obsid>-fitlog.json`` next to the
    diagnostic products (or under ``_fitlog_errors/`` if the fit fails before an
    output directory is known).
    """
    obsid = int(obsid)
    out_root = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    fitlog = FitLog(obsid).attach()
    try:
        return _run_one_obsid_impl(
            obsid, db,
            output_dir=output_dir,
            catalog_matches=catalog_matches,
            pos_limit_arcsec=pos_limit_arcsec,
            background_mode=background_mode,
            annulus_radii=annulus_radii,
            psf_method=psf_method,
            model_builder=model_builder,
            results_table=results_table,
            map_product=map_product,
            dry_run=dry_run,
            write_db=write_db,
            write_products=write_products,
            verbose=verbose,
            fitlog=fitlog,
        )
    except Exception as exc:
        log.exception('ObsID %s fit failed: %s', obsid, exc)
        fitlog.set_summary(failed=True, error=repr(exc))
        raise
    finally:
        if write_products and not dry_run:
            try:
                target = fitlog.output_path or (
                    out_root / ERROR_LOG_DIRNAME / f'{obsid}{FITLOG_SUFFIX}')
                fitlog.write(target)
            except Exception as exc:
                log.warning('Could not write fit log for %s: %s', obsid, exc)
        fitlog.detach()


def _run_one_obsid_impl(obsid: int,
                        db: HerschelDB,
                        output_dir: Path | None = None,
                        catalog_matches: CatalogMatchStore | None = None,
                        pos_limit_arcsec: float = POS_LIMIT_ARCSEC,
                        background_mode: str = 'annulus-dc',
                        annulus_radii: dict | None = None,
                        psf_method: str = 'idl',
                        model_builder: str = 'default',
                        results_table: str = PSF_RESULTS_TABLE,
                        map_product: str = 'jsmap',
                        dry_run: bool = False,
                        write_db: bool = True,
                        write_products: bool = True,
                        verbose: bool = True,
                        fitlog: FitLog | None = None) -> list[dict]:
    """Implementation of :func:`run_one_obsid`; see that wrapper for the log."""
    if fitlog is None:
        fitlog = FitLog(obsid)
    if annulus_radii is None:
        annulus_radii = ANNULUS_RADII
    if output_dir is None:
        output_dir = OUTPUT_DIR

    obsid = int(obsid)
    if verbose:
        print(f'\n=== ObsID {obsid} ===')

    # -----------------------------------------------------------------
    # Query DB for file list and config
    # -----------------------------------------------------------------
    fits_rows = db.get_fits_for_obsid(obsid)
    if fits_rows.empty:
        print(f'  [WARN] No AllFits entries for {obsid}')
        return []
    fits_rows = fits_rows.sort_values('wavelnth').drop_duplicates('wavelnth')

    # Optionally swap the HPF map file for the alternate product (JScanam).
    # All other AllFits metadata (object, ra_nom, proposal, ...) and every config
    # (apertures, offsets, catalogue start) is product-independent, so only the
    # file/path columns change.  Default 'hpf' leaves fits_rows untouched.
    #
    # The alt product (e.g. JScanam) is a Level-2.5 combined map that only exists
    # for observations concatenated into a level-2.5 reduction; standalone single
    # observations have only the per-obsid Level-2 photProject map.  When an obsid
    # lacks a complete alt-map set we FALL BACK to those default (Level-2) AllFits
    # maps rather than dropping the observation -- and we do so for EVERY band, so
    # a single observation is never fit from a mix of map reductions ("if we fall
    # through for one, fall through for all").
    if map_product != 'hpf':
        alt = db.get_alt_maps_for_obsid(obsid, map_product)
        alt_by_wav = {int(r['wavelnth']): (r['file'], r['path'])
                      for _, r in alt.iterrows()}
        missing = sorted(int(row['wavelnth']) for _, row in fits_rows.iterrows()
                         if int(row['wavelnth']) not in alt_by_wav)
        if missing:
            fitlog.warn('alt_map_fallback',
                        f'No {map_product} map for {missing}um; falling back to '
                        f'the default (Level-2) maps for all bands of this obsid.',
                        wav=int(missing[0]))
            if verbose:
                print(f'  [FALLBACK] no {map_product} map for {missing}um — '
                      f'using default (Level-2) maps for all bands')
            # leave fits_rows as the default AllFits (Level-2) maps, untouched
        else:
            kept = []
            for _, row in fits_rows.iterrows():
                row = row.copy()
                row['file'], row['path'] = alt_by_wav[int(row['wavelnth'])]
                kept.append(row)
            fits_rows = pd.DataFrame(kept)

    # A level-2 (photProject, ``hpppmap``) obsid has no map-product variant: it is
    # the same map whatever ``--map-product`` is requested (either resolved here as
    # the AllFits default, or reached via the alt-map fallback above).  photProject
    # preserves the full PSF skirt (like JScanam, unlike the high-pass HPF), so it
    # is ALWAYS fit with the full-skirt jsmap beam regardless of the run's beam set,
    # and its fit is product-independent (propagated to every product table on
    # write; see _result_target_tables).
    is_level2 = (not fits_rows.empty
                 and fits_rows['file'].astype(str).str.lower()
                 .str.contains('hpppmap').all())
    fit_beam_set = 'jsmap' if is_level2 else _psf_beam_set()
    if is_level2 and fit_beam_set != _psf_beam_set():
        fitlog.warn('level2_beam_override',
                    f'Level-2 photProject obsid: fitting with the full-skirt '
                    f'{fit_beam_set!r} beam (run beam set is {_psf_beam_set()!r}).')
        if verbose:
            print(f'  [LEVEL-2] photProject map — using {fit_beam_set} beam '
                  f'(product-independent; propagated to all product tables)')

    psf_config   = db.get_psf_config(obsid)
    if catalog_matches is None:
        catalog_matches = CatalogMatchStore(db_path=db.db_path)

    # Per-wavelength aperture radius overrides (from psf_ap)
    ap_overrides = psf_config['ap']   # {wav: radius_arcsec}

    # Image centre/reference: use the AllFits ra_nom/dec_nom nominal target
    # position.  psf_offset is NOT applied here — IDL source positions already
    # encode any required offset; applying psf_offset would double-correct.
    # IDL used AllFits.object for the primary source name.
    primary_name = str(fits_rows.iloc[0]['object']).strip()
    programme = str(fits_rows.iloc[0].get('proposal', '')).strip()
    output_target_name = str(fits_rows.iloc[0].get('object', primary_name)).strip() or primary_name
    fit_dir = _fit_output_dir(output_dir, programme, output_target_name, obsid)
    fitlog.output_path = fit_dir / f'{obsid}{FITLOG_SUFFIX}'
    fitlog.set_summary(
        primary_name=primary_name,
        programme=programme,
        output_dir=str(fit_dir),
        n_wav=int(len(fits_rows)),
        wavelengths=sorted(int(w) for w in fits_rows['wavelnth'].unique()),
        psf_method=psf_method,
        model_builder=model_builder,
        background_mode=background_mode,
        map_product=map_product,
    )
    nom = db.get_nominal_radec(obsid)
    if nom is not None:
        ra_target, dec_target = nom
    else:
        ra_target, dec_target = None, None

    # Both PACS wavelengths are observed simultaneously, so every row shares the
    # same date-obs; using the first (lowest-wavelength) row's date is exact, not
    # arbitrary (verified: all ObsID groups have a single distinct date-obs).
    obs_epoch = decimal_year(fits_rows.iloc[0].get('date-obs'), fallback=2011.5)
    catalog_match = catalog_matches.get_for_allfits_no(
        int(fits_rows.iloc[0]['no']),
        target_epoch=obs_epoch,
    )
    fit_start_match = catalog_match
    if fit_start_match is None and ra_target is not None and dec_target is not None:
        start_ra, start_dec = allfits_nominal_to_epoch(
            ra_target, dec_target,
            fits_rows.iloc[0].get('pmra'), fits_rows.iloc[0].get('pmdec'),
            obs_epoch,
        )
        fit_start_match = {
            'catalog': 'AllFits',
            'source_id': 'ra_nom+pm',
            'ra': start_ra,
            'de': start_dec,
            'sep_arcsec': 0.0,
            'match_epoch': 2000.0,
            'position_epoch': obs_epoch,
        }

    # Record the catalogue-start decision and Simbad-cache health so a bulk
    # scan of the logs can find targets that fell back off Simbad.
    if fit_start_match is not None:
        fitlog.event(
            'catalog_start',
            catalog=fit_start_match.get('catalog'),
            source_id=fit_start_match.get('source_id'),
            sep_arcsec=fit_start_match.get('sep_arcsec'),
            position_epoch=fit_start_match.get('position_epoch'),
            obs_epoch=obs_epoch,
            fell_back=(catalog_match is None),
        )
        if catalog_match is None:
            fitlog.warn('catalog_fallback',
                        f'No Simbad match; started from '
                        f'AllFits ra_nom+pm at epoch {obs_epoch:.3f}.')
        else:
            # High-PM target matched to a catalogue source that carries no PM:
            # the start is then frozen at the match epoch and may be off.
            pm = fits_rows.iloc[0].get('pmra')
            pmd = fits_rows.iloc[0].get('pmdec')
            has_pm = catalog_match.get('pmra_masyr') is not None
            try:
                big_pm = (abs(float(pm)) > 0.05) or (abs(float(pmd)) > 0.05)
            except (TypeError, ValueError):
                big_pm = False
            if big_pm and not has_pm:
                fitlog.warn(
                    'high_pm_no_catalog_pm',
                    f'High-PM target (AllFits pmra={pm}, pmdec={pmd} "/yr) '
                    f'matched {fit_start_match.get("catalog")}:'
                    f'{fit_start_match.get("source_id")} without proper motion; '
                    'start frozen at match epoch.')
    else:
        fitlog.warn('no_start_position',
                    'No catalogue match and no AllFits ra_nom/dec_nom; '
                    'fit start is undefined.')
    n_simbad = getattr(catalog_matches, 'n_simbad_sources', None)
    if n_simbad is not None:
        fitlog.event('simbad_cache', n_sources=int(n_simbad),
                     load_error=getattr(catalog_matches, 'simbad_load_error', None))

    if verbose:
        print(f'  Target: {primary_name}, RA={ra_target}, Dec={dec_target}')
        print(f'  Files:  {len(fits_rows)} (wavelengths: {sorted(fits_rows["wavelnth"].unique())})')
        print(f'  Output: {fit_dir}')
        if fit_start_match:
            print(f'  Catalog start: {fit_start_match["catalog"]} '
                  f'{fit_start_match["source_id"]} '
                  f'({fit_start_match["sep_arcsec"]:.2f}" from AllFits ra_nom; '
                  f'match epoch {fit_start_match.get("match_epoch", 2000.0):.1f}; '
                  f'fit epoch {fit_start_match.get("position_epoch", obs_epoch):.2f})')
        else:
            print('  Catalog start: no Simbad match; using AllFits ra_nom')
        print(f'  Sources: {1 + len(psf_config["extra"])} source(s), '
              f'ap_overrides={ap_overrides}')
        if psf_config['offset']:
            off = psf_config['offset']
            print(f'  psf_offset in DB (dbltie={off["dbltie"]}): '
                  f'xoff={off["xoff"]}", yoff={off["yoff"]}" — applied to catalog start')
        print(f'  PSF method: {psf_method}; model builder: {model_builder}')

    sources = build_sources(primary_name,
                            ra_target or 0.0, dec_target or 0.0,
                            fit_start_match, psf_config)

    # Shift the crop centre to the midpoint of the source bounding box so the
    # image isn't dominated by empty sky on the opposite side of distant companions.
    x_mid = 0.0   # arcsec offset of bounding-box centre from ra_nom (x0 convention)
    y_mid = 0.0
    if ra_target is not None and dec_target is not None and sources:
        xs = [s['x0'] for s in sources]
        ys = [s['y0'] for s in sources]
        x_mid = (min(xs) + max(xs)) / 2.0   # arcsec east of ra_nom (x0>0 = west)
        y_mid = (min(ys) + max(ys)) / 2.0   # arcsec north of dec_nom
        cos_dec = np.cos(np.radians(dec_target))
        # x0 = -(ra_src - ra_nom)*cos*3600 → shift ra by -x_mid/cos/3600
        ra_target  = ra_target  - x_mid / cos_dec / 3600.0
        dec_target = dec_target + y_mid / 3600.0
        sources = [{**s, 'x0': s['x0'] - x_mid, 'y0': s['y0'] - y_mid}
                   for s in sources]

    target_radec = (float(ra_target), float(dec_target)) if (
        ra_target is not None and dec_target is not None) else None

    ref_row = fits_rows.iloc[0]
    ref_wav_est = int(ref_row['wavelnth'])
    ref_path = remap_path(str(ref_row['path'])) / str(ref_row['file'])
    ref_aspp_est = _fits_image_aspp(ref_path, _PACS_ASPP.get(ref_wav_est, 1.6))
    ref_crop_half = _compute_idl_ref_crop_half(sources, ref_aspp_est, ap_overrides)

    # -----------------------------------------------------------------
    # Load all wavelength images
    # -----------------------------------------------------------------

    images_data = []   # one dict per wavelength (from load_herschel_image)
    for _, row in fits_rows.iterrows():
        wav = int(row['wavelnth'])
        fits_path = remap_path(str(row['path'])) / str(row['file'])
        if not fits_path.exists():
            print(f'  [SKIP] {wav}μm — file not found: {fits_path}')
            continue
        aspp_est = _fits_image_aspp(fits_path, _PACS_ASPP.get(wav, ref_aspp_est))
        crop_half = _scale_idl_crop_half(ref_crop_half, ref_aspp_est, aspp_est)
        # NB: the crop is NOT enlarged for the annulus. The annulus (and aperture)
        # are measured on the full map, so the crop size is irrelevant to them; but
        # the crop drives the clipped-median background scalar the fit sees, so
        # growing it would shift the PSF flux (measured ~3-6% at 160um). annulus
        # therefore leaves the fit byte-identical to clipped-median. The diagnostic
        # panel may clip the outer annulus ring for small-aperture sources — cosmetic.
        crop_half = _ensure_aperture_crop_half(
            crop_half,
            sources,
            aspp_est,
            ap_overrides.get(wav),
            pos_limit_arcsec,
        )
        if verbose:
            print(f'  Loading {wav}μm  {fits_path.name}  (crop_half={crop_half})')
        try:
            img_data = load_herschel_image(str(fits_path), target_radec=target_radec,
                                           crop_half=crop_half)
        except Exception as exc:
            print(f'  [ERR] {wav}μm loading: {exc}')
            if verbose:
                traceback.print_exc()
            fitlog.warn('image_load_error',
                        f'Failed to load {wav}um image {fits_path.name}: {exc}',
                        wav=int(wav))
            continue
        if target_radec is not None:
            img_data['crop_center_offset_arcsec'] = _crop_center_offset_arcsec(
                img_data, target_radec)
            if verbose:
                dx_c, dy_c = img_data['crop_center_offset_arcsec']
                print(f'    crop centre offset from fit anchor: '
                      f'x={dx_c:+.2f}", y={dy_c:+.2f}"')
        else:
            img_data['crop_center_offset_arcsec'] = (0.0, 0.0)
        img_data['fits_path'] = fits_path
        images_data.append(img_data)

    if not images_data:
        print(f'  [WARN] No images loaded for {obsid}')
        return []

    _apply_background_mode(images_data, background_mode, verbose=verbose)

    if dry_run:
        if verbose:
            for d in images_data:
                print(f'    [DRY-RUN] {d["wav"]}μm loaded OK, shape={d["image"].shape}')
        return []

    # -----------------------------------------------------------------
    # Load PSFs (one per wavelength)
    # -----------------------------------------------------------------
    psfs = []
    for img_data in images_data:
        wav     = img_data['wav']
        posangle = img_data['posangle']
        aspp    = img_data['aspp']
        crop_half = min(img_data['image'].shape[0] // 2, 20)

        psf_file = select_psf(wav, beam_set=fit_beam_set)
        psf = load_psf(psf_file, posangle, crop_half, img_aspp=aspp,
                       method=psf_method)
        psfs.append(psf)

    # -----------------------------------------------------------------
    # Simultaneous multi-wavelength PSF fit
    # -----------------------------------------------------------------
    wav_list  = [d['wav'] for d in images_data]
    aspp_list = [d['aspp'] for d in images_data]
    img_arrays = [d['image'] for d in images_data]
    err_arrays = [d['error'] for d in images_data]

    # -dc modes: solve a per-wavelength DC offset over a disk of radius r_out
    # (aperture-clamped) around the sources instead of pre-subtracting a scalar.
    fit_background = background_mode.endswith('-dc')
    fit_annulus_r_out = None
    if fit_background:
        fit_annulus_r_out = []
        for wav in wav_list:
            aprad_w = ap_overrides.get(int(wav), DEFAULT_APRAD.get(int(wav), 5.0))
            _, r_out = _effective_annulus_radii(int(wav), aprad_w, annulus_radii)
            fit_annulus_r_out.append(float(r_out) if np.isfinite(r_out) else 30.0)

    fit = fit_psf_multi(
        images=img_arrays,
        errors=err_arrays,
        psfs=psfs,
        aspp_list=aspp_list,
        sources=sources,
        pos_limit_arcsec=pos_limit_arcsec,
        wav_list=wav_list,
        image_center_offsets_arcsec=[
            d.get('crop_center_offset_arcsec', (0.0, 0.0))
            for d in images_data
        ],
        model_builder=model_builder,
        fit_background=fit_background,
        fit_annulus_r_out=fit_annulus_r_out,
    )

    # Record convergence/quality diagnostics for bulk inspection.
    fitlog.event(
        'fit',
        chisq_dof=float(fit['chisq_dof']),
        n_sources=len(fit['sources']),
        success=fit.get('success'),
        status=fit.get('status'),
        nfev=fit.get('nfev'),
        pos_at_limit=fit.get('pos_at_limit'),
        pos_limit_arcsec=fit.get('pos_limit_arcsec'),
        start_arcsec=[[float(s.get('x0', 0.0)), float(s.get('y0', 0.0))]
                      for s in sources],
        fit_arcsec=[[float(s['xs_arcsec']), float(s['ys_arcsec'])]
                    for s in fit['sources']],
    )
    if fit.get('pos_at_limit'):
        fitlog.warn('pos_at_limit',
                    f'Fitted position reached the +-{pos_limit_arcsec}" search '
                    'boundary; inspect this fit manually.')
    if fit.get('success') is False:
        fitlog.warn('not_converged',
                    f'least_squares did not converge (status='
                    f'{fit.get("status")}, nfev={fit.get("nfev")}).')
    if float(fit['chisq_dof']) > CHISQ_DOF_WARN:
        fitlog.warn('high_chisq',
                    f'High reduced chi-square ({fit["chisq_dof"]:.1f} > '
                    f'{CHISQ_DOF_WARN}); fit/PSF likely mismatched — inspect.')

    if verbose:
        print(f'  chisq/dof={fit["chisq_dof"]:.3f}  '
              f'xs={fit["sources"][0]["xs_arcsec"]:.2f}"  '
              f'ys={fit["sources"][0]["ys_arcsec"]:.2f}"')
        src0 = fit['sources'][0]
        for w_idx, (d, wav) in enumerate(zip(images_data, wav_list)):
            fl_mJy = src0['fluxes'][w_idx] * 1000
            print(f'    {wav}μm  flux(psf)={fl_mJy:.2f} mJy')

    # -----------------------------------------------------------------
    # Per-wavelength: aperture photometry, FITS output, DB rows
    # -----------------------------------------------------------------
    results = []
    ref_aspp = aspp_list[0]
    ref_image_shape = images_data[0]['image'].shape
    ref_wcs = images_data[0]['wcs']
    ref_center_offset = images_data[0].get('crop_center_offset_arcsec', (0.0, 0.0))
    source_radec = []
    source_fit_offsets_arcsec = []
    for s_idx, src in enumerate(fit['sources']):
        xs_arcsec = src['xs_arcsec']
        ys_arcsec = src['ys_arcsec']
        if target_radec is not None:
            ra_s, dec_s = _apply_coord_offset(
                target_radec[0], target_radec[1], xs_arcsec, ys_arcsec)
        else:
            ra_s, dec_s = pixel_offset_to_radec(
                ref_wcs, ref_image_shape,
                (xs_arcsec - ref_center_offset[0]) / ref_aspp,
                (ys_arcsec - ref_center_offset[1]) / ref_aspp)
        source_radec.append((ra_s, dec_s))
        # Offset from the supposed position at the observation epoch
        # (catalogue/PM-propagated, before any manual psf_offset nudge) to the
        # fitted location, in arcsec.  This is the real source displacement, not
        # the residual wander from the nudged fit-start.  Falls back to the
        # fit-start when no epoch base was recorded (e.g. legacy fitstates).
        x0_epoch = float(sources[s_idx].get('x0_epoch',
                                            sources[s_idx].get('x0', 0.0)))
        y0_epoch = float(sources[s_idx].get('y0_epoch',
                                            sources[s_idx].get('y0', 0.0)))
        source_fit_offsets_arcsec.append((xs_arcsec - x0_epoch,
                                          ys_arcsec - y0_epoch))

    source_components_by_wav = build_source_model_components(
        fit,
        psfs,
        [d['image'].shape for d in images_data],
        aspp_list,
        wav_list=wav_list,
        image_center_offsets_arcsec=[
            d.get('crop_center_offset_arcsec', (0.0, 0.0))
            for d in images_data
        ],
        model_builder=model_builder,
    )
    # Aperture photometry of any source subtracts the fitted models of every
    # OTHER source from the image first, so a neighbour's flux never leaks into
    # the aperture.  This intentionally subtracts all non-measured sources (not
    # just manually added Xn background extras): a real source inside a primary
    # aperture should also have its PSF removed before the aperture is measured.
    n_sources = len(fit['sources'])
    random_aperture_diagnostics_by_wav = {}

    for w_idx, (img_data, psf, wav) in enumerate(zip(images_data, psfs, wav_list)):
        image    = img_data['image']
        error    = img_data['error']
        wcs      = img_data['wcs']
        full_image = img_data['full_image']
        full_coverage = img_data['full_coverage']
        full_wcs = img_data['full_wcs']
        aspp     = img_data['aspp']
        fits_path = img_data['fits_path']
        center_xoff_as, center_yoff_as = img_data.get(
            'crop_center_offset_arcsec', (0.0, 0.0))

        # Convert shared arcsec position to per-wavelength pixels
        xs_arcsec = fit['sources'][0]['xs_arcsec']
        ys_arcsec = fit['sources'][0]['ys_arcsec']
        xs_px = (xs_arcsec - center_xoff_as) / aspp
        ys_px = (ys_arcsec - center_yoff_as) / aspp

        # RA/Dec from fitted position
        ra_fit, dec_fit = source_radec[0]

        # Aperture photometry
        if wav in ap_overrides:
            aprad      = ap_overrides[wav]
            prefer_ap  = True
        else:
            aprad      = DEFAULT_APRAD.get(wav, 5.0)
            prefer_ap  = False

        # Per-source local sky annulus (annulus background mode only). Radii are
        # per band; each source's annulus excludes pixels near any OTHER source so
        # a neighbour is never measured as sky (belt-and-braces on top of the
        # neighbour-model subtraction below). Measured on the full map.
        use_annulus = background_mode.startswith('annulus')
        # crop-dc: image is not pre-subtracted (the DC handles the fit level), so
        # the aperture still needs the crop clipped-median scalar as its sky.
        crop_dc_sky = (float(img_data.get('background_level', 0.0))
                       if background_mode == 'crop-dc' else 0.0)
        if use_annulus:
            ann_in, ann_out = _effective_annulus_radii(int(wav), aprad, annulus_radii)
            cfg_in = annulus_radii.get(int(wav), (np.nan, np.nan))[0]
            if np.isfinite(ann_in) and np.isfinite(cfg_in) and ann_in > cfg_in + 1e-6:
                fitlog.warn('annulus_clamped',
                            f'{wav}um: annulus inner radius raised {cfg_in:.1f}"'
                            f'->{ann_in:.1f}" to clear the {aprad:.1f}" aperture '
                            f'(outer {ann_out:.1f}").', wav=int(wav))
                if verbose:
                    print(f'    {wav}μm annulus clamped to {ann_in:.1f}-{ann_out:.1f}"'
                          f' (aperture {aprad:.1f}")')
        else:
            ann_in = ann_out = np.nan
        all_src_px = []
        for ra_o, dec_o in source_radec:
            p = full_wcs.wcs_world2pix([[ra_o, dec_o]], 0)[0]
            all_src_px.append((float(p[1]), float(p[0])))   # (row, col)

        def _annulus_sky(ap_image, ra_s, dec_s, s_idx):
            """Local sky per pixel for source s_idx. Falls back to the crop
            clipped-median scalar (crop-dc) or 0.0 when the annulus is off."""
            if not (use_annulus and np.isfinite(ann_in) and np.isfinite(ann_out)):
                return crop_dc_sky
            excl = [all_src_px[j] for j in range(n_sources) if j != s_idx]
            sky_pp, _sig, n_pix = annulus_background(
                ap_image, full_wcs, ra_s, dec_s, ann_in, ann_out, aspp,
                coverage=full_coverage, exclude_centres_px=excl,
                exclude_radius_arcsec=ANNULUS_NEIGHBOUR_EXCLUDE,
                min_pix=ANNULUS_MIN_PIX)
            if not np.isfinite(sky_pp):
                fitlog.warn('annulus_starved',
                            f'{wav}um source {s_idx}: only {n_pix} annulus '
                            f'pixels (< {ANNULUS_MIN_PIX}); annulus sky skipped.',
                            wav=int(wav))
                return 0.0
            return float(sky_pp)

        primary_ap_image = _full_image_with_sources_subtracted(
            full_image,
            img_data['crop_origin'],
            source_components_by_wav[w_idx],
            [idx for idx in range(n_sources) if idx != 0],
        )
        primary_sky_pp = _annulus_sky(primary_ap_image, ra_fit, dec_fit, 0)
        apflux_corrected = measure_aperture_flux(
            primary_ap_image, full_wcs, ra_fit, dec_fit, aprad, wav, aspp,
            sky_per_pixel=primary_sky_pp)
        px0 = full_wcs.wcs_world2pix([[ra_fit, dec_fit]], 0)[0]
        r0, c0 = int(round(px0[1])), int(round(px0[0]))
        if 0 <= r0 < full_coverage.shape[0] and 0 <= c0 < full_coverage.shape[1]:
            primary_coverage = float(full_coverage[r0, c0])
        else:
            primary_coverage = np.nan
            fitlog.warn('primary_off_map',
                        f'Primary fitted position falls outside the {wav}um '
                        'coverage map; coverage/error set to NaN.',
                        wav=int(wav))
        rand_diag = random_aperture_diagnostics(
            primary_ap_image, full_coverage, aspp, aprad, (float(px0[1]), float(px0[0])),
            wav, coverage_ref=primary_coverage)
        rand_diag['name'] = primary_name
        rand_diag['apflux_corrected'] = apflux_corrected
        rand_e_aper = float(rand_diag['rand_e_aper'])
        random_aperture_diagnostics_by_wav[int(wav)] = rand_diag

        # FITS output
        model_w     = fit['models'][w_idx]
        residuals_w = fit['residuals'][w_idx]

        src0 = fit['sources'][0]
        flux_val = apflux_corrected if prefer_ap else src0['fluxes'][w_idx]
        flux_src = 'ap' if prefer_ap else 'psf'
        if verbose:
            print(f'    {wav}μm  flux({flux_src})={flux_val*1000:.2f} mJy  '
                  f'apflux={apflux_corrected*1000:.2f} mJy  '
                  f'xoff={xs_px:.2f}px  yoff={ys_px:.2f}px')

        # Per-wavelength primary photometry + random-aperture distribution diagnostics
        # into the structured fitlog (aggregatable across all targets without loading
        # the per-target fitstate pickles).
        def _f(x):
            try:
                return float(x)
            except (TypeError, ValueError):
                return None
        fitlog.event(
            'photometry', wav=int(wav),
            flux_uncorrected=_f(src0['fluxes'][w_idx]), e_flux=_f(src0['e_fluxes'][w_idx]),
            apflux_corrected=_f(apflux_corrected), aprad=_f(aprad), prefer_ap=bool(prefer_ap),
            coverage=_f(primary_coverage), chisq_dof=_f(fit['chisq_dof']),
            noisefac=_f(fit['noisefacs'][w_idx]),
            xoff_arcsec=_f(source_fit_offsets_arcsec[0][0]),
            yoff_arcsec=_f(source_fit_offsets_arcsec[0][1]),
            background_mode=img_data.get('background_mode', 'none'),
            background_level=_f(img_data.get('background_level', 0.0)),
            background_sigma=_f(img_data.get('background_sigma', np.nan)),
            annulus_in=_f(ann_in), annulus_out=_f(ann_out),
            annulus_sky=_f(primary_sky_pp if use_annulus else np.nan),
            fit_dc=_f((fit.get('dc_by_wav') or [None] * len(wav_list))[w_idx]),
            # random-aperture noise
            rand_e_aper=_f(rand_e_aper),
            rand_e_aper_raw_std=_f(rand_diag.get('raw_std')),
            rand_e_aper_median=_f(rand_diag.get('median')),
            n_rand_candidates=int(rand_diag.get('n_candidates') or 0),
        )

        out_dir  = fit_dir
        out_path = out_dir / f'{obsid}-{wav}um.fits'
        fit_meta = {
            'OBSID':    obsid,
            'NAME':     primary_name,
            'WAV':      wav,
            'RA_FIT':   ra_fit,
            'DEC_FIT':  dec_fit,
            'FLUX_UC':  src0['fluxes'][w_idx],
            'E_FLUX':   src0['e_fluxes'][w_idx],
            'CHISQDOF': fit['chisq_dof'],
            'APFLUX':   apflux_corrected,
            'APRAD':    aprad,
            'RAND_EAP': rand_e_aper,
            'XOFF':     source_fit_offsets_arcsec[0][0],   # arcsec (wander from start)
            'YOFF':     source_fit_offsets_arcsec[0][1],   # arcsec
            'NOISEFAC': fit['noisefacs'][w_idx],
            'BGMODE':   img_data.get('background_mode', 'none'),
            'BGMED':    img_data.get('background_level', 0.0),
            'BGSIG':    img_data.get('background_sigma', np.nan),
            'BGANNIN':  float(ann_in) if np.isfinite(ann_in) else 0.0,
            'BGANNOUT': float(ann_out) if np.isfinite(ann_out) else 0.0,
            'ANNSKY':   float(primary_sky_pp) if use_annulus else 0.0,
            'FITDC':    float((fit.get('dc_by_wav') or [0.0] * len(wav_list))[w_idx]),
            'PSFMETH':  psf_method,
            'MODBUILD': model_builder,
            'MAPPROD':  map_product,
            'BEAMSET':  fit_beam_set,
            'N_SRC':    len(sources),
            'PREF_AP':  int(prefer_ap),
            'APNBSUB':  max(n_sources - 1, 0),
        }
        if write_products:
            save_fit_output(out_path, image, error, model_w, residuals_w,
                            psf, wcs, fit_meta)

        # DB result rows for all sources (aperture flux measured at each source's position)
        for s_idx, src in enumerate(fit['sources']):
            xs_s_arcsec = src['xs_arcsec']
            ys_s_arcsec = src['ys_arcsec']
            # Initial position in the crop-centred frame; diagnostics use this
            # for the open start-position circle.
            x0_as = float(sources[s_idx].get('x0', 0.0)) - center_xoff_as
            y0_as = float(sources[s_idx].get('y0', 0.0)) - center_yoff_as
            fit_x_as = xs_s_arcsec - center_xoff_as
            fit_y_as = ys_s_arcsec - center_yoff_as
            if s_idx == 0:
                ra_s, dec_s = ra_fit, dec_fit
                ap_s = apflux_corrected
                cov_s = primary_coverage
                rand_e_s = rand_e_aper
                sky_pp_s = primary_sky_pp
            else:
                ra_s, dec_s = source_radec[s_idx]
                ap_image_s = _full_image_with_sources_subtracted(
                    full_image,
                    img_data['crop_origin'],
                    source_components_by_wav[w_idx],
                    [idx for idx in range(n_sources) if idx != s_idx],
                )
                sky_pp_s = _annulus_sky(ap_image_s, ra_s, dec_s, s_idx)
                ap_s = measure_aperture_flux(ap_image_s, full_wcs, ra_s, dec_s,
                                             aprad, wav, aspp,
                                             sky_per_pixel=sky_pp_s)
                px_s = full_wcs.wcs_world2pix([[ra_s, dec_s]], 0)[0]
                rs, cs = int(round(px_s[1])), int(round(px_s[0]))
                if 0 <= rs < full_coverage.shape[0] and 0 <= cs < full_coverage.shape[1]:
                    cov_s = float(full_coverage[rs, cs])
                else:
                    cov_s = np.nan
                rand_e_s = random_aperture_error(
                    ap_image_s, full_coverage, aspp, aprad,
                    (float(px_s[1]), float(px_s[0])), wav,
                    coverage_ref=cov_s)
            xoff_s, yoff_s = source_fit_offsets_arcsec[s_idx]
            results.append({
                'ObsId':            obsid,
                'name':             src['name'] or primary_name,
                'coverage':         cov_s,
                'wav':              float(wav),
                'ra':               ra_s,
                'de':               dec_s,
                'flux_uncorrected': src['fluxes'][w_idx],
                'e_flux':           src['e_fluxes'][w_idx],
                'chisq_dof':        fit['chisq_dof'],
                'chisq_model':      fit['chisq_model_by_wav'][w_idx],
                'resid_model_corr': fit['resid_model_corr_by_wav'][w_idx],
                'filename':         fits_path.name,
                'xoff_arcsec':      xoff_s,
                'yoff_arcsec':      yoff_s,
                'x0_arcsec':        x0_as,
                'y0_arcsec':        y0_as,
                'fit_x_arcsec':     fit_x_as,
                'fit_y_arcsec':     fit_y_as,
                'apflux_corrected': ap_s,
                'aprad':            aprad,
                'rand_e_aper':      rand_e_s,
                'bg_var_flag':      bg_var_flag(rand_e_s, src['e_fluxes'][w_idx]),
                # Not DB columns (write_psf_result selects a fixed set); carried
                # in the fitstate so the diagnostic panel can draw the annulus.
                'annulus_in':       float(ann_in) if use_annulus else np.nan,
                'annulus_out':      float(ann_out) if use_annulus else np.nan,
                'annulus_sky':      float(sky_pp_s) if use_annulus else np.nan,
            })

    if not dry_run:
        if write_db:
            _write_results(db, results, results_table, background_mode,
                           verbose=verbose)
        if write_products:
            fitstate = _build_fitstate(
                obsid, primary_name, programme, output_target_name, fit_dir,
                target_radec,
                wav_list, aspp_list,
                images_data, psfs, sources, fit, results,
                observation_epoch=obs_epoch,
                psf_method=psf_method,
                model_builder=model_builder,
                random_aperture_diagnostics_by_wav=random_aperture_diagnostics_by_wav)
            fitstate['catalog_sources'] = catalog_sources_for_fitstate(db, fitstate)
            _save_fitstate_pickle(fitstate, fit_dir)
            # Diagnostic PDFs are cosmetic: a plotting failure must never drop a
            # good fit or its DB row (in parallel mode a raised exception here
            # would make the worker return no results, losing the row).
            for _pdf_fn in (save_diagnostic_pdf,
                            save_image_error_diagnostic_pdf,
                            save_random_aperture_diagnostic_pdf):
                try:
                    _pdf_fn(obsid, fitstate, fit_dir)
                except Exception as _pdf_exc:              # noqa: BLE001
                    print(f'  [WARN] {_pdf_fn.__name__} failed for ObsID '
                          f'{obsid}: {_pdf_exc}')

    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_WORKER_DB: HerschelDB | None = None
_WORKER_OUTPUT_DIR: Path | None = None
_WORKER_CATALOG_MATCHES: CatalogMatchStore | None = None
_WORKER_POS_LIMIT_ARCSEC = POS_LIMIT_ARCSEC
_WORKER_BACKGROUND_MODE = 'none'
_WORKER_ANNULUS_RADII: dict | None = None
_WORKER_PSF_METHOD = 'idl'
_WORKER_MODEL_BUILDER = 'default'
_WORKER_RESULTS_TABLE = PSF_RESULTS_TABLE
_WORKER_MAP_PRODUCT = 'jsmap'
_WORKER_DRY_RUN = False
_WORKER_WRITE_PRODUCTS = True


def _init_parallel_worker(db_path: str | None,
                          output_dir: str | None,
                          pos_limit_arcsec: float,
                          background_mode: str,
                          psf_method: str,
                          model_builder: str,
                          results_table: str,
                          map_product: str,
                          dry_run: bool,
                          write_products: bool,
                          annulus_radii: dict | None = None,
                          beam_set: str | None = None) -> None:
    """Initialise read-only-ish worker state.

    Workers never write SQLite rows.  They keep their own DB connection for
    reads and return result rows to the parent, which is the only writer.
    """
    global _WORKER_DB
    global _WORKER_OUTPUT_DIR
    global _WORKER_CATALOG_MATCHES
    global _WORKER_POS_LIMIT_ARCSEC
    global _WORKER_BACKGROUND_MODE
    global _WORKER_ANNULUS_RADII
    global _WORKER_PSF_METHOD
    global _WORKER_MODEL_BUILDER
    global _WORKER_RESULTS_TABLE
    global _WORKER_MAP_PRODUCT
    global _WORKER_DRY_RUN
    global _WORKER_WRITE_PRODUCTS

    _WORKER_DB = HerschelDB(db_path)
    _WORKER_DB.connect()
    _WORKER_OUTPUT_DIR = Path(output_dir) if output_dir else None
    _WORKER_CATALOG_MATCHES = CatalogMatchStore(db_path=db_path)
    _WORKER_POS_LIMIT_ARCSEC = pos_limit_arcsec
    _WORKER_BACKGROUND_MODE = background_mode
    _WORKER_ANNULUS_RADII = annulus_radii
    _WORKER_PSF_METHOD = psf_method
    _WORKER_MODEL_BUILDER = model_builder
    _WORKER_RESULTS_TABLE = results_table
    _WORKER_MAP_PRODUCT = map_product
    _WORKER_DRY_RUN = dry_run
    _WORKER_WRITE_PRODUCTS = write_products
    if beam_set is not None:
        import psf_photometry as _psfmod
        _psfmod.DEFAULT_BEAM_SET = beam_set


def _run_parallel_obsid(obsid: int | str) -> tuple[int, list[dict], str | None]:
    """Worker entry point for one ObsID."""
    if _WORKER_DB is None or _WORKER_CATALOG_MATCHES is None:
        return int(obsid), [], 'parallel worker was not initialised'

    try:
        results = run_one_obsid(
            int(obsid),
            _WORKER_DB,
            output_dir=_WORKER_OUTPUT_DIR,
            catalog_matches=_WORKER_CATALOG_MATCHES,
            pos_limit_arcsec=_WORKER_POS_LIMIT_ARCSEC,
            background_mode=_WORKER_BACKGROUND_MODE,
            annulus_radii=_WORKER_ANNULUS_RADII,
            psf_method=_WORKER_PSF_METHOD,
            model_builder=_WORKER_MODEL_BUILDER,
            results_table=_WORKER_RESULTS_TABLE,
            map_product=_WORKER_MAP_PRODUCT,
            dry_run=_WORKER_DRY_RUN,
            write_db=False,
            write_products=_WORKER_WRITE_PRODUCTS,
            verbose=False,
        )
        return int(obsid), results, None
    except Exception:
        return int(obsid), [], traceback.format_exc()


def run_obsids_parallel(obsids: list[str],
                        db: HerschelDB,
                        db_path: str | None,
                        output_dir: Path | None,
                        pos_limit_arcsec: float,
                        background_mode: str,
                        psf_method: str,
                        model_builder: str,
                        results_table: str,
                        map_product: str,
                        dry_run: bool,
                        write_products: bool,
                        workers: int,
                        quiet: bool,
                        annulus_radii: dict | None = None,
                        beam_set: str | None = None) -> tuple[int, int]:
    """Run fits in worker processes and write SQLite rows serially afterward."""
    workers = max(1, min(int(workers), len(obsids)))
    if not quiet:
        print(f'Running {len(obsids)} ObsIDs with {workers} worker processes')

    completed: list[tuple[int, list[dict]]] = []
    n_ok = 0
    n_err = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_parallel_worker,
        initargs=(db_path,
                  str(output_dir) if output_dir else None,
                  pos_limit_arcsec,
                  background_mode,
                  psf_method,
                  model_builder,
                  results_table,
                  map_product,
                  dry_run,
                  write_products,
                  annulus_radii,
                  beam_set),
    ) as pool:
        future_to_obsid = {
            pool.submit(_run_parallel_obsid, obsid): int(obsid)
            for obsid in obsids
        }
        for i, future in enumerate(as_completed(future_to_obsid), start=1):
            obsid = future_to_obsid[future]
            try:
                obsid_done, results, error = future.result()
            except Exception:
                print(f'[ERR] ObsID {obsid}: worker process failed')
                if not quiet:
                    traceback.print_exc()
                n_err += 1
                continue

            if error is not None:
                print(f'[ERR] ObsID {obsid_done}: worker exception')
                if not quiet:
                    print(error.rstrip())
                n_err += 1
                continue

            if results:
                completed.append((obsid_done, results))
                n_ok += 1
            elif dry_run:
                n_ok += 1
            else:
                n_err += 1

            if not quiet and (i % 25 == 0 or i == len(obsids)):
                print(f'  Completed {i}/{len(obsids)} '
                      f'({n_ok} succeeded, {n_err} failed/skipped)')

    if dry_run:
        return n_ok, n_err

    if not quiet:
        print(f'Writing DB rows for {len(completed)} completed ObsIDs to {results_table}')
    for obsid, results in sorted(completed, key=lambda item: item[0]):
        try:
            _write_results(db, results, results_table, background_mode)
        except Exception:
            print(f'[ERR] ObsID {obsid}: DB write failed')
            if not quiet:
                traceback.print_exc()
            n_ok -= 1
            n_err += 1

    return n_ok, n_err


def main():
    configure_console_logging()
    ap = argparse.ArgumentParser(description='Run PACS PSF photometry pipeline')
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--obsid', '--obsids', dest='obsids',
                       type=int, nargs='+',
                       help='One or more ObsIDs to process')
    group.add_argument('--all',   action='store_true',
                       help='Process all IDL-style AllFits map groups')
    ap.add_argument('--db',       default=None,
                    help='Path to SQLite database (default: databases/herscheldb.sqlite)')
    ap.add_argument('--output',   default=None,
                    help='Output directory for FITS files')
    ap.add_argument('--pos-limit', type=float, default=POS_LIMIT_ARCSEC,
                    help='Max PSF position offset in arcsec (default: 2px at 1.6"/px, see config.POS_LIMIT_ARCSEC)')
    ap.add_argument('--background',
                    choices=['annulus', 'crop', 'none'],
                    default='annulus',
                    help='Background region (default: annulus). crop = whole-crop '
                         'clipped-median sky (clips positive source pixels, removes '
                         '~half the faint-flux positive bias). annulus = robust, '
                         'neighbour-excluding local per-source sky at aperture time '
                         '(radii from config.ANNULUS_RADII, overridable below). '
                         'none = no background (IDL repro; forces --no-fit-dc). This '
                         'is independent of the DC term.')
    ap.add_argument('--no-fit-dc', dest='fit_dc', action='store_false', default=True,
                    help='Do not float a per-wavelength DC offset in the fit; '
                         'pre-subtract the crop clipped-median scalar instead. By '
                         'default the fit DOES float a DC over the r_out disk.')
    ap.add_argument('--annulus-inner', type=float, default=None,
                    help='Override the annulus inner radius (arcsec) for ALL bands '
                         '(default: per-band config.ANNULUS_RADII). Only used with '
                         '--background annulus.')
    ap.add_argument('--annulus-outer', type=float, default=None,
                    help='Override the annulus outer radius (arcsec) for ALL bands '
                         '(default: per-band config.ANNULUS_RADII). Only used with '
                         '--background annulus.')
    ap.add_argument('--psf-method', choices=['clean', 'idl'], default='clean',
                    help='Calibration PSF extraction mode (default: clean; idl '
                         'reproduces validation edge artifacts).')
    ap.add_argument('--results-table', default=None,
                    help='SQLite table for Python fit rows (default: the concrete '
                         'table for the map product + background + DC choice, e.g. '
                         'tldr_pacs_jsmap_annulus_dc).')
    ap.add_argument('--map-product', choices=['jsmap', 'hpf'], default='jsmap',
                    help='PACS map product to fit (default: jsmap, the JScanam '
                         'sibling maps catalogued by catalog_alt_maps.py). hpf fits '
                         'the high-pass-filtered maps.')
    ap.add_argument('--beams', choices=['jsmap', 'hpf', 'uni'], default=None,
                    help='PACS beam set for fitting. Default: chosen automatically '
                         'to match --map-product (each reduction fit with its own '
                         'repo beam from build_beams.py, data/beams/). Pass to '
                         'override the auto-match (uni beams are build-only; there '
                         'is no uni map-product to fit yet).')
    ap.add_argument('--workers', type=int, default=1,
                    help='Worker processes for --all (default: 1; DB writes stay serial)')
    ap.add_argument('--limit', type=int, default=None,
                    help='Limit --all to the first N ObsIDs (useful for smoke tests)')
    ap.add_argument('--missing-only', action='store_true',
                    help='Process only ObsIDs with no rows in the selected results '
                         'table. Works with --all or an explicit --obsid list.')
    ap.add_argument('--dry-run',  action='store_true',
                    help='Load images but skip fitting and DB writes')
    ap.add_argument('--no-products', action='store_true',
                    help='Skip FITS/PDF/pickle products while still writing DB rows')
    ap.add_argument('-q', '--quiet', action='store_true')
    args = ap.parse_args()

    # 'none' background means no sky at all, so a DC term is meaningless -> force it off.
    if args.background == 'none':
        args.fit_dc = False
    # Internal background_mode encodes both axes: {none, crop-nodc, crop-dc,
    # annulus-nodc, annulus-dc}. The CLI exposes them as region + DC (--no-fit-dc).
    background_mode = ('none' if args.background == 'none'
                       else f"{args.background}-{'dc' if args.fit_dc else 'nodc'}")

    # Default the write target to the concrete table for this configuration, so
    # each variant's fits land in their own table (the psffitting_python view
    # selects among them). Never write to the view itself.
    results_table = args.results_table or psf_results_table_for_product(
        args.map_product, args.background, args.fit_dc)
    args.results_table = results_table

    # Resolve annulus radii: start from the per-band config defaults, then apply
    # any CLI inner/outer override uniformly across bands.
    annulus_radii = dict(ANNULUS_RADII)
    if args.annulus_inner is not None or args.annulus_outer is not None:
        annulus_radii = {
            wav: (args.annulus_inner if args.annulus_inner is not None else r_in,
                  args.annulus_outer if args.annulus_outer is not None else r_out)
            for wav, (r_in, r_out) in annulus_radii.items()
        }
    if args.background == 'annulus':
        print(f'Annulus sky background: radii (arcsec) = {annulus_radii}, '
              f'neighbour-exclude={ANNULUS_NEIGHBOUR_EXCLUDE}, min_pix={ANNULUS_MIN_PIX}')

    # Default the product folder to mirror the results table (one folder per fit
    # configuration), so the on-disk name always matches its DB table; --output
    # overrides.
    output_dir = Path(args.output) if args.output else psf_output_dir(results_table)
    if not args.output:
        print(f'Output dir (auto, mirrors results table): {output_dir}')

    # Beam set is a single global choice per run; set the psf_photometry default
    # (workers get it via the pool initializer). Defaults to match the map product
    # (jsmap map -> jsmap beams, hpf map -> hpf beams); --beams overrides.
    beam_set = args.beams or args.map_product
    _psfmod.DEFAULT_BEAM_SET = beam_set
    print(f'PACS beam set: {beam_set}'
          + ('' if args.beams else f' (auto, matching --map-product {args.map_product})'))

    with HerschelDB(args.db) as db:
        catalog_matches = CatalogMatchStore(db_path=db.db_path)
        if args.obsids:
            obsids = args.obsids
        else:
            obsids = db.get_all_obsids()
            if args.limit is not None:
                obsids = obsids[:max(args.limit, 0)]
            print(f'Processing {len(obsids)} ObsIDs from AllFits map groups')
        if args.missing_only:
            n_before = len(obsids)
            obsids = db.filter_obsids_without_psf_results(
                obsids, table=args.results_table)
            print(f'Missing-only filter for {args.results_table}: '
                  f'{len(obsids)} / {n_before} ObsIDs need fitting')

        if args.all and args.workers > 1:
            n_ok, n_err = run_obsids_parallel(
                obsids,
                db,
                db.db_path,
                output_dir,
                args.pos_limit,
                background_mode,
                args.psf_method,
                'default',
                args.results_table,
                args.map_product,
                args.dry_run,
                not args.no_products,
                args.workers,
                args.quiet,
                annulus_radii=annulus_radii,
                beam_set=beam_set,
            )
        else:
            n_ok = n_err = 0
            for obsid in obsids:
                try:
                    results = run_one_obsid(
                        obsid, db,
                        output_dir=output_dir,
                        catalog_matches=catalog_matches,
                        pos_limit_arcsec=args.pos_limit,
                        background_mode=background_mode,
                        annulus_radii=annulus_radii,
                        psf_method=args.psf_method,
                        model_builder='default',
                        results_table=args.results_table,
                        map_product=args.map_product,
                        dry_run=args.dry_run,
                        write_products=not args.no_products,
                        verbose=not args.quiet,
                    )
                    if results or args.dry_run:
                        n_ok += 1
                    else:
                        n_err += 1
                except Exception as exc:
                    print(f'[ERR] ObsID {obsid}: {exc}')
                    if not args.quiet:
                        traceback.print_exc()
                    n_err += 1

    print(f'\nDone: {n_ok} succeeded, {n_err} failed/skipped.')


if __name__ == '__main__':
    main()
