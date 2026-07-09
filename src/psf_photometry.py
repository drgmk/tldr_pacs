"""PSF photometry for Herschel PACS images.

Ports the IDL pipeline: mdisk_prepare + mdisk_fitpsf + mpfitpsf_func,
keeping the same algorithm but in clean, testable Python.

All images and PSFs are assumed to be in Jy/pixel.
Positions are pixel offsets from the image centre (positive = right/up).
"""

import logging
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.interpolate
import scipy.ndimage
import scipy.stats
from scipy.optimize import least_squares
from astropy.io import fits
from astropy.wcs import WCS
from photutils.aperture import CircularAperture, aperture_photometry as ap_phot

# Warnings are emitted on this logger so the per-target fit log (fit_logging)
# captures them; see run_psf_pipeline.
logger = logging.getLogger('herschel_psf.photometry')


# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------

# All absolute data locations are defined once in config.py (overridable via
# environment variables); re-exported here under their historical names so the
# many importers of psf_photometry.OUTPUT_DIR/DATA_ROOT keep working.
from config import DATA_ROOT, PSF_OUTPUT_DIR as OUTPUT_DIR

# Every beam now lives inside the repo (built by src/build_beams.py from the
# alpha Tau/Boo calibrator maps of each PACS reduction, plus the empirical SPIRE
# models): data/beams/{jsmap,hpf,uni}_beam_{wav}.fits and the SPIRE FITS. The
# science catalogue is fit on JScanam, so 'jsmap' is the default set; 'hpf'/'uni'
# stay selectable for comparison. See select_psf. (The old external
# config.PSF_DIR template dir is no longer used.)
BEAM_DIR = Path(__file__).resolve().parent.parent / 'data' / 'beams'
DEFAULT_BEAM_SET = 'jsmap'

# Critical numbers live in config (the single store); imported here so the
# photometry core and everything importing it from here use the same values.
from config import (  # noqa: E402
    DEFAULT_APRAD, NOISEFAC_PACS, NOISEFAC_SPIRE, POS_LIMIT_ARCSEC,
)

# Default crop half-sizes (pixels) per wavelength — image crop is (2*crop_half+1)^2
DEFAULT_CROP_HALF = {70: 16, 100: 16, 160: 16, 250: 12, 350: 12, 500: 12}


# ---------------------------------------------------------------------------
# Aperture (encircled-energy) corrections
# ---------------------------------------------------------------------------

# PACS encircled-energy-fraction curves (PICC-ME-TN-033 v2.0) in hdbpy/data/.
# File columns: radius[arcsec], EEF(normal), EEF(pixfrac 0.1), Vesta(normal),
# Vesta(pixfrac).  Our HSA maps (HPF/JScanam) are made with PIXFRAC=0.1 (see the
# FITS PIXFRAC keyword), so we use the **pixfrac-0.1** EEF (column 2). The old
# "normal" column (col 1) was chosen to reproduce the legacy IDL aperture table,
# but it is the wrong drizzle configuration for these maps and over-corrects the
# flux by ~3-5% (worse at 160um) — it made bright calibrators read ~5-14% above
# their models. Beyond ~60" the normal and pixfrac columns converge, so column 2
# is correct at all radii used here. (2026-07-04)
_EEF_DIR = Path(__file__).resolve().parent.parent / 'data'
_EEF_FILES = {70: 'EEF_blu_20.txt', 100: 'EEF_grn_20.txt', 160: 'EEF_red_20.txt'}

# SPIRE aperture corrections (Pearson et al. 2014)
_SPIRE_APER_CORR = {250: (22.0, 1.0 / 1.28),
                    350: (30.0, 1.0 / 1.196),
                    500: (42.0, 1.0 / 1.26)}


@lru_cache(maxsize=None)
def _eef_curve(wav: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (radius_arcsec, EEF) for a PACS band from the data tables.

    Column 2 = the pixfrac-0.1 EEF, matching our PIXFRAC=0.1 maps (see note above).
    """
    data = np.loadtxt(_EEF_DIR / _EEF_FILES[int(wav)], usecols=(0, 2))
    return data[:, 0], data[:, 1]


def aperture_correction(wav: int, radius_arcsec: float) -> float:
    """Encircled-energy fraction at the aperture radius for Herschel photometry.

    Divide a measured aperture flux by this fraction to get the total flux.
    PACS values are interpolated from the PICC-ME-TN-033 EEF curves
    (data/EEF_*_20.txt, pixfrac-0.1 column, matching our PIXFRAC=0.1 maps); SPIRE
    uses fixed Pearson et al. (2014) factors at the standard radius.
    """
    wav = int(wav)
    if wav in _EEF_FILES:
        r, eef = _eef_curve(wav)
        return float(np.interp(radius_arcsec, r, eef))
    if wav in _SPIRE_APER_CORR:
        r_std, corr = _SPIRE_APER_CORR[wav]
        return corr if np.isclose(radius_arcsec, r_std) else 1.0
    raise ValueError(f'Unknown wavelength for aperture correction: {wav}')


# ---------------------------------------------------------------------------
# Image resampling (copied from pacs-model/pacs_model.py)
# ---------------------------------------------------------------------------

def congrid(a, newdims, method='linear', centre=False, minusone=False):
    """Arbitrary resampling of source array to new dimension sizes.

    From scipy-cookbook (also in pacs_model.py). Used for rebinning
    the oversampled PSF model back to image resolution.
    """
    if a.dtype not in [np.float64, np.float32]:
        a = a.astype(float)

    m1 = int(minusone)
    ofs = int(centre) * 0.5
    old = np.array(a.shape)
    ndims = len(a.shape)
    if len(newdims) != ndims:
        raise ValueError('congrid: dimension mismatch')
    newdims = np.asarray(newdims, dtype=float)

    if method == 'neighbour':
        dimlist = []
        for i in range(ndims):
            base = np.indices(newdims)[i]
            dimlist.append((old[i] - m1) / (newdims[i] - m1) * (base + ofs) - ofs)
        cd = np.array(dimlist).round().astype(int)
        return a[list(cd)]

    elif method in ('nearest', 'linear'):
        dimlist = []
        for i in range(ndims):
            base = np.arange(newdims[i])
            dimlist.append((old[i] - m1) / (newdims[i] - m1) * (base + ofs) - ofs)
        olddims = [np.arange(i, dtype=float) for i in list(a.shape)]
        mint = scipy.interpolate.interp1d(olddims[-1], a, kind=method,
                                          bounds_error=False, fill_value='extrapolate')
        newa = mint(dimlist[-1])
        trorder = [ndims - 1] + list(range(ndims - 1))
        for i in range(ndims - 2, -1, -1):
            newa = newa.transpose(trorder)
            mint = scipy.interpolate.interp1d(olddims[i], newa, kind=method,
                                              bounds_error=False, fill_value='extrapolate')
            newa = mint(dimlist[i])
        if ndims > 1:
            newa = newa.transpose(trorder)
        return newa

    else:
        raise ValueError(f'congrid: unsupported method {method!r}')


# ---------------------------------------------------------------------------
# Path remapping
# ---------------------------------------------------------------------------

def remap_path(old_path: str) -> Path:
    """Translate old DB paths to the current data location.

    Old paths contain prefixes like /Users/grant/a-extra/rawdata/ or
    /Volumes/hdd/grant/astro/rawdata/.  Strip everything up to and including
    'herschel-archive/auto/' and prepend DATA_ROOT.
    """
    marker = 'herschel-archive/auto/'
    idx = old_path.find(marker)
    if idx >= 0:
        return DATA_ROOT / old_path[idx + len(marker):]
    return Path(old_path)


# ---------------------------------------------------------------------------
# Background estimation (adapted from pacs_model.py Observation._estimate_background)
# ---------------------------------------------------------------------------

def estimate_background(image: np.ndarray,
                        mask: np.ndarray | None = None,
                        sigma_level: float = 3.0,
                        tol: float = 1e-6,
                        max_iter: int = 20) -> tuple[float, float]:
    """Iterative sigma-clipping to estimate background RMS and median.

    Parameters
    ----------
    image : 2D array
    mask  : boolean array; True where pixels should be included.
            If None, use all finite pixels.

    Returns
    -------
    rms, median
    """
    data = image[mask].ravel() if mask is not None else image.ravel()
    data = data[np.isfinite(data)]
    if data.size < 2:
        return np.nan, np.nan

    rms = np.std(data)
    median = np.median(data)
    if rms == 0:
        return 0.0, float(median)
    err = 2 * tol

    for _ in range(max_iter):
        rms_prev = rms
        data = data[data < sigma_level * rms + median]
        rms = np.std(data)
        median = np.median(data)
        err = abs((rms - rms_prev) / rms_prev) if rms_prev != 0 else (0.0 if rms == 0 else tol * 2)
        if err <= tol:
            break
    else:
        if err > tol:
            logger.warning(
                'estimate_background did not converge (rel-change %.2g > tol '
                '%.0e after %d iterations, n=%d)', err, tol, max_iter, data.size)

    return float(rms), float(median)


def _separation_map(shape: tuple[int, int], centre: tuple[float, float],
                    aspp: float) -> np.ndarray:
    """Pixel separation from centre in arcsec."""
    r, c = np.indices(shape)
    return np.sqrt((r - centre[0]) ** 2 + (c - centre[1]) ** 2) * aspp


def annulus_background(image: np.ndarray,
                       wcs: WCS,
                       ra: float,
                       dec: float,
                       r_in_arcsec: float,
                       r_out_arcsec: float,
                       aspp: float,
                       coverage: np.ndarray | None = None,
                       exclude_centres_px: list[tuple[float, float]] | None = None,
                       exclude_radius_arcsec: float = 0.0,
                       min_pix: int = 30,
                       sigma_level: float = 3.0) -> tuple[float, float, int]:
    """Robust local sky (per pixel) in an annulus around a source.

    The annulus runs from ``r_in_arcsec`` to ``r_out_arcsec`` about (ra, dec).
    Pixels within ``exclude_radius_arcsec`` of any position in
    ``exclude_centres_px`` (row, col) are dropped so a nearby source is not
    measured as sky; where two sources' annuli overlap this naturally removes
    the shared, contaminated region from both.  The surviving pixels are
    sigma-clipped on the high side (via :func:`estimate_background`) to reject
    faint residual sources.

    Returns ``(sky_per_pixel, sky_sigma, n_pix)``.  ``sky_per_pixel`` is
    ``np.nan`` when fewer than ``min_pix`` pixels survive, signalling the caller
    to skip the extra subtraction.
    """
    px = wcs.wcs_world2pix([[ra, dec]], 0)[0]     # [col, row]
    centre = (float(px[1]), float(px[0]))          # (row, col)
    sep = _separation_map(image.shape, centre, aspp)
    mask = (sep >= r_in_arcsec) & (sep <= r_out_arcsec) & np.isfinite(image)
    if coverage is not None:
        mask &= (coverage > 0)
    if exclude_centres_px and exclude_radius_arcsec > 0:
        for rr, cc in exclude_centres_px:
            other = _separation_map(image.shape, (float(rr), float(cc)), aspp)
            mask &= (other > exclude_radius_arcsec)
    n_pix = int(np.count_nonzero(mask))
    if n_pix < int(min_pix):
        return np.nan, np.nan, n_pix
    rms, median = estimate_background(image, mask=mask, sigma_level=sigma_level)
    return float(median), float(rms), n_pix


def pacs_high_coverage(coverage: np.ndarray) -> np.ndarray:
    """IDL pacshighcoverage.pro mask for PACS maps."""
    ny, nx = coverage.shape
    cy, cx = ny // 2, nx // 2
    half = 10
    centre = coverage[max(cy - half, 0):min(cy + half + 1, ny),
                      max(cx - half, 0):min(cx + half + 1, nx)]
    opt = np.nanmean(centre)
    return (coverage > 0.9 * opt) & (coverage < 1.1 * opt)


def _symmetric_negative_sigma(values: np.ndarray) -> float:
    """Estimate sigma from negative pixels, matching mdisk_prepare's intent."""
    vals = values[np.isfinite(values)]
    neg = vals[vals < 0.0]
    if neg.size:
        vals = np.concatenate([neg, -neg])
    if vals.size < 2:
        return np.nan
    return float(np.nanstd(vals))


# Above these the high-coverage pixel distribution is treated as non-Gaussian
# (a source or a pedestal-dominated region skews it strongly positive): clean
# empty fields sit at |skew|~0, |kurtosis|~0, while a bright calibrator's
# high-coverage region reaches skew~9, kurtosis~90 -- a wide, unambiguous gap.
_GAUSS_SKEW_MAX = 1.0
_GAUSS_KURT_MAX = 1.0


def _robust_pixel_sigma(values: np.ndarray) -> float:
    """Noise scale from high-coverage pixels: Gaussianity-adaptive.

    Test the pixel distribution for Gaussianity; if it looks Gaussian (clean
    noise) use the plain standard deviation of *all* pixels (uses every sample,
    most precise); if it does not (a source, or the positive background pedestal
    of a JScanam map dominating a source-heavy high-coverage region) fall back to
    the spread of the below-median half about the median -- the source-free side.

    The old estimator (std of pixels below *zero*) assumed the sky sits at zero;
    JScanam maps carry a positive pedestal, so on a source-dominated region almost
    no pixels fell below zero and sigma swung ~500x between identical calibrator
    epochs (e_flux with it). This is stable for both zero-centred (HPF) and
    pedestal (JScanam) maps, and the two branches agree to a few percent on clean
    data so there is no discontinuity at the boundary.
    """
    vals = values[np.isfinite(values)]
    if vals.size < 8:
        return np.nan
    try:
        skew = abs(float(scipy.stats.skew(vals)))
        kurt = abs(float(scipy.stats.kurtosis(vals)))   # Fisher: 0 for Gaussian
    except Exception:                                    # noqa: BLE001
        skew = kurt = np.inf
    if skew < _GAUSS_SKEW_MAX and kurt < _GAUSS_KURT_MAX:
        return float(np.std(vals))
    return _symmetric_negative_sigma(vals - float(np.median(vals)))


def coverage_to_sigma(image: np.ndarray,
                      coverage: np.ndarray,
                      source_pix: tuple[float, float],
                      aspp: float,
                      cov_threshold: float = 0.6,
                      sep_threshold_arcsec: float = 15.0) -> np.ndarray:
    """Build per-pixel sigma map from coverage.

    Uses the RMS in sky regions (high coverage, away from source) and
    scales by sqrt(max_coverage / coverage), matching mdisk_prepare.pro.
    Pixels with zero or very low coverage get a large sigma value (excluded
    from the fit automatically).

    Parameters
    ----------
    image       : 2D image array (Jy/pixel)
    coverage    : 2D coverage array (scans per pixel)
    source_pix  : (row, col) of source position
    aspp        : arcsec per pixel
    """
    cov_max = np.nanmax(coverage)
    sep = _separation_map(image.shape, source_pix, aspp)
    sky_mask = (coverage > cov_threshold * cov_max) & (sep > sep_threshold_arcsec)

    rms, _ = estimate_background(image, sky_mask)
    if not np.isfinite(rms) or rms == 0:
        rms = np.nanstd(image)

    with np.errstate(divide='ignore', invalid='ignore'):
        sigma = rms * np.sqrt(np.where(coverage > 0, cov_max / coverage, np.inf))

    # Exclude zero-coverage and NaN pixels
    sigma[coverage <= 0] = 1e10
    sigma[~np.isfinite(image)] = 1e10
    sigma[~np.isfinite(sigma)] = 1e10
    return sigma.astype(float)


def coverage_to_sigma_idl(image_full: np.ndarray,
                          coverage_full: np.ndarray,
                          coverage_crop: np.ndarray) -> np.ndarray:
    """Build the PACS error crop the way mdisk_prepare.pro does.

    The noise scale is estimated from full-map high-coverage pixels, using the
    lower (negative) half of the pixel distribution about its median. The cropped
    uncertainty map is then proportional to 1/sqrt(coverage), normalised by the
    mean high-coverage uncertainty.

    NB: uses the median-recentred ``_robust_pixel_sigma`` rather than a plain
    negative-about-zero estimate; JScanam maps carry a positive background
    pedestal that makes the about-zero version unstable on source-dominated
    high-coverage regions (see _robust_pixel_sigma).
    """
    ok = pacs_high_coverage(coverage_full)
    sigma = _robust_pixel_sigma(image_full[ok])
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = _robust_pixel_sigma(image_full)
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.nanstd(image_full))
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = 1e-10

    with np.errstate(divide='ignore', invalid='ignore'):
        hcerr = np.nanmean(1.0 / np.sqrt(coverage_full[ok]))
        if not np.isfinite(hcerr) or hcerr <= 0:
            hcerr = np.nanmean(1.0 / np.sqrt(coverage_full[coverage_full > 0]))
        if not np.isfinite(hcerr) or hcerr <= 0:
            hcerr = 1.0
        err = 1.0 / np.sqrt(coverage_crop) * sigma / hcerr

    err[coverage_crop <= 0] = 1e5
    err[~np.isfinite(err)] = 1e5
    return err.astype(float)


# ---------------------------------------------------------------------------
# FITS loading
# ---------------------------------------------------------------------------

def load_herschel_image(path: str | Path,
                        target_radec: tuple[float, float] | None = None,
                        search_arcsec: float = 8.0,
                        crop_half: int | None = None) -> dict:
    """Load a PACS FITS image and return a dict with image data and metadata.

    Parameters
    ----------
    path          : path to .fits or .fits.gz file
    target_radec  : (ra, dec) in degrees; used to locate source
    search_arcsec : search radius around expected position (arcsec)
    crop_half     : half-size of square cutout (pixels); if None, use wavelength default

    Returns
    -------
    dict with keys: image, error, coverage, header, wcs, wav, aspp, posangle,
                    level, obsid, object, crop_centre (original pixel coords of
                    crop centre in the full image)
    """
    path = Path(path)
    with fits.open(path) as hdul:
        ph = hdul['PRIMARY'].header
        ih = hdul['image'].header
        image = hdul['image'].data.copy().astype(float)
        coverage = hdul['coverage'].data.copy().astype(float)

    wav    = int(float(ph.get('WAVELNTH', 0)))
    aspp   = float(ih['CDELT2']) * 3600.0       # arcsec/pixel
    angle  = float(ph.get('POSANGLE', 0.0))
    level  = int(ph.get('LEVEL', 0))
    obj    = str(ph.get('OBJECT', '')).strip()

    # ObsID — keyword differs between processing levels
    obsid = str(ph.get('OBSID001', ph.get('OBS_ID', '')))

    wcs = WCS(ih)

    # Replace NaN image pixels with 0
    image[~np.isfinite(image)] = 0.0
    coverage[~np.isfinite(coverage)] = 0.0

    # Locate the source: center crop on WCS position of target_radec so all
    # wavelengths share the same sky anchor point (fixes multi-source fitting
    # where 100/160um crops were centered at different sky positions).
    ny, nx = image.shape
    if target_radec is not None:
        ra, dec = target_radec
        px = wcs.wcs_world2pix([[ra, dec]], 0)[0]  # [x, y] = [col, row]
        target_rc = np.array([px[1], px[0]])        # (row, col)
    else:
        target_rc = np.array([ny / 2.0, nx / 2.0])

    if crop_half is None:
        crop_half = DEFAULT_CROP_HALF.get(wav, 16)

    # Crop image and coverage centred on the target WCS position
    ri, ci = int(round(target_rc[0])), int(round(target_rc[1]))
    r0, r1 = ri - crop_half, ri + crop_half + 1
    c0, c1 = ci - crop_half, ci + crop_half + 1

    # Ensure crop is within image bounds
    r0_c, r1_c = max(r0, 0), min(r1, ny)
    c0_c, c1_c = max(c0, 0), min(c1, nx)
    if r1_c - r0_c != 2 * crop_half + 1 or c1_c - c0_c != 2 * crop_half + 1:
        raise ValueError(
            f'Source at ({ri}, {ci}) too close to image edge for crop_half={crop_half}')

    image_crop    = image[r0_c:r1_c, c0_c:c1_c]
    coverage_crop = coverage[r0_c:r1_c, c0_c:c1_c]

    # Find brightest pixel within the crop (used only for noise estimation in
    # coverage_to_sigma — the crop itself is always centred on target_radec).
    search_px = search_arcsec / aspp
    crop_cy = (image_crop.shape[0] - 1) / 2.0
    crop_cx = (image_crop.shape[1] - 1) / 2.0
    r_c, c_c = np.indices(image_crop.shape)
    dist_crop = np.sqrt((r_c - crop_cy) ** 2 + (c_c - crop_cx) ** 2)
    masked = np.where(dist_crop <= search_px, image_crop, -np.inf)
    source_pix_crop = np.array(np.unravel_index(np.argmax(masked), image_crop.shape), dtype=float)
    source_in_crop = source_pix_crop

    # WCS for crop (update CRPIX)
    crop_header = ih.copy()
    crop_header['CRPIX1'] = ih['CRPIX1'] - c0_c
    crop_header['CRPIX2'] = ih['CRPIX2'] - r0_c
    crop_wcs = WCS(crop_header)

    # Build sigma maps with the same full-map coverage scaling as the IDL code.
    sigma = coverage_to_sigma_idl(image, coverage, coverage_crop)
    full_sigma = coverage_to_sigma_idl(image, coverage, coverage)

    return {
        'image': image_crop,
        'error': sigma,
        'coverage': coverage_crop,
        'full_image': image,
        'full_error': full_sigma,
        'full_coverage': coverage,
        'full_wcs': wcs,
        'header': ih,
        'wcs': crop_wcs,
        'wav': wav,
        'aspp': aspp,
        'posangle': angle,
        'level': level,
        'obsid': obsid,
        'object': obj,
        'source_pix': source_in_crop,
        'crop_origin': np.array([r0_c, c0_c]),
        'path': str(path),
    }


def select_psf(wav: int, psf_dir: Path | None = None,
               beam_set: str | None = None) -> Path:
    """Find the PSF/beam calibration file for a given wavelength.

    All beams live in the repo (``data/beams``, i.e. BEAM_DIR). For PACS,
    beam_set picks the reduction the beam was built from: 'jsmap' (JScanam,
    default), 'hpf' (high-pass-filtered), or 'uni' (Unimap) --- all produced by
    build_beams.py. Defaults to DEFAULT_BEAM_SET. SPIRE always uses the empirical
    models regardless of beam_set. ``psf_dir`` overrides the directory searched.
    """
    wav = int(wav)
    if beam_set is None:
        beam_set = DEFAULT_BEAM_SET
    root = psf_dir or BEAM_DIR

    # SPIRE: only the empirical models exist; ignore the PACS beam set.
    spire = {
        250: 'empirical_spire_beam_model_psw_*.fits',
        350: 'empirical_spire_beam_model_pmw_*.fits',
        500: 'empirical_spire_beam_model_plw_*.fits',
    }
    if wav in spire:
        matches = sorted(root.glob(spire[wav]))
        if not matches:
            raise FileNotFoundError(f'No SPIRE beam for {wav}um in {root}')
        return matches[0]

    if wav not in (70, 100, 160):
        raise ValueError(f'No PSF pattern for wavelength {wav}')

    if beam_set in ('jsmap', 'hpf', 'uni'):
        p = root / f'{beam_set}_beam_{wav}.fits'
        if not p.exists():
            raise FileNotFoundError(
                f'No {beam_set} beam for {wav}um at {p}; '
                f'run build_beams.py --product {beam_set}')
        return p
    raise ValueError(
        f"beam_set must be 'jsmap', 'hpf' or 'uni', got {beam_set!r}")


def _fit_psf_peak_center(psf: np.ndarray) -> tuple[float, float]:
    """Fit the subpixel PSF peak position, matching IDL's mpfit2dpeak use."""
    y_peak, x_peak = np.unravel_index(np.nanargmax(psf), psf.shape)
    yy, xx = np.indices(psf.shape, dtype=float)
    z = psf.ravel()
    x = xx.ravel()
    y = yy.ravel()

    finite = np.isfinite(z)
    if finite.sum() < 8:
        return float(y_peak), float(x_peak)

    z = z[finite]
    x = x[finite]
    y = y[finite]

    def model(p: np.ndarray) -> np.ndarray:
        offset, amp, sig_x, sig_y, x0, y0, theta = p
        sig_x = max(abs(sig_x), 1e-6)
        sig_y = max(abs(sig_y), 1e-6)
        xp = x - x0
        yp = y - y0
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        ellip_r2 = ((xp * cos_t / sig_x - yp * sin_t / sig_x) ** 2
                    + (xp * sin_t / sig_y + yp * cos_t / sig_y) ** 2)
        return offset + amp * np.exp(-0.5 * ellip_r2)

    def residuals(p: np.ndarray) -> np.ndarray:
        return model(p) - z

    p0 = np.array([0.0, 1.0, 3.0, 3.0, float(x_peak), float(y_peak), 0.0])
    lower = np.array([-np.inf, 0.0, 0.1, 0.1,
                      x_peak - 3.0, y_peak - 3.0, -np.pi])
    upper = np.array([np.inf, np.inf, 20.0, 20.0,
                      x_peak + 3.0, y_peak + 3.0, np.pi])
    try:
        fit = least_squares(residuals, p0, bounds=(lower, upper), max_nfev=5000)
    except Exception:
        return float(y_peak), float(x_peak)

    if not fit.success or not np.all(np.isfinite(fit.x[4:6])):
        return float(y_peak), float(x_peak)
    return float(fit.x[5]), float(fit.x[4])


@lru_cache(maxsize=32)
def _load_centered_psf_crop(path_str: str,
                            crop_half: int) -> tuple[np.ndarray, float, float]:
    """Load, crop, and subpixel-centre a calibration PSF stamp."""
    path = Path(path_str)
    with fits.open(path) as hdul:
        psf_img = hdul['image'].data.copy().astype(float)
        psf_hdr = hdul['image'].header
        psf_angle = float(hdul['PRIMARY'].header.get('POSANGLE', 0.0))
        psf_aspp = abs(float(psf_hdr.get('CDELT2', 0.0))) * 3600.0

    psf_img[~np.isfinite(psf_img)] = 0.0

    peak_idx = np.unravel_index(np.argmax(psf_img), psf_img.shape)
    ri, ci = int(peak_idx[0]), int(peak_idx[1])

    ny, nx = psf_img.shape
    r0, r1 = ri - crop_half, ri + crop_half + 1
    c0, c1 = ci - crop_half, ci + crop_half + 1

    if r0 < 0 or r1 > ny or c0 < 0 or c1 > nx:
        pad = crop_half + 1
        psf_img = np.pad(psf_img, pad)
        ri += pad
        ci += pad
        r0, r1 = ri - crop_half, ri + crop_half + 1
        c0, c1 = ci - crop_half, ci + crop_half + 1

    psf_crop = psf_img[r0:r1, c0:c1].copy()
    peak_y, peak_x = _fit_psf_peak_center(psf_crop)
    centre_y = (psf_crop.shape[0] - 1) / 2.0
    centre_x = (psf_crop.shape[1] - 1) / 2.0
    psf_crop = scipy.ndimage.shift(
        psf_crop,
        [centre_y - peak_y, centre_x - peak_x],
        order=3,
        mode='constant',
        cval=0.0,
    )

    return psf_crop, psf_angle, psf_aspp


def _crop_psf_like_idl(image: np.ndarray, size: int) -> np.ndarray:
    """Crop around the array centre using cropimage.pro's default convention."""
    size = int(round(size))
    if size % 2 == 0:
        size += 1
    half = (size - 1) // 2
    cy = int(np.floor(image.shape[0] / 2.0))
    cx = int(np.floor(image.shape[1] / 2.0))
    padded = np.pad(image, half, mode='constant', constant_values=np.nan)
    cy += half
    cx += half
    return padded[cy - half:cy + half + 1, cx - half:cx + half + 1].copy()


@lru_cache(maxsize=32)
def _load_idl_psf_crop(path_str: str,
                       crop_half: int) -> tuple[np.ndarray, float, float, float, float]:
    """Load and crop a calibration PSF the way mdisk_prepare.pro does."""
    path = Path(path_str)
    with fits.open(path) as hdul:
        psf_img = hdul['image'].data.copy().astype(float)
        psf_hdr = hdul['image'].header
        psf_angle = float(hdul['PRIMARY'].header.get('POSANGLE', 0.0))
        psf_aspp = abs(float(psf_hdr.get('CDELT2', 0.0))) * 3600.0

    psf_img[~np.isfinite(psf_img)] = 0.0

    crop_size = min(2 * int(crop_half) + 1, 40)
    psf_crop = _crop_psf_like_idl(psf_img, crop_size)
    psf_crop = np.nan_to_num(psf_crop, nan=0.0)
    peak_y, peak_x = _fit_psf_peak_center(psf_crop)

    return psf_crop, peak_y, peak_x, psf_angle, psf_aspp


@lru_cache(maxsize=32)
def _load_clean_psf_crop(path_str: str,
                         crop_half: int) -> tuple[np.ndarray, float, float]:
    """Load a larger centred PSF stamp for rotate-then-crop extraction.

    The IDL-equivalent path deliberately crops before rotation, which reproduces
    low-level edge artifacts in the validation products.  For production use,
    keep a larger work stamp so those interpolation boundary pixels stay outside
    the final fitting cutout.
    """
    path = Path(path_str)
    with fits.open(path) as hdul:
        psf_img = hdul['image'].data.copy().astype(float)
        psf_hdr = hdul['image'].header
        psf_angle = float(hdul['PRIMARY'].header.get('POSANGLE', 0.0))
        psf_aspp = abs(float(psf_hdr.get('CDELT2', 0.0))) * 3600.0

    psf_img[~np.isfinite(psf_img)] = 0.0

    peak_idx = np.unravel_index(np.argmax(psf_img), psf_img.shape)
    ri, ci = int(peak_idx[0]), int(peak_idx[1])

    final_half = int(crop_half)
    work_half = int(np.ceil(np.sqrt(2.0) * (final_half + 2))) + 4
    work_half = max(work_half, final_half)

    pad = work_half + 2
    psf_img = np.pad(psf_img, pad, mode='constant', constant_values=0.0)
    ri += pad
    ci += pad
    psf_crop = psf_img[
        ri - work_half:ri + work_half + 1,
        ci - work_half:ci + work_half + 1,
    ].copy()

    peak_y, peak_x = _fit_psf_peak_center(psf_crop)
    centre_y = (psf_crop.shape[0] - 1) / 2.0
    centre_x = (psf_crop.shape[1] - 1) / 2.0
    psf_crop = scipy.ndimage.shift(
        psf_crop,
        [centre_y - peak_y, centre_x - peak_x],
        order=3,
        mode='constant',
        cval=0.0,
    )

    return psf_crop, psf_angle, psf_aspp


def _central_psf_crop(image: np.ndarray, crop_half: int) -> np.ndarray:
    """Return a centred odd-size crop, padding with zeros if needed."""
    crop_half = int(crop_half)
    cy = int((image.shape[0] - 1) // 2)
    cx = int((image.shape[1] - 1) // 2)
    r0, r1 = cy - crop_half, cy + crop_half + 1
    c0, c1 = cx - crop_half, cx + crop_half + 1
    if r0 < 0 or c0 < 0 or r1 > image.shape[0] or c1 > image.shape[1]:
        pad = crop_half + 1
        image = np.pad(image, pad, mode='constant', constant_values=0.0)
        cy += pad
        cx += pad
        r0, r1 = cy - crop_half, cy + crop_half + 1
        c0, c1 = cx - crop_half, cx + crop_half + 1
    return image[r0:r1, c0:c1].copy()


def load_psf(path: str | Path,
             posangle: float,
             crop_half: int,
             img_aspp: float | None = None,
             method: str = 'idl') -> np.ndarray:
    """Load a PSF calibration FITS, rotate to match image orientation, normalise.

    If the PSF pixel scale differs from the science image (img_aspp), the PSF
    is resampled to match — matching the IDL rescaling in mdisk_prepare.pro.

    Parameters
    ----------
    path      : PSF FITS file path
    posangle  : image position angle (degrees); PSF is rotated to match
    crop_half : half-size of output PSF square; output is (2*crop_half+1)^2
    img_aspp  : image pixel scale in arcsec/pixel; if given and different from
                the PSF scale, the PSF is zoomed to match.
    method    : 'idl' follows mdisk_prepare.pro's crop/ROT sequence.
                'clean' rotates a larger centred stamp before the final crop,
                avoiding rotation-edge artifacts in the fitted cutout.
                'current' keeps the previous Python centre-shift path.

    Returns
    -------
    Normalised PSF array, shape (2*crop_half+1, 2*crop_half+1).
    """
    if method not in {'idl', 'clean', 'current'}:
        raise ValueError("method must be 'idl', 'clean', or 'current'")

    if method == 'current':
        psf_crop, psf_angle, psf_aspp = _load_centered_psf_crop(
            str(Path(path)), int(crop_half))
        psf_crop = psf_crop.copy()

        # Rotate PSF to match science image orientation (angle_diff = PSF - image angle).
        # scipy rotates around the array centre; the fitted PSF peak has been moved
        # there explicitly above.
        angle_diff = psf_angle - posangle
        if not np.isclose(angle_diff % 360, 0, atol=0.01):
            psf_crop = scipy.ndimage.rotate(psf_crop, angle_diff, reshape=False,
                                            order=3, mode='constant', cval=0.0)
    elif method == 'clean':
        psf_crop, psf_angle, psf_aspp = _load_clean_psf_crop(
            str(Path(path)), int(crop_half))
        psf_crop = psf_crop.copy()

        angle_diff = psf_angle - posangle
        if not np.isclose(angle_diff % 360, 0, atol=0.01):
            psf_crop = scipy.ndimage.rotate(psf_crop, angle_diff, reshape=False,
                                            order=3, mode='constant', cval=0.0)
        psf_crop = _central_psf_crop(psf_crop, int(crop_half))
    else:
        psf_crop, peak_y, peak_x, psf_angle, psf_aspp = _load_idl_psf_crop(
            str(Path(path)), int(crop_half))
        psf_crop = psf_crop.copy()

        # IDL mdisk_prepare.pro uses ROT(psfcr, psfpa-impa, 1, parpsf[4],
        # parpsf[5], CUBIC=-0.5), i.e. crop first, then rotate/centre in one
        # interpolation.  This matters most in the low-level edge pixels.
        angle_diff = psf_angle - posangle
        if not np.isclose(angle_diff % 360, 0, atol=0.01):
            psf_crop = _idl_cubic_convolution_transform(
                psf_crop,
                psf_crop.shape,
                (peak_y, peak_x),
                magnification=1.0,
                angle_deg=angle_diff,
                boundary='nearest',
            )

    # Rescale PSF to image pixel scale if they differ.
    # zoom_factor < 1 shrinks the PSF (PSF has finer pixels → needs to be
    # sampled at coarser image scale).
    if img_aspp is not None and psf_aspp > 0:
        zoom_factor = psf_aspp / img_aspp   # < 1 if PSF is finer than image
        if not np.isclose(zoom_factor, 1.0, rtol=0.01):
            psf_crop = scipy.ndimage.zoom(psf_crop, zoom_factor, order=3)
            psf_crop = np.maximum(psf_crop, 0.0)   # remove zoom interpolation artefacts
            # Keep the requested output size after resampling.
            peak_idx = np.unravel_index(np.argmax(psf_crop), psf_crop.shape)
            ri, ci = int(peak_idx[0]), int(peak_idx[1])
            ny, nx = psf_crop.shape
            r0, r1 = ri - crop_half, ri + crop_half + 1
            c0, c1 = ci - crop_half, ci + crop_half + 1
            if r0 < 0 or r1 > ny or c0 < 0 or c1 > nx:
                pad = crop_half + 1
                psf_crop = np.pad(psf_crop, pad)
                ri += pad
                ci += pad
                r0, r1 = ri - crop_half, ri + crop_half + 1
                c0, c1 = ci - crop_half, ci + crop_half + 1
            psf_crop = psf_crop[r0:r1, c0:c1].copy()

    total = float(np.nansum(psf_crop))
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f'PSF has non-positive sum after extraction: {path}')
    psf_crop /= total
    return psf_crop


# ---------------------------------------------------------------------------
# PSF fitting (translates mpfitpsf_func.pro + mdisk_fitpsf.pro)
# ---------------------------------------------------------------------------

# Instrumental astrometric offsets between PACS channels (arcsec, x then y).
# Applied as fixed corrections when building multi-wavelength models; these are
# instrument-level properties, not free parameters per observation.
# Key: (reference_wav, target_wav).  Update once calibrated from survey data.
# IDL used cx=[0.13, 0.25] pixels at 160μm (≈0.21/0.40"), but we start at 0.
WAV_OFFSETS_ARCSEC: dict[tuple[int, int], tuple[float, float]] = {
    (70,  160): (0.0, 0.0),
    (100, 160): (0.0, 0.0),
    (70,  100): (0.0, 0.0),
    (100,  70): (0.0, 0.0),
    (160, 100): (0.0, 0.0),
    (160,  70): (0.0, 0.0),
}


def _center_psf_to_shape(psf: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Pad or crop a PSF so it is centred in an image-sized array."""
    out = np.zeros(image_shape, dtype=float)
    py, px = psf.shape
    iy, ix = image_shape

    copy_y = min(py, iy)
    copy_x = min(px, ix)
    psf_y0 = max((py - copy_y) // 2, 0)
    psf_x0 = max((px - copy_x) // 2, 0)
    out_y0 = max((iy - copy_y) // 2, 0)
    out_x0 = max((ix - copy_x) // 2, 0)

    out[out_y0:out_y0 + copy_y, out_x0:out_x0 + copy_x] = (
        psf[psf_y0:psf_y0 + copy_y, psf_x0:psf_x0 + copy_x]
    )
    return out


def _idl_rot_like_transform(image: np.ndarray,
                            output_shape: tuple[int, int],
                            center_yx: tuple[float, float],
                            magnification: float = 1.0) -> np.ndarray:
    """Emulate the zero-rotation use of IDL ROT used by mpfitpsf_func.pro.

    IDL ROT with supplied X0/Y0 maps that input coordinate to the centre of
    the output image.  mpfitpsf_func.pro uses this twice: first to magnify the
    PSF around its maximum, then to place that high-resolution PSF at a source
    position before FREBIN /TOTAL.
    """
    magnification = float(magnification)
    if magnification <= 0:
        raise ValueError('magnification must be positive')

    out_center = np.array([(output_shape[0] - 1) / 2.0,
                           (output_shape[1] - 1) / 2.0])
    center = np.array(center_yx, dtype=float)
    matrix = np.eye(2) / magnification
    offset = center - matrix @ out_center

    return scipy.ndimage.affine_transform(
        np.nan_to_num(image, copy=False),
        matrix,
        offset=offset,
        output_shape=output_shape,
        order=3,
        mode='constant',
        cval=0.0,
    )


def _keys_cubic_kernel(t: np.ndarray, a: float = -0.5) -> np.ndarray:
    """Keys cubic-convolution interpolation kernel used by IDL CUBIC=-0.5."""
    at = np.abs(t)
    weights = np.zeros_like(at, dtype=float)
    inner = at < 1.0
    outer = (at >= 1.0) & (at < 2.0)
    weights[inner] = ((a + 2.0) * at[inner] ** 3
                      - (a + 3.0) * at[inner] ** 2
                      + 1.0)
    weights[outer] = (a * at[outer] ** 3
                      - 5.0 * a * at[outer] ** 2
                      + 8.0 * a * at[outer]
                      - 4.0 * a)
    return weights


def _keys_cubic_interpolate2d(image: np.ndarray,
                              y: np.ndarray,
                              x: np.ndarray,
                              a: float = -0.5,
                              boundary: str = 'constant') -> np.ndarray:
    """Evaluate a 2-D image at floating-point coordinates with Keys cubic."""
    if boundary not in {'constant', 'nearest'}:
        raise ValueError("boundary must be 'constant' or 'nearest'")
    image = np.nan_to_num(np.asarray(image, dtype=float), copy=False)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    out = np.zeros(y.shape, dtype=float)
    ny, nx = image.shape

    for dy in (-1, 0, 1, 2):
        iy = y0 + dy
        wy = _keys_cubic_kernel(y - iy, a=a)
        if boundary == 'constant':
            good_y = (iy >= 0) & (iy < ny)
            if not np.any(good_y):
                continue
            iy_clip = np.clip(iy, 0, ny - 1)
        else:
            good_y = np.ones(y.shape, dtype=bool)
            iy_clip = np.clip(iy, 0, ny - 1)

        for dx in (-1, 0, 1, 2):
            ix = x0 + dx
            if boundary == 'constant':
                good = good_y & (ix >= 0) & (ix < nx)
                ix_clip = np.clip(ix, 0, nx - 1)
            else:
                good = good_y
                ix_clip = np.clip(ix, 0, nx - 1)
            if not np.any(good):
                continue
            wx = _keys_cubic_kernel(x - ix, a=a)
            out[good] += image[iy_clip[good], ix_clip[good]] * wy[good] * wx[good]

    return out


def _idl_cubic_convolution_transform(image: np.ndarray,
                                     output_shape: tuple[int, int],
                                     center_yx: tuple[float, float],
                                     magnification: float = 1.0,
                                     a: float = -0.5,
                                     angle_deg: float = 0.0,
                                     boundary: str = 'constant') -> np.ndarray:
    """IDL ROT-like transform with CUBIC=-0.5 interpolation."""
    magnification = float(magnification)
    if magnification <= 0:
        raise ValueError('magnification must be positive')

    out_center = np.array([(output_shape[0] - 1) / 2.0,
                           (output_shape[1] - 1) / 2.0])
    yy, xx = np.indices(output_shape, dtype=float)
    dy = (yy - out_center[0]) / magnification
    dx = (xx - out_center[1]) / magnification
    theta = np.deg2rad(-float(angle_deg))
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    y = float(center_yx[0]) + (-sin_t * dx + cos_t * dy)
    x = float(center_yx[1]) + ( cos_t * dx + sin_t * dy)
    return _keys_cubic_interpolate2d(image, y, x, a=a, boundary=boundary)


def _prepare_oversampled_psf_idl(psf: np.ndarray,
                                 image_shape: tuple[int, int],
                                 oversample: int = 5,
                                 psf_aspp: float | None = None,
                                 img_aspp: float | None = None
                                 ) -> tuple[np.ndarray, int]:
    """Prepare the high-resolution PSF using the IDL mpfitpsf_func sequence.

    (The removed first-attempt Python builder zoomed the PSF stamp directly,
    then centred that result.)  IDL instead first pads the native PSF into the
    high-resolution model frame, then magnifies the padded frame around the PSF
    maximum.  That order changes the sampled PSF core by a few percent, which is
    enough to bias fitted fluxes.
    """
    oversample = max(int(oversample), 1)
    if oversample == 1:
        psf_model = _center_psf_to_shape(psf, image_shape)
        total = psf_model.sum()
        if total != 0:
            psf_model = psf_model / total
        return psf_model, oversample

    high_shape = (image_shape[0] * oversample, image_shape[1] * oversample)
    psf_high = _center_psf_to_shape(psf, high_shape)

    if np.any(np.isfinite(psf_high)):
        peak_yx = np.unravel_index(np.nanargmax(psf_high), psf_high.shape)
    else:
        peak_yx = ((high_shape[0] - 1) / 2.0, (high_shape[1] - 1) / 2.0)

    if psf_aspp is not None and img_aspp is not None and img_aspp > 0:
        magnification = float(psf_aspp) / (float(img_aspp) / oversample)
    else:
        magnification = float(oversample)

    # IDL uses ROT(..., CUBIC=-0.5) for this magnification.  scipy's cubic
    # spline interpolation is measurably different in the PSF core, so use a
    # direct Keys cubic-convolution implementation here.  Source placement below
    # still uses scipy for speed; the one-time PSF magnification dominates the
    # previous flux-scale mismatch.
    psf_high = _idl_cubic_convolution_transform(
        psf_high,
        high_shape,
        (float(peak_yx[0]), float(peak_yx[1])),
        magnification=magnification,
    )
    total = psf_high.sum()
    if total != 0:
        psf_high = psf_high / total
    return psf_high, oversample


def _shift_prepared_psf_idl(prepared_psf: tuple[np.ndarray, int],
                            image_shape: tuple[int, int],
                            xs: float,
                            ys: float) -> np.ndarray:
    """Place a prepared high-resolution PSF using IDL ROT centre semantics."""
    psf_model, oversample = prepared_psf
    if oversample == 1:
        return scipy.ndimage.shift(
            psf_model,
            [ys, xs],
            order=3,
            mode='constant',
            cval=0.0,
        )

    ny, nx = image_shape
    high_shape = (ny * oversample, nx * oversample)
    map_center_yx = (ny * oversample / 2.0 - 0.5,
                     nx * oversample / 2.0 - 0.5)
    input_center_yx = (map_center_yx[0] - ys * oversample,
                       map_center_yx[1] - xs * oversample)
    shifted = _idl_rot_like_transform(
        psf_model,
        high_shape,
        input_center_yx,
        magnification=1.0,
    )
    return shifted.reshape(ny, oversample, nx, oversample).sum(axis=(1, 3))


# ---------------------------------------------------------------------------
# Simultaneous multi-wavelength PSF fitting
# ---------------------------------------------------------------------------

def _build_models_multi_idl(p: np.ndarray,
                            psfs: list[np.ndarray],
                            image_shapes: list[tuple[int, int]],
                            aspp_list: list[float],
                            n_wav: int,
                            n_src: int,
                            fixed_offsets_arcsec: list[tuple[float, float]],
                            dbltie: list[bool],
                            wav_offsets: list[tuple[float, float]] | None = None,
                            image_center_offsets_arcsec: list[tuple[float, float]] | None = None,
                            prepared_psfs: list[tuple[np.ndarray, int]] | None = None,
                            oversample: int = 5,
                            ) -> list[np.ndarray]:
    """Build simultaneous-fit model images with the IDL-style PSF sampler."""
    fluxes = p[:n_wav * n_src].reshape(n_src, n_wav)
    pos_start = n_wav * n_src
    xs_0 = p[pos_start]
    ys_0 = p[pos_start + 1]
    extra_idx = pos_start + 2

    src_pos_arcsec = [(xs_0, ys_0)]
    for i in range(1, n_src):
        if dbltie[i]:
            dx, dy = fixed_offsets_arcsec[i]
            src_pos_arcsec.append((xs_0 + dx, ys_0 + dy))
        else:
            src_pos_arcsec.append((p[extra_idx], p[extra_idx + 1]))
            extra_idx += 2

    if wav_offsets is None:
        wav_offsets = [(0.0, 0.0)] * n_wav
    if image_center_offsets_arcsec is None:
        image_center_offsets_arcsec = [(0.0, 0.0)] * n_wav

    if prepared_psfs is None:
        prepared_psfs = [
            _prepare_oversampled_psf_idl(psf, shape, oversample)
            for psf, shape in zip(psfs, image_shapes)
        ]

    models = []
    for w, (shape, aspp) in enumerate(zip(image_shapes, aspp_list)):
        model = np.zeros(shape)
        dxs_w, dys_w = wav_offsets[w]
        cxoff_w, cyoff_w = image_center_offsets_arcsec[w]
        for s, (xs_as, ys_as) in enumerate(src_pos_arcsec):
            xs_px = (xs_as - cxoff_w + dxs_w) / aspp
            ys_px = (ys_as - cyoff_w + dys_w) / aspp
            shifted = _shift_prepared_psf_idl(prepared_psfs[w], shape, xs_px, ys_px)
            model += fluxes[s, w] * shifted
        models.append(model)
    return models


# Named PSF-sampling model builders. Each maps a name to
# (prepare_oversampled_psf_fn, shift_prepared_psf_fn, build_models_multi_fn).
# 'default' is the IDL-derived sampler (the only builder; the earlier Python
# zoom/shift path was a failed first attempt and was removed). To add another
# sampler, register its three functions here under a new name.
_MODEL_BUILDERS = {
    'default': (_prepare_oversampled_psf_idl, _shift_prepared_psf_idl,
                _build_models_multi_idl),
}
DEFAULT_MODEL_BUILDER = 'default'
# Legacy names for the same builder, kept so old fitstate pickles / stored fit
# dicts (which recorded 'idl') still resolve. Genuinely unknown names still fail.
_LEGACY_BUILDER_ALIASES = {'idl': 'default'}


def _resolve_model_builder(name: str):
    """(prepare_fn, shift_fn, build_models_fn) for a named builder, else raise."""
    name = _LEGACY_BUILDER_ALIASES.get(name, name)
    try:
        return _MODEL_BUILDERS[name]
    except KeyError:
        raise ValueError(
            f"unknown model_builder {name!r}; known: {sorted(_MODEL_BUILDERS)}"
        ) from None


_XN_SUFFIX_RE = re.compile(r'.+X\d+')


def is_xn_source_name(name: object) -> bool:
    """Return True for manually added background-source names like TargetX1.

    Convention: the primary name followed by a literal 'X' and an integer
    suffix (X1, X2, ... including multi-digit X10+).  A non-empty base name is
    required, so a bare 'X1' is not treated as an extra.  Note the base often
    ends in a digit (e.g. HD10939X1), so no "digit before X" guard is applied.
    """
    text = '' if name is None else str(name).strip()
    return _XN_SUFFIX_RE.fullmatch(text) is not None


def build_source_model_components(fit: dict,
                                  psfs: list[np.ndarray],
                                  image_shapes: list[tuple[int, int]],
                                  aspp_list: list[float],
                                  wav_list: list[int] | None = None,
                                  image_center_offsets_arcsec: (
                                      list[tuple[float, float]] | None) = None,
                                  model_builder: str | None = None,
                                  oversample: int = 5
                                  ) -> list[list[np.ndarray]]:
    """Build per-source model components in the same sampler as fit_psf_multi.

    Returns components[wav_index][source_index].  The sum over source_index
    matches fit['models'][wav_index] aside from numerical roundoff.
    """
    sources = fit.get('sources', [])
    n_wav = len(psfs)
    if model_builder is None:
        model_builder = fit.get('model_builder', DEFAULT_MODEL_BUILDER)
    prepare_psf, shift_psf, _ = _resolve_model_builder(model_builder)
    if image_center_offsets_arcsec is None:
        image_center_offsets_arcsec = [(0.0, 0.0)] * n_wav

    ref_wav = wav_list[0] if wav_list else None
    wav_offsets: list[tuple[float, float]] = []
    for w in range(n_wav):
        target_wav = wav_list[w] if wav_list else None
        if w == 0 or ref_wav is None or target_wav is None:
            wav_offsets.append((0.0, 0.0))
        else:
            wav_offsets.append(
                WAV_OFFSETS_ARCSEC.get((ref_wav, target_wav), (0.0, 0.0)))

    prepared_psfs = [
        prepare_psf(psf, shape, oversample)
        for psf, shape in zip(psfs, image_shapes)
    ]

    components_by_wav = []
    for w, (shape, aspp) in enumerate(zip(image_shapes, aspp_list)):
        dxs_w, dys_w = wav_offsets[w]
        cxoff_w, cyoff_w = image_center_offsets_arcsec[w]
        wav_components = []
        for src in sources:
            xs_px = (float(src['xs_arcsec']) - cxoff_w + dxs_w) / aspp
            ys_px = (float(src['ys_arcsec']) - cyoff_w + dys_w) / aspp
            shifted = shift_psf(prepared_psfs[w], shape, xs_px, ys_px)
            flux = float(src.get('fluxes', [0.0] * n_wav)[w])
            wav_components.append(flux * shifted)
        components_by_wav.append(wav_components)
    return components_by_wav


def fit_psf_multi(images: list[np.ndarray],
                  errors: list[np.ndarray],
                  psfs: list[np.ndarray],
                  aspp_list: list[float],
                  sources: list[dict],
                  pos_limit_arcsec: float = POS_LIMIT_ARCSEC,
                  wav_list: list[int] | None = None,
                  image_center_offsets_arcsec: list[tuple[float, float]] | None = None,
                  model_builder: str = DEFAULT_MODEL_BUILDER,
                  fit_background: bool = False,
                  fit_annulus_r_out: list[float] | None = None) -> dict:
    """Fit PSFs simultaneously to multiple wavelength images.

    Translates mdisk_fitpsf.pro with imtie=1.  All wavelengths share the same
    sky position for each source; fluxes are independent per wavelength.

    DC background: by default fixed at 0 (matching IDL
    parinfo[0:nwavs-1].fixed=1) — the image is expected to be pre-subtracted.
    With ``fit_background=True`` a per-wavelength DC offset is instead solved as
    a free parameter and the fit region is restricted to a disk of radius
    ``fit_annulus_r_out[w]`` (arcsec) around the sources, so the sky is
    determined by the local annular pixels (source-free region out to r_out)
    rather than by a crop-median that depends on crop size. The normalised PSF
    is ~0 beyond its core, so those annular pixels see model = DC. Point sources
    separate cleanly (PSF shape vs a constant); for resolved sources the DC can
    absorb extended flux, so use the aperture (with its own r_in..r_out annulus)
    there. Pass ``fit_annulus_r_out`` aligned with ``images``.

    Parameters
    ----------
    images         : list of n_wav 2-D arrays (Jy/pixel)
    errors         : list of n_wav sigma maps (Jy/pixel)
    psfs           : list of n_wav normalised PSF arrays
    aspp_list      : arcsec-per-pixel for each wavelength image
    sources        : list of source dicts {name, x0, y0, dbltie}
                     x0/y0 are initial arcsec offsets from the shared sky anchor
    pos_limit_arcsec : allowed position search radius (arcsec)
    wav_list       : wavelengths (μm) — used only for selecting noisefac
    image_center_offsets_arcsec : per-wavelength sky offset of each crop centre
                    from the shared fit anchor. Integer pixel crop centring
                    means this is generally not exactly (0, 0), and must be
                    included to keep shared sky positions aligned across bands.
    model_builder : named PSF sampler from _MODEL_BUILDERS; the only builder is
                    'default' (the IDL sampling sequence from mpfitpsf_func.pro).

    Returns
    -------
    dict:
        sources   : per-source results, each with 'name', 'fluxes' [n_wav],
                    'e_fluxes' [n_wav], 'xs_arcsec', 'ys_arcsec'
        models    : [n_wav] model images
        residuals : [n_wav] residual maps (data-model)/error
        chisq_dof : combined reduced chi-squared
        noisefacs : [n_wav] noise inflation factors used
    """
    n_wav = len(images)
    n_src = len(sources)
    if n_src == 0:
        raise ValueError('fit_psf_multi: at least one source required')
    prepare_psf, _, build_models = _resolve_model_builder(model_builder)

    noisefacs = []
    for w in range(n_wav):
        wav = wav_list[w] if wav_list else 100
        noisefacs.append(NOISEFAC_PACS if wav in (70, 100, 160) else NOISEFAC_SPIRE)

    # Fixed arcsec offsets for dbltie sources (relative to source 0)
    fixed_offsets_arcsec = [(0.0, 0.0)]
    dbltie = [False]
    primary_x0 = float(sources[0].get('x0', 0.0))
    primary_y0 = float(sources[0].get('y0', 0.0))
    for src in sources[1:]:
        fixed_offsets_arcsec.append((
            float(src.get('x0', 0.0)) - primary_x0,
            float(src.get('y0', 0.0)) - primary_y0,
        ))
        dbltie.append(bool(src.get('dbltie', False)))

    # ---- Initial parameters -----------------------------------------------
    # Fluxes: estimate from brightest pixel / PSF peak per wavelength
    p0_flux = []
    lb_flux, ub_flux = [], []
    for s in range(n_src):
        for w in range(n_wav):
            psf_peak = float(np.nanmax(psfs[w]))
            init_f = float(np.nanmax(images[w])) / psf_peak if psf_peak > 0 else 0.01
            if s > 0:
                init_f *= 0.1
            p0_flux.append(init_f)
            lb_flux.append(-np.inf)
            ub_flux.append(np.inf)

    # Positions (arcsec)
    x0 = primary_x0
    y0 = primary_y0
    p0_pos = [x0, y0]
    lb_pos = [x0 - pos_limit_arcsec, y0 - pos_limit_arcsec]
    ub_pos = [x0 + pos_limit_arcsec, y0 + pos_limit_arcsec]
    for i, src in enumerate(sources[1:], start=1):
        if not dbltie[i]:
            xi = float(src.get('x0', 0.0))
            yi = float(src.get('y0', 0.0))
            p0_pos += [xi, yi]
            lb_pos += [xi - pos_limit_arcsec, yi - pos_limit_arcsec]
            ub_pos += [xi + pos_limit_arcsec, yi + pos_limit_arcsec]

    p0 = np.array(p0_flux + p0_pos, dtype=float)
    lb = np.array(lb_flux + lb_pos, dtype=float)
    ub = np.array(ub_flux + ub_pos, dtype=float)

    # Look up fixed instrument-level inter-channel offsets from global table.
    # First wavelength is the astrometric reference; all others are corrected relative to it.
    ref_wav = wav_list[0] if wav_list else None
    wav_offsets: list[tuple[float, float]] = [(0.0, 0.0)]
    for w in range(1, n_wav):
        target_wav = wav_list[w] if wav_list else None
        key = (ref_wav, target_wav) if (ref_wav is not None and target_wav is not None) else None
        wav_offsets.append(WAV_OFFSETS_ARCSEC.get(key, (0.0, 0.0)) if key else (0.0, 0.0))
    if image_center_offsets_arcsec is None:
        image_center_offsets_arcsec = [(0.0, 0.0)] * n_wav

    image_shapes = [img.shape for img in images]
    valid_masks = [np.isfinite(err) & (err > 0) & (err < 1e9) for err in errors]

    # Optional fitted per-wavelength DC background, constrained by a local annular
    # region. Restrict the fit to a disk of radius r_out around the sources (union)
    # so the sky is set by the annular pixels, not the crop size; append one DC
    # parameter per wavelength (bounds +/-inf) initialised from the annulus median.
    n_flux = n_wav * n_src
    n_pos = len(p0_pos)
    if fit_background:
        dc0 = []
        masked = []
        for w in range(n_wav):
            ny, nx = image_shapes[w]
            cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
            aspp = aspp_list[w]
            dxs_w, dys_w = wav_offsets[w]
            cxoff_w, cyoff_w = image_center_offsets_arcsec[w]
            r_out = float(fit_annulus_r_out[w]) if fit_annulus_r_out else 30.0
            within = np.zeros((ny, nx), dtype=bool)
            near = np.zeros((ny, nx), dtype=bool)     # near a source: exclude from DC init
            for s in range(n_src):
                xs_as = float(sources[s].get('x0', 0.0))
                ys_as = float(sources[s].get('y0', 0.0))
                col = cx + (xs_as - cxoff_w + dxs_w) / aspp
                row = cy + (ys_as - cyoff_w + dys_w) / aspp
                sep = _separation_map((ny, nx), (row, col), aspp)
                within |= (sep <= r_out)
                near |= (sep <= 0.5 * r_out)
            mw = valid_masks[w] & within
            masked.append(mw)
            skypix = mw & (~near)
            dc0.append(float(np.nanmedian(images[w][skypix]))
                       if np.any(skypix) else 0.0)
        valid_masks = masked
        p0 = np.concatenate([p0, np.array(dc0, dtype=float)])
        lb = np.concatenate([lb, np.full(n_wav, -np.inf)])
        ub = np.concatenate([ub, np.full(n_wav, np.inf)])

    prepared_psfs = [
        prepare_psf(psf, shape, oversample=5)
        for psf, shape in zip(psfs, image_shapes)
    ]

    dc_start = n_flux + n_pos    # index of the first DC parameter (fit_background)

    def residuals(p):
        models = build_models(p, psfs, image_shapes, aspp_list,
                              n_wav, n_src, fixed_offsets_arcsec, dbltie,
                              wav_offsets,
                              image_center_offsets_arcsec=image_center_offsets_arcsec,
                              prepared_psfs=prepared_psfs)
        parts = []
        for w in range(n_wav):
            m = models[w] + p[dc_start + w] if fit_background else models[w]
            r = (images[w] - m) / errors[w]
            parts.append(r[valid_masks[w]].ravel())
        return np.concatenate(parts)

    result = least_squares(residuals, p0, bounds=(lb, ub), method='trf',
                           max_nfev=400, xtol=1e-7, ftol=1e-7)
    p_fit = result.x

    # Flag positions that converged onto the pos_limit boundary: these are the
    # fits the notes warn about (e.g. high-PM targets with zeroed psf_offset).
    pos_tol = 1e-3  # arcsec
    pos_vals = p_fit[n_flux:n_flux + n_pos]
    lb_pos_arr = np.asarray(lb_pos, dtype=float)
    ub_pos_arr = np.asarray(ub_pos, dtype=float)
    at_limit = (pos_vals <= lb_pos_arr + pos_tol) | (pos_vals >= ub_pos_arr - pos_tol)
    pos_at_limit = bool(np.any(at_limit))

    try:
        J = result.jac
        cov = np.linalg.inv(J.T @ J)
        perror = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        perror = np.full_like(p_fit, np.nan)

    res_vec = residuals(p_fit)
    chisq = float(np.sum(res_vec ** 2))
    dof = max(res_vec.size - len(p_fit), 1)
    chisq_dof = chisq / dof

    final_models = build_models(p_fit, psfs, image_shapes, aspp_list,
                                n_wav, n_src, fixed_offsets_arcsec, dbltie,
                                wav_offsets,
                                image_center_offsets_arcsec=image_center_offsets_arcsec,
                                prepared_psfs=prepared_psfs)
    if fit_background:
        final_models = [final_models[w] + float(p_fit[dc_start + w])
                        for w in range(n_wav)]
    dc_by_wav = ([float(p_fit[dc_start + w]) for w in range(n_wav)]
                 if fit_background else [0.0] * n_wav)
    edc_by_wav = ([float(perror[dc_start + w]) for w in range(n_wav)]
                  if fit_background else [np.nan] * n_wav)
    final_residuals = [(images[w] - final_models[w]) / errors[w] for w in range(n_wav)]
    # Model-weighted reduced chi-square (+ signed companion) per wavelength: a
    # poor-fit detector that, unlike the crop-summed chisq_dof, is not dominated
    # by cirrus.  Total model -> one value per (obsid, wav), shared by all sources.
    _mw = [model_weighted_chisq(final_models[w], final_residuals[w]) for w in range(n_wav)]

    # Unpack fluxes and positions
    fluxes_fit = p_fit[:n_wav * n_src].reshape(n_src, n_wav)
    efluxes = perror[:n_wav * n_src].reshape(n_src, n_wav)
    pos_start = n_wav * n_src
    xs_0 = float(p_fit[pos_start])
    ys_0 = float(p_fit[pos_start + 1])
    extra_idx = pos_start + 2

    fitted_sources = []
    for s in range(n_src):
        if s == 0:
            xs_s, ys_s = xs_0, ys_0
        elif dbltie[s]:
            dx, dy = fixed_offsets_arcsec[s]
            xs_s, ys_s = xs_0 + dx, ys_0 + dy
        else:
            xs_s = float(p_fit[extra_idx])
            ys_s = float(p_fit[extra_idx + 1])
            extra_idx += 2

        fitted_sources.append({
            'name': sources[s].get('name', ''),
            'fluxes':   [float(fluxes_fit[s, w]) for w in range(n_wav)],
            'e_fluxes': [float(efluxes[s, w] * noisefacs[w]) for w in range(n_wav)],
            'xs_arcsec': xs_s,
            'ys_arcsec': ys_s,
        })

    return {
        'sources':   fitted_sources,
        'models':    final_models,
        'residuals': final_residuals,
        'chisq_dof': chisq_dof,
        'chisq_model_by_wav': [v[0] for v in _mw],
        'resid_model_corr_by_wav': [v[1] for v in _mw],
        'noisefacs': noisefacs,
        'dc_by_wav':  dc_by_wav,
        'edc_by_wav': edc_by_wav,
        'p':         p_fit,
        'image_center_offsets_arcsec': image_center_offsets_arcsec,
        'model_builder': model_builder,
        'success':   bool(result.success),
        'status':    int(getattr(result, 'status', 0)),
        'nfev':      int(getattr(result, 'nfev', 0)),
        'pos_at_limit':     pos_at_limit,
        'pos_limit_arcsec': float(pos_limit_arcsec),
    }


# ---------------------------------------------------------------------------
# Aperture photometry
# ---------------------------------------------------------------------------

def measure_aperture_flux(image: np.ndarray,
                          wcs: WCS,
                          ra: float,
                          dec: float,
                          radius_arcsec: float,
                          wav: int,
                          aspp: float,
                          sky_per_pixel: float = 0.0) -> float:
    """Sum flux within a circular aperture and apply aperture correction.

    Returns corrected total flux in same units as image (Jy/pixel * pixels = Jy).

    ``sky_per_pixel`` (Jy/pixel) is an optional local sky subtracted from the
    aperture sum before the EEF correction: ``raw - sky_per_pixel * area``, using
    the aperture's exact analytic area.  Used by the ``annulus`` background mode
    to remove a per-source local sky the crop-median scalar leaves behind.
    """
    # Convert RA/Dec to pixel coords in cropped image
    px = wcs.wcs_world2pix([[ra, dec]], 0)[0]   # [x, y] = [col, row]
    pos = (float(px[0]), float(px[1]))           # photutils wants (x, y) = (col, row)

    radius_px = radius_arcsec / aspp
    aperture = CircularAperture(pos, r=radius_px)
    phot_table = ap_phot(image, aperture)
    raw_flux = float(phot_table['aperture_sum'][0])

    if sky_per_pixel and np.isfinite(sky_per_pixel):
        raw_flux -= float(sky_per_pixel) * float(aperture.area)

    corr = aperture_correction(wav, radius_arcsec)
    return raw_flux / corr


def random_aperture_error(image: np.ndarray,
                          coverage: np.ndarray,
                          aspp: float,
                          radius_arcsec: float,
                          source_pix: tuple[float, float],
                          wav: int,
                          n_trials: int = 900,
                          coverage_ref: float | None = None,
                          cov_range: tuple[float, float] = (0.8, 1.2)) -> float:
    """Estimate aperture noise by placing random apertures in sky regions.

    Translates the rand_e_aper estimation in generic_psf_fitting_hsa.pro.

    Returns the standard deviation of random aperture fluxes (Jy).
    """
    diag = random_aperture_diagnostics(
        image,
        coverage,
        aspp,
        radius_arcsec,
        source_pix,
        wav,
        n_trials=n_trials,
        coverage_ref=coverage_ref,
        cov_range=cov_range,
    )
    return float(diag['rand_e_aper'])


def model_weighted_chisq(model, residual, min_pixels: int = 16):
    """Model-weighted reduced chi-square and its signed companion.

    The crop-summed ``chisq_dof`` can be dominated by cirrus -- every structured
    pixel in the crop counts equally.  Weighting the normalised residual by the
    (non-negative) model concentrates the statistic where the source flux is, so
    it instead surfaces poor *fits*: positional dipoles, and resolved sources
    whose point-source model leaves flux around the edges.  With
    ``w = max(model,0) / sum(max(model,0))`` (weights summing to 1):

        chisq_model      = sum(w * r**2)   # ~1 for a good fit, >>1 if structured
        resid_model_corr = sum(w * r)      # signed: net over/under-subtraction
                                           #   (~0 for a pure symmetric dipole)

    ``r`` is the normalised residual ``(data-model)/sigma``.  Uses the *total*
    model, so the value is per (obsid, wav) and shared by every source in the
    crop.  Returns ``(nan, nan)`` when the model has no positive flux or fewer
    than ``min_pixels`` finite pixels.
    """
    m = np.asarray(model, dtype=float)
    r = np.asarray(residual, dtype=float)
    ok = np.isfinite(m) & np.isfinite(r)
    if int(ok.sum()) < min_pixels:
        return float('nan'), float('nan')
    w = np.clip(np.where(ok, m, 0.0), 0.0, None)
    total = float(w.sum())
    if not (total > 0):
        return float('nan'), float('nan')
    w = w / total
    rr = np.where(ok, r, 0.0)
    return float(np.sum(w * rr * rr)), float(np.sum(w * rr))


def random_aperture_diagnostics(image: np.ndarray,
                                coverage: np.ndarray,
                                aspp: float,
                                radius_arcsec: float,
                                source_pix: tuple[float, float],
                                wav: int,
                                n_trials: int = 900,
                                coverage_ref: float | None = None,
                                cov_range: tuple[float, float] = (0.8, 1.2),
                                return_positions: bool = False
                                ) -> dict:
    """Return random-aperture flux samples and the derived noise estimate.

    With ``return_positions=True`` the result also carries the geometry used by
    the noise estimate (coverage-matched candidate pixels, the bright-pixel
    rejection mask/threshold, and the drawn aperture centres) under a
    ``positions`` key, for diagnostic plotting.  This does not change the
    numeric result.
    """
    ny, nx = image.shape
    sep = _separation_map(image.shape, source_pix, aspp)
    radius_px = radius_arcsec / aspp
    margin = int(np.ceil(radius_px)) + 1

    # Candidate pixel positions: coverage-matched sky, excluding the source.
    if coverage_ref is None or not np.isfinite(coverage_ref) or coverage_ref <= 0:
        coverage_ref = float(np.nanmax(coverage))
    good = ((coverage > coverage_ref * cov_range[0]) &
            (coverage < coverage_ref * cov_range[1]) &
            (sep > 1.2 * radius_arcsec))
    rows, cols = np.where(good)
    n_coverage_candidates = int(len(rows))
    # Remove candidates that would extend off the image
    inside = ((rows >= margin) & (rows < ny - margin) &
              (cols >= margin) & (cols < nx - margin))
    rows, cols = rows[inside], cols[inside]
    n_inside_candidates = int(len(rows))
    # Keep the coverage+inside candidates for diagnostics (before rejection).
    cand_rows, cand_cols = rows, cols

    # IDL meanclip's SUBS output is used to reject bright source pixels
    # before drawing random aperture centres.  This matters for very bright
    # calibration stars, where PSF wings otherwise dominate the aperture
    # distribution and make rand_e_aper much too large.
    bright_rejected = np.zeros(len(rows), dtype=bool)   # aligned to cand_rows
    bright_threshold = np.nan
    if len(rows):
        candidate_values = image[rows, cols]
        finite = np.isfinite(candidate_values)
        if np.count_nonzero(finite) >= 10:
            rms, median = estimate_background(candidate_values[finite])
            if np.isfinite(rms) and rms > 0 and np.isfinite(median):
                bright_threshold = float(median + 3.0 * rms)
                keep = finite & (candidate_values < bright_threshold)
            else:
                keep = finite
            bright_rejected = ~keep
            rows, cols = rows[keep], cols[keep]

    def _with_positions(d):
        idx = d.pop('_placed_idx', None)   # always strip the internal key
        if return_positions:
            d['positions'] = {
                'source_pix': (float(source_pix[0]), float(source_pix[1])),
                'radius_px': float(radius_px),
                'cand_rows': cand_rows, 'cand_cols': cand_cols,
                'bright_rejected': bright_rejected,
                'bright_threshold': bright_threshold,
                'kept_rows': rows, 'kept_cols': cols,
                'placed_rows': (rows[idx] if idx is not None else np.array([], int)),
                'placed_cols': (cols[idx] if idx is not None else np.array([], int)),
            }
        return d

    if len(rows) < 10:
        return _with_positions({
            'fluxes': np.array([], dtype=float),
            'aperture_coverages': np.array([], dtype=float),
            'rand_e_aper': np.nan,
            'median': np.nan,
            'raw_std': np.nan,
            'wav': int(wav),
            'aprad': float(radius_arcsec),
            'radius_px': float(radius_px),
            'aspp': float(aspp),
            'coverage_ref': float(coverage_ref),
            'cov_range': tuple(float(v) for v in cov_range),
            'n_trials': int(n_trials),
            'n_coverage_candidates': n_coverage_candidates,
            'n_inside_candidates': n_inside_candidates,
            'n_candidates': int(len(rows)),
        })

    rng = np.random.default_rng(42)
    idx = rng.choice(len(rows), size=n_trials, replace=True)
    fluxes = []
    for i in idx:
        pos = (float(cols[i]), float(rows[i]))
        ap = CircularAperture(pos, r=radius_px)
        phot = ap_phot(image, ap)
        fluxes.append(float(phot['aperture_sum'][0]) / aperture_correction(wav, radius_arcsec))
    fluxes = np.asarray(fluxes, dtype=float)
    # Coverage at each drawn aperture centre, aligned to `fluxes` before the
    # finite mask, so each sample can be associated with its local coverage.
    aperture_coverages = coverage[rows[idx], cols[idx]].astype(float)
    finite = np.isfinite(fluxes)
    fluxes = fluxes[finite]
    aperture_coverages = aperture_coverages[finite]

    # The adopted pipeline value is the clipped RMS from estimate_background.
    # Diagnostic plots fit a separate Gaussian to the histogram for comparison.
    rms, median = estimate_background(fluxes)
    if not np.isfinite(rms):
        rms = float(np.std(fluxes)) if fluxes.size else np.nan
    raw_std = float(np.std(fluxes)) if fluxes.size else np.nan
    return _with_positions({
        'fluxes': fluxes,
        'aperture_coverages': aperture_coverages,
        'rand_e_aper': float(rms),
        'median': float(median) if np.isfinite(median) else np.nan,
        'raw_std': raw_std,
        'wav': int(wav),
        'aprad': float(radius_arcsec),
        'radius_px': float(radius_px),
        'aspp': float(aspp),
        'coverage_ref': float(coverage_ref),
        'cov_range': tuple(float(v) for v in cov_range),
        'n_trials': int(n_trials),
        'n_coverage_candidates': n_coverage_candidates,
        'n_inside_candidates': n_inside_candidates,
        'n_candidates': int(len(rows)),
        '_placed_idx': idx,
    })


# ---------------------------------------------------------------------------
# RA/Dec from fitted pixel offset
# ---------------------------------------------------------------------------

def pixel_offset_to_radec(wcs: WCS,
                           image_shape: tuple[int, int],
                           xs: float,
                           ys: float) -> tuple[float, float]:
    """Convert a pixel offset from image centre to RA/Dec.

    xs/ys are offsets from image centre in pixel units (+x = right, +y = up).
    """
    ny, nx = image_shape
    centre_col = (nx - 1) / 2.0
    centre_row = (ny - 1) / 2.0
    # WCS expects (col, row) i.e. (x, y); ys in pixel is row direction
    col = centre_col + xs
    row = centre_row + ys    # +ys = North = increasing row index (CDELT2 > 0)
    radec = wcs.wcs_pix2world([[col, row]], 0)[0]
    return float(radec[0]), float(radec[1])


# ---------------------------------------------------------------------------
# FITS output
# ---------------------------------------------------------------------------

def save_fit_output(out_path: Path,
                    image: np.ndarray,
                    error: np.ndarray,
                    model: np.ndarray,
                    residuals: np.ndarray,
                    psf: np.ndarray,
                    wcs: WCS,
                    fit_meta: dict) -> None:
    """Save fitting input/output as a multi-extension FITS file.

    Extensions:
      0 PRIMARY  — metadata header
      1 DATA     — cropped science image
      2 ERROR    — sigma map
      3 MODEL    — PSF model image
      4 RESIDUALS— (data - model) / error
      5 PSF      — rotated, normalised PSF template
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wcs_hdr = wcs.to_header()

    def _im_hdu(name, data):
        hdu = fits.ImageHDU(data=data.astype(np.float32), name=name)
        hdu.header.update(wcs_hdr)
        return hdu

    primary = fits.PrimaryHDU()
    h = primary.header
    for key, val in fit_meta.items():
        kup = key.upper()[:8]
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            val = 'nan'
        try:
            h[kup] = val
        except Exception:
            h[kup] = str(val)

    hdul = fits.HDUList([
        primary,
        _im_hdu('DATA',      image),
        _im_hdu('ERROR',     error),
        _im_hdu('MODEL',     model),
        _im_hdu('RESIDUALS', residuals),
        _im_hdu('PSF',       psf),
    ])
    hdul.writeto(out_path, overwrite=True)
