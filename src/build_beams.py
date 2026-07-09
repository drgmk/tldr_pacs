#!/usr/bin/env python
"""Build empirical PACS beams from bright point-source calibrators, per reduction.

The pipeline historically fit every science map with the *official* PACS beam
templates in ``psf/archive`` --- high-pass-filtered products (``HPPHPFMAP*``).
But a beam should match the reduction of the map it fits: HPF strips the extended
skirt, JScanam and Unimap keep it, so fitting a JScanam map with an HPF beam is a
small internal inconsistency.  This script builds a self-consistent beam for each
PACS reduction (``jsmap`` = JScanam / ``hpf`` = high-pass-filtered / ``uni`` =
Unimap) from calibrator maps of that *same* reduction, replacing the external
``psf/archive`` templates entirely (so ``config.PSF_DIR`` is no longer needed).

The science catalogue is fit on JScanam, so ``jsmap`` is the default beam; the
``hpf``/``uni`` beams are built for comparison and for fitting those products.

Recipe (per band, per product)
------------------------------
1. Take every map (of this reduction) of the bright, unresolved FIR calibrators
   alpha Tau (Aldebaran) and alpha Boo (Arcturus) --- both point sources, both
   observed at many scan angles.  All three reductions are resolved from the same
   ``AllFits`` calibrator rows by swapping the product token (via
   ``catalog_alt_maps.resolve_alt``), so the map sets line up across products.
2. For each map: extract a generous stamp about the peak, subpixel-centre it,
   subtract a robust outer-annulus sky, and normalise to unit peak.
3. De-rotate each stamp to a common scan frame (POSANGLE = 0) using the *same*
   ``scipy.ndimage.rotate`` call ``load_psf`` uses, so the stored-POSANGLE=0
   convention round-trips exactly through the pipeline.  This aligns the
   scan-direction elongation across epochs (so the co-add sharpens it rather
   than smearing it) and averages field structure away.
4. Coverage-weighted, S/N-weighted co-add -> one high-S/N beam per band.

The output FITS mirrors the official beam layout (empty PRIMARY carrying
POSANGLE/PIXFRAC/WAVELNTH; an ``image`` extension with CDELT/CTYPE) so
``psf_photometry.load_psf`` reads it with no special-casing.  A single map's
skirt is only S/N ~2-8 at r = 16-32"; co-adding ~12-26 maps lifts that by
~4-5x, which is the whole point of the exercise.

Usage
-----
    python src/build_beams.py                       # all products+bands -> data/beams/
    python src/build_beams.py --product jsmap       # one reduction
    python src/build_beams.py --wav 70 100          # band subset
    python src/build_beams.py --show                # print profiles, don't write
    python src/build_beams.py --figure              # a construction figure per product
"""
from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy.ndimage
from astropy.io import fits

# Reuse the pipeline's subpixel peak finder so centring matches load_psf.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from psf_photometry import _fit_psf_peak_center  # noqa: E402
from catalog_alt_maps import resolve_alt, PRODUCT_TOKEN  # noqa: E402
from config import WAVS, PIXEL_SCALE, ANNULUS_RADII  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DB = REPO / 'databases' / 'herscheldb.sqlite'
OUT_DIR = REPO / 'data' / 'beams'

# The PACS reductions a beam can be built for. Keys match PRODUCT_TOKEN and the
# --map-product / --beams keys; value = (human label, FITS-header reduction name).
PRODUCTS = {
    'jsmap': ('JScanam', 'HPPJSMAP'),
    'hpf':   ('HPF',     'HPPHPFMAP'),
    'uni':   ('Unimap',  'HPPUNIMAP'),
}

# Bright, unresolved FIR calibrators used to build the beam.
BEAM_SOURCES = ('alpha Tau', 'alpha Boo')

# Half-size (native pixels) of the working stamp kept during rotation; the final
# saved beam is cropped to SAVE_HALF.  WORK_HALF must exceed SAVE_HALF*sqrt(2)
# so rotation never pulls zero-padding into the saved region.
WORK_HALF = 70
SAVE_HALF = 45

# Robust sky annulus (arcsec) subtracted per stamp before co-adding.
SKY_R_IN, SKY_R_OUT = 45.0, 70.0


def _err_data(hdul):
    names = [e.name for e in hdul]
    for en in ('error', 'stDev', 'stdev'):
        if en in names:
            return np.asarray(hdul[en].data, float)
    return None


def _band_maps(cur: sqlite3.Cursor, wav: int,
               product: str) -> list[tuple[str, str]]:
    """(obsid, fullpath) for every calibrator map of this band + reduction.

    Anchored on the ``AllFits`` HPF calibrator rows and resolved to the requested
    product on disk by token-swap (``catalog_alt_maps.resolve_alt``), so the
    three reductions share one map set and one code path."""
    rows = cur.execute(
        'SELECT obsid, path, file FROM "AllFits" '
        'WHERE object IN (%s) AND wavelnth=? '
        "  AND LOWER(COALESCE(file,'')) LIKE '%%hpfmap%%' "
        'ORDER BY obsid' % ','.join('?' * len(BEAM_SOURCES)),
        (*BEAM_SOURCES, wav)).fetchall()
    seen, out = set(), []
    for oid, path, fn in rows:
        alt = resolve_alt(path, fn, product)
        if alt is None:
            continue
        full = str(alt)
        if full not in seen:
            seen.add(full)
            out.append((oid, full))
    return out


def _extract_stamp(path: str):
    """Return (data_norm, cov, weight_scalar, posangle, pixscale) or None.

    data_norm : peak-normalised, sky-subtracted, subpixel-centred work stamp.
    cov       : coverage stamp (same crop/centre), used as per-pixel weight.
    weight    : scalar S/N^2 proxy for this map (peak^2, brighter = cleaner).
    """
    with fits.open(path) as h:
        img = np.asarray(h['image'].data, float)
        ih = h['image'].header
        ph = h['PRIMARY'].header
        posangle = float(ph.get('POSANGLE', 0.0))
        pixscale = abs(float(ih.get('CDELT2', 0.0))) * 3600.0
        cov = (np.asarray(h['coverage'].data, float)
               if 'coverage' in [e.name for e in h] else np.ones_like(img))
        err = _err_data(h)

    finite = np.isfinite(img)
    img = np.where(finite, img, 0.0)
    cov = np.where(np.isfinite(cov), cov, 0.0)
    cov = np.where(finite, cov, 0.0)

    pk = np.unravel_index(np.argmax(img), img.shape)
    ri, ci = int(pk[0]), int(pk[1])

    pad = WORK_HALF + 2
    img = np.pad(img, pad)
    cov = np.pad(cov, pad)
    ri += pad
    ci += pad

    def crop(a):
        return a[ri - WORK_HALF:ri + WORK_HALF + 1,
                 ci - WORK_HALF:ci + WORK_HALF + 1].copy()

    s = crop(img)
    c = crop(cov)

    # Subpixel centre (matches load_psf), shift both data and coverage.
    py, px = _fit_psf_peak_center(s)
    cy = cx = WORK_HALF
    s = scipy.ndimage.shift(s, [cy - py, cx - px], order=3,
                            mode='constant', cval=0.0)
    c = scipy.ndimage.shift(c, [cy - py, cx - px], order=1,
                            mode='constant', cval=0.0)
    c = np.clip(c, 0.0, None)

    # Robust outer-annulus sky.
    yy, xx = np.indices(s.shape)
    rr = np.hypot((yy - cy) * pixscale, (xx - cx) * pixscale)
    sky_mask = (rr >= SKY_R_IN) & (rr <= SKY_R_OUT) & (c > 0)
    if sky_mask.sum() > 30:
        s = s - np.median(s[sky_mask])

    peak = float(s[cy, cx])
    if not np.isfinite(peak) or peak <= 0:
        return None
    s_norm = s / peak

    # Scalar weight: bright maps have lower relative skirt noise. If an error
    # map is present, use (peak / core_err)^2 directly; else fall back to peak^2.
    weight = peak * peak
    if err is not None:
        err = np.pad(np.where(np.isfinite(err), err, np.inf), pad)
        e = err[ri - WORK_HALF:ri + WORK_HALF + 1,
                ci - WORK_HALF:ci + WORK_HALF + 1]
        core = e[rr < 8.0]
        core = core[np.isfinite(core)]
        if core.size:
            ecore = float(np.median(core))
            if ecore > 0:
                weight = (peak / ecore) ** 2

    return s_norm, c, weight, posangle, pixscale


def build_band(cur: sqlite3.Cursor, wav: int, product: str = 'jsmap',
               verbose: bool = True, collect_stamps: bool = False):
    maps = _band_maps(cur, wav, product)
    if not maps:
        raise SystemExit(f'No {product} calibrator maps for {wav}um')

    num = np.zeros((2 * WORK_HALF + 1, 2 * WORK_HALF + 1))
    den = np.zeros_like(num)
    used, pixscale = [], None
    stamps = []   # per-map (derotated peak-norm beam, posangle, weight) if asked
    for oid, path in maps:
        try:
            res = _extract_stamp(path)
        except Exception as exc:                 # noqa: BLE001
            if verbose:
                print(f'   skip {oid}: {exc}')
            continue
        if res is None:
            continue
        s_norm, cov, weight, posangle, ps = res
        pixscale = ps if pixscale is None else pixscale

        # De-rotate to the POSANGLE=0 scan frame using the SAME call load_psf
        # makes (scipy.ndimage.rotate by angle_diff = psf_angle - target); here
        # target posangle = 0, so angle_diff = posangle.
        w = cov * weight
        sd = scipy.ndimage.rotate(s_norm * cov, posangle, reshape=False,
                                  order=3, mode='constant', cval=0.0)
        wd = scipy.ndimage.rotate(cov, posangle, reshape=False,
                                  order=1, mode='constant', cval=0.0)
        wd_cov = np.clip(wd, 0.0, None)
        wd = wd_cov * weight
        num += sd * weight
        den += wd
        used.append(oid)

        if collect_stamps:
            # Coverage-weighted de-rotated single-map beam = the exact image this
            # observation contributes to the co-add (before S/N weighting).
            single = np.zeros_like(sd)
            ok = wd_cov > 0.05 * wd_cov.max()
            single[ok] = sd[ok] / wd_cov[ok]
            cc = WORK_HALF
            single = single[cc - SAVE_HALF:cc + SAVE_HALF + 1,
                            cc - SAVE_HALF:cc + SAVE_HALF + 1].copy()
            stamps.append((np.clip(single, 0.0, None), posangle, weight, oid))

    # Only trust pixels co-added from enough coverage; near the array edge a
    # rotated stamp contributes a sliver of weight and num/den blows up. Within
    # SAVE_HALF of the (fixed) centre every map contributes full coverage
    # (rotation preserves radius), so this only trims the unused corners.
    good = den > 0.05 * den.max()
    beam = np.zeros_like(num)
    beam[good] = num[good] / den[good]

    # Crop around the FIXED de-rotation centre (WORK_HALF, WORK_HALF), not the
    # argmax --- edge blowups can exceed the true peak.
    cc = WORK_HALF
    beam = beam[cc - SAVE_HALF:cc + SAVE_HALF + 1,
                cc - SAVE_HALF:cc + SAVE_HALF + 1].copy()
    beam = np.clip(beam, 0.0, None)

    if verbose:
        _print_profile(beam, pixscale, wav, len(used), product)
    if collect_stamps:
        return beam, pixscale, used, stamps
    return beam, pixscale, used


def _print_profile(beam, pixscale, wav, nmaps, product='jsmap'):
    c = SAVE_HALF
    yy, xx = np.indices(beam.shape)
    rr = np.hypot((yy - c) * pixscale, (xx - c) * pixscale)
    peak = beam[c, c]
    print(f'--- {product} {wav}um beam from {nmaps} maps, pixscale={pixscale:.2f}" '
          f'peak-norm ---')
    for r0, r1 in [(0, 4), (4, 8), (8, 12), (12, 16), (16, 24), (24, 32)]:
        m = (rr >= r0) & (rr < r1)
        print(f'   r={r0:2d}-{r1:2d}": mean/peak={beam[m].mean()/peak:9.2e}')


def write_beam(beam, pixscale, wav, used, product='jsmap'):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    label, token = PRODUCTS[product]
    cdelt = pixscale / 3600.0
    n = beam.shape[0]
    ph = fits.Header()
    ph['POSANGLE'] = (0.0, 'co-added scan frame (de-rotated)')
    ph['PIXFRAC'] = (0.1, 'drizzle pixfrac of source maps')
    ph['WAVELNTH'] = (float(wav), 'um')
    ph['INSTMODE'] = 'PacsPhoto'
    ph['BEAMSRC'] = (label, f'beam derived from {token} calibrator maps')
    ph['BEAMCAL'] = ('alpha Tau + alpha Boo', 'calibrators co-added')
    ph['BEAMNMAP'] = (len(used), 'number of maps co-added')
    ph['BEAMDATE'] = (datetime.now(timezone.utc).strftime('%Y-%m-%d'),
                      'build date (UTC)')
    ph['HISTORY'] = 'Built by src/build_beams.py'
    ih = fits.Header()
    ih['CTYPE1'] = 'RA---TAN'
    ih['CTYPE2'] = 'DEC--TAN'
    ih['CRPIX1'] = (n + 1) / 2.0
    ih['CRPIX2'] = (n + 1) / 2.0
    ih['CRVAL1'] = 0.0
    ih['CRVAL2'] = 0.0
    ih['CDELT1'] = -cdelt
    ih['CDELT2'] = cdelt
    ih['CROTA2'] = 0.0
    hdul = fits.HDUList([
        fits.PrimaryHDU(header=ph),
        fits.ImageHDU(data=beam.astype('float32'), header=ih, name='image'),
    ])
    out = OUT_DIR / f'{product}_beam_{wav}.fits'
    hdul.writeto(out, overwrite=True)
    return out


def _pick_examples(stamps, n=5):
    """Choose n example stamps spanning the scan-angle range (diversity, not just
    the brightest). Sort by POSANGLE, take n evenly-spaced picks."""
    if len(stamps) <= n:
        return list(stamps)
    order = sorted(range(len(stamps)), key=lambda i: stamps[i][1] % 180.0)
    idx = np.linspace(0, len(order) - 1, n).round().astype(int)
    return [stamps[order[i]] for i in idx]


def make_figure(cur, wavs, out_path, product='jsmap', n_examples=5):
    """3xN panel: per band, n_examples de-rotated single-map beams + the co-add.

    Reuses the exact extraction / de-rotation / co-add of the real beams, so the
    figure cannot drift from the delivered ``data/beams`` products."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    # columns: n_examples single-map beams, the raw co-add, the co-add masked to
    # the fit's outer annulus radius (the beam as actually used), and a radial
    # profile of the full co-add.
    ncol = n_examples + 3
    fig, axes = plt.subplots(len(wavs), ncol,
                             figsize=(2.0 * ncol, 2.0 * len(wavs)))
    axes = np.atleast_2d(axes)
    vmin, vmax = 1e-4, 1.0
    norm = LogNorm(vmin=vmin, vmax=vmax)
    cmap = 'inferno'
    # common display half-size (arcsec): 70/100 zoomed by 1.5 from the full
    # stamp; 160 shown at the same spatial scale rather than its full extent.
    disp_half = SAVE_HALF * PIXEL_SCALE[70] / 1.5

    for row, wav in enumerate(wavs):
        beam, pixscale, used, stamps = build_band(cur, wav, product,
                                                  verbose=False,
                                                  collect_stamps=True)
        ex = _pick_examples(stamps, n_examples)
        half = SAVE_HALF * pixscale
        extent = [-half, half, -half, half]

        def _show(ax, img, title):
            ax.imshow(np.clip(img, vmin, None), origin='lower', extent=extent,
                      norm=norm, cmap=cmap)
            ax.set_xlim(-disp_half, disp_half)
            ax.set_ylim(-disp_half, disp_half)
            ax.set_title(title, fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])

        for col, (single, posangle, weight, oid) in enumerate(ex):
            _show(axes[row, col], single, f'PA={posangle:.0f}°')
        # remaining example slots (if a band had <n_examples maps) left blank
        for col in range(len(ex), n_examples):
            axes[row, col].axis('off')

        im = axes[row, n_examples]
        _show(im, beam, f'co-add (N={len(used)})')
        # emphasise the co-add panel
        for spine in im.spines.values():
            spine.set_visible(True)
            spine.set_color('C0')
            spine.set_linewidth(1.8)

        # rightmost: the beam as used in the fit — masked beyond the outer
        # annulus radius so only the region that enters the model is shown.
        r_out = ANNULUS_RADII[int(wav)][1]
        ny, nx = beam.shape
        yy, xx = np.indices(beam.shape, dtype=float)
        rr = np.hypot(yy - (ny - 1) / 2.0, xx - (nx - 1) / 2.0) * pixscale
        masked = np.where(rr <= r_out, beam, np.nan)
        um = axes[row, n_examples + 1]
        _show(um, masked, f'used (r≤{r_out:.0f}″)')
        for spine in um.spines.values():
            spine.set_visible(True)
            spine.set_color('C1')
            spine.set_linewidth(1.8)

        # rightmost: azimuthally-binned radial profile of the full co-add,
        # semilogy, with the outer annulus radius marked.
        edges = np.arange(0.0, disp_half + pixscale, pixscale)
        which = np.digitize(rr.ravel(), edges) - 1
        bflat = beam.ravel()
        nb = len(edges) - 1
        prof = np.array([np.nanmedian(bflat[which == k]) if np.any(which == k)
                         else np.nan for k in range(nb)])
        centres = 0.5 * (edges[:-1] + edges[1:])
        pax = axes[row, n_examples + 2]
        pax.semilogy(centres, np.clip(prof, vmin, None), color='C0', lw=1.2)
        pax.axvline(r_out, color='C1', ls='--', lw=1.2)
        pax.set_xlim(0, disp_half)
        pax.set_ylim(vmin, vmax * 1.5)
        pax.tick_params(labelsize=6)
        pax.yaxis.tick_right()
        if row == 0:
            pax.set_title('radial profile', fontsize=8)
        if row == len(wavs) - 1:
            pax.set_xlabel('radius (″)', fontsize=7)
        else:
            pax.tick_params(labelbottom=False)

        axes[row, 0].set_ylabel(f'{wav}µm', fontsize=10)

    # one shared colourbar (extra right margin leaves room for the radial
    # profile's right-hand y-axis in the final column)
    fig.subplots_adjust(right=0.87, wspace=0.08, hspace=0.18)
    cax = fig.add_axes([0.945, 0.15, 0.012, 0.7])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label('normalised surface brightness', fontsize=8)
    cb.ax.tick_params(labelsize=7)

    fig.suptitle(f'{PRODUCTS[product][0]} beam construction', fontsize=11)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=200)
    plt.close(fig)
    return out_path


def _figure_path(product: str) -> Path:
    """jsmap keeps the canonical paper filename; others get a suffix."""
    fig_dir = REPO / 'paper' / 'figures'
    name = ('beam_construction.pdf' if product == 'jsmap'
            else f'beam_construction_{product}.pdf')
    return fig_dir / name


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--product', nargs='*', default=list(PRODUCTS),
                    choices=sorted(PRODUCTS),
                    help='PACS reduction(s) to build a beam for '
                         '(default: all -- jsmap, hpf, uni)')
    ap.add_argument('--wav', type=int, nargs='*', default=list(WAVS))
    ap.add_argument('--show', action='store_true',
                    help='print profiles only, do not write files')
    ap.add_argument('--figure', action='store_true',
                    help='build the beam-construction figure for each --product '
                         '(-> paper/figures/) instead of writing beam FITS')
    args = ap.parse_args()

    con = sqlite3.connect(str(DB))
    cur = con.cursor()
    if args.figure:
        for product in args.product:
            out = make_figure(cur, args.wav, _figure_path(product), product)
            print(f'   wrote {out}')
        con.close()
        return
    for product in args.product:
        for wav in args.wav:
            beam, pixscale, used = build_band(cur, wav, product)
            if args.show:
                continue
            out = write_beam(beam, pixscale, wav, used, product)
            print(f'   wrote {out}  ({len(used)} maps)')
    con.close()


if __name__ == '__main__':
    main()
