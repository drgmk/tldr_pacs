"""Shared diagnostic figure for PACS PSF fits.

make_diagnostic_figure() is called by both the pipeline PDF saver and the
interactive FitInspector widget so plots are always consistent.

Layout: 3 columns × n_wav rows
  Col 0 – Obs data with aperture overlay, scale bar, start circle and fitted (+) positions
  Col 1 – PSF model
  Col 2 – (data−model)/σ with ±2/3σ contours
RA/Dec tick labels on the left column via astropy WCSAxes.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from astropy.coordinates import Angle
import astropy.units as u
from astropy.wcs import WCS


# ── Public API ────────────────────────────────────────────────────────────────

def make_diagnostic_figure(
        obsid, wav_list, images, models, residuals,
        wcs_headers, aspp_list, results_by_wav,
        primary_name='', row_height=3.8, fig_width=11.5,
        catalog_sources=None):
    """3-column × n_wav-row diagnostic figure with WCS sky-coordinate axes.

    Parameters
    ----------
    obsid          : ObsID (for suptitle)
    wav_list       : list of int wavelengths (μm), one per row
    images         : list of 2D science arrays (Jy/pixel)
    models         : list of 2D PSF model arrays
    residuals      : list of 2D (data−model)/σ arrays
    wcs_headers    : list of astropy.io.fits.Header (or dicts) — crop WCS per wav
    aspp_list      : list of float arcsec/pixel per wav
    results_by_wav : dict {wav_int: [result_row_dict, ...]}
                     Each dict must have: xoff_arcsec, yoff_arcsec, aprad (arcsec),
                     flux_uncorrected (Jy), chisq_dof, name.
    primary_name   : target name for suptitle
    row_height     : figure height per wavelength row (inches)
    fig_width      : total figure width (inches)

    Returns
    -------
    matplotlib.figure.Figure (not shown; caller decides when to display/save)
    """
    n_wav = len(wav_list)
    catalog_sources = catalog_sources or []
    catalog_wav = min([int(w) for w in wav_list], default=None)
    fig = plt.figure(figsize=(fig_width, row_height * n_wav))
    gs  = fig.add_gridspec(n_wav, 3,
                           hspace=0.18, wspace=0.04,
                           left=0.10, right=0.98,
                           top=0.92,  bottom=0.07)

    for row, (wav, img, mod, res, wcs_hdr, aspp) in enumerate(
            zip(wav_list, images, models, residuals, wcs_headers, aspp_list)):

        wcs  = WCS(wcs_hdr)
        ny, nx = img.shape
        cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0

        vmax = float(np.nanpercentile(img, 99.5))
        # Faint/negative crops (e.g. a DC fit on a blank field) can give a
        # non-positive 99.5th percentile; -0.1*vmax would then exceed vmax and
        # matplotlib raises "minvalue must be <= maxvalue" at draw time. Guard it.
        if not np.isfinite(vmax) or vmax <= 0:
            finite = img[np.isfinite(img)]
            vmax = float(np.nanmax(finite)) if finite.size else 1.0
            if not np.isfinite(vmax) or vmax <= 0:
                vmax = 1.0
        vmin = -0.1 * vmax
        kw_im  = dict(origin='lower', interpolation='nearest',
                      cmap='inferno', vmin=vmin, vmax=vmax)
        kw_res = dict(origin='lower', interpolation='nearest',
                      cmap='RdBu_r', vmin=-5, vmax=5)

        wav_results = results_by_wav.get(int(wav), [])
        # Rows are emitted in source-list order, with the primary source first.
        # Do not infer the primary from the smallest fitted movement: manually
        # added background sources can move less than the target.
        pri = wav_results[0] if wav_results else None

        for col in range(3):
            ax = fig.add_subplot(gs[row, col], projection=wcs)
            _set_mouse_coordinate_formatter(ax, wcs, cx, cy, aspp)

            # Coordinate labels only on the left column
            if col == 0:
                ax.set_ylabel(f'{wav} μm', fontsize=8, labelpad=2)
                ax.coords[0].set_axislabel('RA',  fontsize=6)
                ax.coords[1].set_axislabel('Dec', fontsize=6)
                ax.coords[0].set_ticklabel(size=5.5, rotation=45)
                ax.coords[1].set_ticklabel(size=5.5)
                ax.coords[0].set_ticks(number=4)
                ax.coords[1].set_ticks(number=4)
            else:
                ax.coords[0].set_ticklabel_visible(False)
                ax.coords[1].set_ticklabel_visible(False)
                ax.coords[0].set_ticks_visible(False)
                ax.coords[1].set_ticks_visible(False)

            if col == 0:
                ax.imshow(img, **kw_im)
                _add_scale_bar(ax, aspp, nx, ny)
                _add_source_markers(ax, cx, cy, aspp, wav_results)
                if catalog_sources:
                    _add_catalog_source_markers(ax, wcs, nx, ny, catalog_sources,
                                                marker='+', labels=False, color='cyan')
                pfl = float(pri['flux_uncorrected']) * 1000 if pri else np.nan
                apf = _diag_float_mjy(pri.get('apflux_corrected')) if pri else np.nan
                ap_txt = f'{apf:.1f}' if np.isfinite(apf) else '—'
                ax.set_title(
                    f'{wav} μm   Obs   PSF = {pfl:.1f}   ap = {ap_txt} mJy',
                    fontsize=8)

            elif col == 1:
                ax.imshow(mod, **kw_im)
                if catalog_sources and int(wav) == catalog_wav:
                    _add_catalog_source_markers(ax, wcs, nx, ny, catalog_sources)
                pchi = float(pri['chisq_dof']) if pri else np.nan
                ax.set_title(f'PSF   χ²/dof = {pchi:.2f}', fontsize=8)

            else:
                ax.imshow(res, **kw_res)
                _add_contours(ax, res)
                valid = np.isfinite(res)
                rms = float(np.std(res[valid])) if valid.any() else np.nan
                ax.set_title(f'Residuals   rms = {rms:.2f} σ', fontsize=8)

    fig.suptitle(f'ObsID {obsid}  •  {primary_name}', fontsize=10)
    return fig


def make_image_error_figure(
        obsid, wav_list, full_images, full_coverages, full_wcs_headers,
        crop_images, crop_coverages, crop_wcs_headers, aspp_list, results_by_wav,
        primary_name='', fig_width=None, row_height=4.2, catalog_sources=None,
        coverage_levels_by_wav=None):
    """2-row image/coverage footprint diagnostic.

    Top row shows the full science image and full coverage map for each
    wavelength; bottom row shows the fitted crop image and crop coverage.
    Image/coverage panels for a given wavelength use the same WCS in each row.

    The coverage panels carry the random-aperture reference contour and its
    +/-20% acceptance band (the coverage range used to place the noise apertures),
    with the fitted sources and cached Simbad sources overplotted on top.
    """
    catalog_sources = catalog_sources or []
    coverage_levels_by_wav = coverage_levels_by_wav or {}
    n_wav = len(wav_list)
    if fig_width is None:
        fig_width = max(10.0, 4.0 * n_wav)

    fig = plt.figure(figsize=(fig_width, row_height * 2.0))
    gs = fig.add_gridspec(
        2, 2 * n_wav,
        hspace=0.22, wspace=0.08,
        left=0.06, right=0.98,
        top=0.90, bottom=0.08)

    for idx, wav in enumerate(wav_list):
        full_wcs = WCS(full_wcs_headers[idx])
        crop_wcs = WCS(crop_wcs_headers[idx])
        aspp = float(aspp_list[idx])
        wav_results = results_by_wav.get(int(wav), [])
        cov_levels = coverage_levels_by_wav.get(int(wav))

        panels = [
            (0, 2 * idx, full_images[idx], full_wcs, f'{wav} μm full image', 'image'),
            (0, 2 * idx + 1, full_coverages[idx], full_wcs, f'{wav} μm full coverage', 'coverage'),
            (1, 2 * idx, crop_images[idx], crop_wcs, f'{wav} μm crop image', 'image'),
            (1, 2 * idx + 1, crop_coverages[idx], crop_wcs, f'{wav} μm crop coverage', 'coverage'),
        ]
        for row, col, data, wcs, title, kind in panels:
            ax = fig.add_subplot(gs[row, col], projection=wcs)
            arr = np.asarray(data, dtype=float)
            ny, nx = arr.shape
            if kind == 'coverage':
                im = _imshow_coverage(ax, arr)
                # random-aperture reference coverage (red) + /-20% band (white)
                if cov_levels:
                    lvls = sorted(float(v) for v in cov_levels if np.isfinite(v))
                    cols = ['w', 'r', 'w'] if len(lvls) == 3 else ['r'] * len(lvls)
                    lws = [0.8, 1.4, 0.8] if len(lvls) == 3 else [1.4] * len(lvls)
                    if lvls:
                        ax.contour(arr, levels=lvls, colors=cols, linewidths=lws)
                # overplot the fitted + catalogued sources on top of the contours
                _add_world_position_markers(ax, wcs, wav_results, aspp,
                                            show_aperture=(row == 1))
                _add_catalog_source_markers(ax, wcs, nx, ny, catalog_sources,
                                            marker='+', labels=False, color='cyan')
            else:
                im = _imshow_image(ax, arr)
                _add_world_position_markers(ax, wcs, wav_results, aspp,
                                            show_aperture=(row == 1))
                # Simbad positions as label-less '+' to check fitted alignment.
                _add_catalog_source_markers(ax, wcs, nx, ny, catalog_sources,
                                            marker='+', labels=False, color='cyan')
            if row == 1:
                _add_scale_bar(ax, aspp, nx, ny)
            ax.set_title(
                f'{title}\nshape={arr.shape}, finite={np.isfinite(arr).sum()}/{arr.size}',
                fontsize=8)
            _format_wcs_panel(ax, show_labels=(col == 0))
            fig.colorbar(im, ax=ax, shrink=0.75, pad=0.01)

    fig.suptitle(f'ObsID {obsid}  •  {primary_name}  •  image/coverage footprint',
                 fontsize=10)
    return fig


def make_random_aperture_figure(
        obsid, wav_list, aperture_diagnostics_by_wav,
        primary_name='', fig_width=None, row_height=3.8):
    """Histogram diagnostic for random-aperture noise estimates."""
    n_wav = len(wav_list)
    if fig_width is None:
        fig_width = max(9.5, 4.4 * n_wav)
    fig, axes = plt.subplots(
        1, n_wav, figsize=(fig_width, row_height), squeeze=False)
    axes = axes[0]

    for ax, wav in zip(axes, wav_list):
        diag = aperture_diagnostics_by_wav.get(int(wav), {})
        fluxes = np.asarray(diag.get('fluxes', []), dtype=float) * 1000.0
        fluxes = fluxes[np.isfinite(fluxes)]
        ax.set_title(f'{int(wav)} μm random apertures', fontsize=9)
        ax.set_xlabel('aperture flux (mJy)')
        ax.set_ylabel('count')

        if fluxes.size < 3:
            ax.text(0.5, 0.5, 'No random-aperture samples',
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=9)
            _annotate_random_aperture_panel(ax, diag, None)
            continue

        bins = _aperture_histogram_bins(fluxes)
        counts, edges, _ = ax.hist(
            fluxes, bins=bins, color='0.72', edgecolor='0.25',
            linewidth=0.6)
        fit = _fit_gaussian_to_histogram(fluxes, counts, edges)
        if fit is not None:
            amp, mu, sigma = fit
            x = np.linspace(float(edges[0]), float(edges[-1]), 400)
            y = amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)
            ax.plot(x, y, color='tab:red', lw=1.5,
                    label=f'Gaussian σ={sigma:.2g} mJy')
            ax.axvline(mu, color='tab:red', lw=0.9, alpha=0.8)
        else:
            mu = float(np.nanmedian(fluxes))
            sigma = np.nan

        adopted = _diag_float_mjy(diag.get('rand_e_aper'))
        median = _diag_float_mjy(diag.get('median'))
        if np.isfinite(median):
            ax.axvline(median, color='k', lw=1.0, ls='--',
                       label='clipped median')
        ax.axvline(0.0, color='0.35', lw=0.8, alpha=0.7)
        if np.isfinite(adopted):
            centre = median if np.isfinite(median) else mu
            ax.axvline(centre - adopted, color='tab:blue', lw=1.0, ls=':')
            ax.axvline(centre + adopted, color='tab:blue', lw=1.0, ls=':',
                       label=f'adopted σ={adopted:.2g} mJy')
        ax.legend(loc='upper right', fontsize=7, frameon=False)
        _annotate_random_aperture_panel(ax, diag, sigma)

    fig.suptitle(f'ObsID {obsid}  •  {primary_name}  •  random-aperture noise',
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


# ── Private helpers ───────────────────────────────────────────────────────────

def _set_mouse_coordinate_formatter(ax, wcs, cx, cy, aspp):
    """Show cursor position with sub-arcsec offsets in interactive backends."""
    def _format_coord(x, y):
        try:
            x = float(x)
            y = float(y)
            if not (np.isfinite(x) and np.isfinite(y)):
                return ''
            ra, dec = wcs.wcs_pix2world([[x, y]], 0)[0]
            ra_text = Angle(float(ra), unit=u.deg).to_string(
                unit=u.hourangle, sep=':', precision=1, pad=True)
            dec_text = Angle(float(dec), unit=u.deg).to_string(
                unit=u.deg, sep=':', precision=1, pad=True, alwayssign=True)
            dx_as = (x - cx) * aspp
            dy_as = (y - cy) * aspp
            return (
                f'RA={ra_text} Dec={dec_text}  '
                f'x={x:.1f} y={y:.1f}  '
                f'dx={dx_as:+.1f}" dy={dy_as:+.1f}"')
        except Exception:
            try:
                return f'x={float(x):.1f} y={float(y):.1f}'
            except Exception:
                return ''

    ax.format_coord = _format_coord


def _format_wcs_panel(ax, show_labels=False):
    if show_labels:
        ax.coords[0].set_axislabel('RA', fontsize=6)
        ax.coords[1].set_axislabel('Dec', fontsize=6)
        ax.coords[0].set_ticklabel(size=5.5, rotation=45)
        ax.coords[1].set_ticklabel(size=5.5)
        ax.coords[0].set_ticks(number=4)
        ax.coords[1].set_ticks(number=4)
    else:
        ax.coords[0].set_ticklabel_visible(False)
        ax.coords[1].set_ticklabel_visible(False)
        ax.coords[0].set_ticks_visible(False)
        ax.coords[1].set_ticks_visible(False)


def _imshow_image(ax, arr):
    finite = arr[np.isfinite(arr)]
    if finite.size:
        vmax = float(np.nanpercentile(finite, 99.5))
        vmin = float(np.nanpercentile(finite, 1.0))
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin >= vmax:
            vmin, vmax = float(np.nanmin(finite)), float(np.nanmax(finite))
    else:
        vmin, vmax = 0.0, 1.0
    return ax.imshow(arr, origin='lower', interpolation='nearest',
                     cmap='inferno', vmin=vmin, vmax=vmax)


def _error_coverage_mask(arr):
    """Boolean mask of pixels with real coverage in a PACS error map.

    Excludes non-finite, non-positive, and the constant no-data sentinel (the
    array max repeated over a block — e.g. 1e5 covering ~1/3 of a full map).
    """
    mask = np.isfinite(arr) & (arr > 0)
    vals = arr[mask]
    if vals.size:
        mx = float(vals.max())
        if np.count_nonzero(arr == mx) > 1:
            mask &= (arr < mx)
    return mask


def _error_scale(arr, headroom=1.0, mask=None):
    """Robust (vmin, vmax) for a PACS error map, from covered pixels only.

    Scales to the 1–99th percentile of the covered pixels (no-data sentinel and
    non-positive pixels excluded) with ``headroom`` applied to vmax.  Using the
    99th percentile rather than the max keeps the handful of very high
    low-coverage edge pixels (up to ~100x the crop level) from compressing the
    whole scale — they are allowed to saturate — while ``headroom`` pushes the
    map toward darker tones so overplotted markers stay legible.
    """
    if mask is None:
        mask = _error_coverage_mask(arr)
    vals = arr[mask]
    if vals.size:
        vmin = float(np.percentile(vals, 1.0))
        vmax = float(np.percentile(vals, 99.0))
        if not (np.isfinite(vmin) and np.isfinite(vmax) and vmin < vmax):
            vmin, vmax = float(np.min(vals)), float(np.max(vals))
        return vmin, vmax * headroom
    return 0.0, 1.0


_ERROR_CMAP = plt.get_cmap('viridis').copy()
_ERROR_CMAP.set_bad('0.25')   # no-coverage / no-data pixels -> dark grey


_COVERAGE_CMAP = plt.get_cmap('cividis').copy()
_COVERAGE_CMAP.set_bad('0.25')   # zero / no-coverage pixels -> dark grey


def _imshow_coverage(ax, arr):
    """Coverage map: zero/non-finite pixels grey, scaled 0..99th percentile."""
    arr = np.asarray(arr, dtype=float)
    disp = np.where(np.isfinite(arr) & (arr > 0), arr, np.nan)
    finite = disp[np.isfinite(disp)]
    vmax = float(np.percentile(finite, 99.0)) if finite.size else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    return ax.imshow(disp, origin='lower', interpolation='nearest',
                     cmap=_COVERAGE_CMAP, vmin=0.0, vmax=vmax)


def _imshow_error(ax, arr, vmin=None, vmax=None, headroom=1.0):
    # No-data pixels (no-coverage sentinel, non-finite, non-positive) -> NaN so
    # they render as dark grey (set_bad) instead of saturating the colour scale.
    mask = _error_coverage_mask(arr)
    disp = np.where(mask, arr, np.nan)
    if vmin is None or vmax is None:
        vmin, vmax = _error_scale(arr, headroom=headroom, mask=mask)
    return ax.imshow(disp, origin='lower', interpolation='nearest',
                     cmap=_ERROR_CMAP, vmin=vmin, vmax=vmax)


def _aperture_histogram_bins(fluxes):
    if fluxes.size < 20:
        return max(5, fluxes.size // 2)
    q25, q75 = np.nanpercentile(fluxes, [25.0, 75.0])
    iqr = q75 - q25
    if np.isfinite(iqr) and iqr > 0:
        width = 2.0 * iqr / np.cbrt(fluxes.size)
        if np.isfinite(width) and width > 0:
            span = float(np.nanmax(fluxes) - np.nanmin(fluxes))
            n_bins = int(np.ceil(span / width)) if span > 0 else 20
            return int(np.clip(n_bins, 12, 60))
    return int(np.clip(np.sqrt(fluxes.size), 12, 60))


def _fit_gaussian_to_histogram(fluxes, counts, edges):
    centres = 0.5 * (edges[:-1] + edges[1:])
    good = np.isfinite(centres) & np.isfinite(counts)
    centres = centres[good]
    counts = counts[good]
    if centres.size < 4 or not np.any(counts > 0):
        return None

    amp0 = float(np.nanmax(counts))
    mu0 = float(np.nanmean(fluxes))
    sigma0 = float(np.nanstd(fluxes))
    if not np.isfinite(sigma0) or sigma0 <= 0:
        return None

    def gaussian(x, amp, mu, sigma):
        return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    try:
        from scipy.optimize import curve_fit
        popt, _ = curve_fit(
            gaussian, centres, counts,
            p0=(amp0, mu0, sigma0),
            bounds=([0.0, -np.inf, 1e-12], [np.inf, np.inf, np.inf]),
            maxfev=10000,
        )
        amp, mu, sigma = [float(v) for v in popt]
    except Exception:
        amp, mu, sigma = amp0, mu0, sigma0

    if not np.isfinite(sigma) or sigma <= 0:
        return None
    return amp, mu, sigma


def _diag_float_mjy(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return np.nan
    return value * 1000.0 if np.isfinite(value) else np.nan


def _annotate_random_aperture_panel(ax, diag, gaussian_sigma_mjy):
    adopted = _diag_float_mjy(diag.get('rand_e_aper'))
    raw_std = _diag_float_mjy(diag.get('raw_std'))
    median = _diag_float_mjy(diag.get('median'))
    try:
        aprad = float(diag.get('aprad', np.nan))
    except (TypeError, ValueError):
        aprad = np.nan
    n_flux = len(np.asarray(diag.get('fluxes', [])))
    n_cand = int(diag.get('n_candidates', 0) or 0)
    n_inside = int(diag.get('n_inside_candidates', 0) or 0)
    n_cov = int(diag.get('n_coverage_candidates', 0) or 0)

    text = [
        f'adopted σ = {_fmt_mjy(adopted)}',
        f'Gaussian σ = {_fmt_mjy(gaussian_sigma_mjy)}',
        f'raw std = {_fmt_mjy(raw_std)}',
        f'median = {_fmt_mjy(median)}',
        f'aperture = {aprad:.3g}"' if np.isfinite(aprad) else 'aperture = -',
        f'samples = {n_flux}',
        f'candidates = {n_cand}/{n_inside}/{n_cov}',
    ]
    ax.text(0.03, 0.97, '\n'.join(text), transform=ax.transAxes,
            ha='left', va='top', fontsize=7.0,
            bbox=dict(facecolor='white', edgecolor='0.75', alpha=0.86, pad=3.0))


def _fmt_mjy(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return '-'
    if not np.isfinite(value):
        return '-'
    return f'{value:.3g} mJy'


def _add_world_position_markers(ax, wcs, wav_results, aspp, show_aperture=False):
    if not wav_results:
        return
    for i, row in enumerate(wav_results):
        try:
            ra = float(row['ra'])
            dec = float(row['de'])
        except Exception:
            continue
        if not (np.isfinite(ra) and np.isfinite(dec)):
            continue
        x, y = wcs.wcs_world2pix([[ra, dec]], 0)[0]
        color = 'white' if i == 0 else 'lime'
        marker = '+' if i == 0 else 'x'
        ax.scatter([x], [y], marker=marker, c=color, s=52, linewidths=1.3, alpha=0.3)
        name = str(row.get('name', '')).strip()
        if name:
            ax.text(x + 2.0, y + 2.0, name, color=color, fontsize=6.0,
                    ha='left', va='bottom',
                    path_effects=[])
        if show_aperture:
            try:
                aprad = float(row.get('aprad', np.nan))
            except Exception:
                aprad = np.nan
            if np.isfinite(aprad) and aprad > 0 and aspp > 0:
                ap = mpatches.Circle((x, y), aprad / aspp, fill=False,
                                     ls='--', lw=0.9, ec=color, alpha=0.85)
                ax.add_patch(ap)


def _add_scale_bar(ax, aspp, nx, ny, scale_arcsec=10.0):
    """White 10″ scale bar in the lower-left corner (pixel coordinates)."""
    bar_px = scale_arcsec / aspp
    x0 = 0.06 * nx
    y0 = 0.07 * ny
    ax.plot([x0, x0 + bar_px], [y0, y0], 'w-', lw=2.0)
    ax.text(x0 + bar_px / 2, y0 + ny * 0.025,
            f'{scale_arcsec:.0f}"',
            color='w', fontsize=6.5, ha='center', va='bottom')


def _add_source_markers(ax, cx, cy, aspp, wav_results):
    """Overlay markers, labels, and aperture circles on the data panel.

    For each source:
      - Open circle at the initial fit position,
        labelled with the source name.
      - Line connecting initial → fitted position (drawn when offset > 0.3 px).
      - Cross (+/×) at the fitted position.
      - Dashed aperture circle at the fitted position.
    Primary source is white; extra sources are lime.
    """
    if not wav_results:
        return

    # Small label offset so text clears the marker (fraction of image width)
    img_half = cx  # cx = (nx-1)/2
    lbl_off  = max(img_half * 0.08, 0.6)   # pixels

    for idx, r in enumerate(wav_results):
        is_pri = (idx == 0)
        if 'is_primary' in r:
            val = r.get('is_primary')
            if isinstance(val, str):
                is_pri = val.strip().lower() in {'1', 'true', 'yes'}
            else:
                is_pri = bool(val)
        color  = 'white' if is_pri else 'lime'
        marker = '+'     if is_pri else 'x'

        # Initial fit position.
        x0_as = float(r.get('x0_arcsec', 0.0))
        y0_as = float(r.get('y0_arcsec', 0.0))
        x0_px = cx + x0_as / aspp
        y0_px = cy + y0_as / aspp

        if 'fit_x_arcsec' in r and 'fit_y_arcsec' in r:
            xpx = cx + float(r['fit_x_arcsec']) / aspp
            ypx = cy + float(r['fit_y_arcsec']) / aspp
        else:
            xpx = x0_px + float(r['xoff_arcsec']) / aspp
            ypx = y0_px + float(r['yoff_arcsec']) / aspp

        if is_pri and 'pm_x0_arcsec' in r and 'pm_y0_arcsec' in r:
            try:
                pm_x_px = cx + float(r['pm_x0_arcsec']) / aspp
                pm_y_px = cy + float(r['pm_y0_arcsec']) / aspp
                pm_color = '#66d9ff'
                ax.plot(pm_x_px, pm_y_px, 'D', color=pm_color,
                        ms=4.3, mew=1.0, mfc='none', zorder=6)
                ax.text(pm_x_px + lbl_off * 0.55, pm_y_px - lbl_off * 0.55,
                        'PM start', fontsize=5.0, color=pm_color,
                        ha='left', va='top', zorder=9,
                        bbox=dict(facecolor='black', alpha=0.30,
                                  pad=0.7, edgecolor='none'))
                if np.hypot(x0_px - pm_x_px, y0_px - pm_y_px) > 0.3:
                    ax.plot([pm_x_px, x0_px], [pm_y_px, y0_px],
                            color=pm_color, lw=0.75, ls=':', zorder=5)
            except (TypeError, ValueError):
                pass

        # Open circle at initial position + source name label
        ax.plot(x0_px, y0_px, 'o', color=color,
                ms=5, mew=1.0, mfc='none', zorder=6)
        name = str(r.get('name', ''))
        if name:
            ax.text(x0_px + lbl_off, y0_px + lbl_off, name,
                    fontsize=5.5, color=color,
                    ha='left', va='bottom', zorder=9,
                    bbox=dict(facecolor='black', alpha=0.30,
                              pad=0.8, edgecolor='none'))

        # Arrow / line from initial to fitted (skip when nearly coincident)
        sep_px = np.hypot(xpx - x0_px, ypx - y0_px)
        if sep_px > 0.3:
            ax.annotate('',
                xy=(xpx, ypx), xytext=(x0_px, y0_px),
                arrowprops=dict(arrowstyle='->', color=color,
                                lw=0.9, mutation_scale=8),
                zorder=5)

        # Fitted position marker
        ax.plot(xpx, ypx, marker, color=color, ms=8, mew=1.5, zorder=7, alpha=0.3)

        # Aperture circle at fitted position
        try:
            aprad_as = float(r['aprad'])
            if np.isfinite(aprad_as) and aprad_as > 0:
                ap_px = aprad_as / aspp
                ax.add_patch(mpatches.Circle(
                    (xpx, ypx), ap_px,
                    color=color, fill=False, lw=1.2, ls='--', zorder=7))
        except (TypeError, ValueError):
            pass

        # Sky annulus (annulus background mode): faint inner+outer circles at the
        # fitted position, so the local-sky region can be eyeballed against the
        # source extent (does the inner radius clear the disk?).
        try:
            ann_in = float(r.get('annulus_in', np.nan))
            ann_out = float(r.get('annulus_out', np.nan))
            if np.isfinite(ann_in) and np.isfinite(ann_out) and ann_out > 0 and aspp > 0:
                for rr in (ann_in, ann_out):
                    if rr > 0:
                        ax.add_patch(mpatches.Circle(
                            (xpx, ypx), rr / aspp,
                            color=color, fill=False, lw=0.7, ls=':',
                            alpha=0.35, zorder=6))
        except (TypeError, ValueError):
            pass


def _add_catalog_source_markers(ax, wcs, nx, ny, catalog_sources,
                                marker=None, labels=True, color=None):
    """Overlay cached Tycho-2/Simbad source positions.

    ``marker``/``color`` override the per-catalogue style (e.g. a label-less
    ``'+'`` on a data panel to check alignment against the fitted positions);
    ``labels=False`` suppresses the name text.
    """
    styles = {
        'Tycho-2': dict(color='0.65', marker='o', zorder=8),
        'Simbad': dict(color='white', marker='+', zorder=10),
    }

    def draw_priority(src):
        catalog = str(src.get('catalog'))
        if catalog == 'Simbad':
            return 2
        if catalog == 'Tycho-2':
            return 1
        return 0

    for src in sorted(catalog_sources, key=draw_priority):
        try:
            ra = float(src['ra'])
            dec = float(src['dec'])
            x, y = wcs.wcs_world2pix([[ra, dec]], 0)[0]
        except Exception:
            continue
        if not (-0.5 <= x <= nx - 0.5 and -0.5 <= y <= ny - 0.5):
            continue

        style = styles.get(str(src.get('catalog')),
                           dict(color='cyan', marker='o', zorder=7))
        mk = marker or style['marker']
        col = color or style['color']
        ax.plot(x, y, mk, color=col, alpha=0.3,
                ms=4.5, mew=0.9, mfc='none', zorder=style['zorder'])
        if labels:
            label = str(src.get('label') or src.get('source_id') or '')
            if label:
                ax.text(x + 1.0, y + 1.0, label,
                        fontsize=5.0, color=col,
                        ha='left', va='bottom', zorder=style['zorder'] + 1,
                        bbox=dict(facecolor='black', alpha=0.35,
                                  pad=0.7, edgecolor='none'))


def _add_contours(ax, resid):
    """±2/3σ contours on the residuals panel."""
    try:
        safe = np.where(np.isfinite(resid), resid, 0.0)
        ax.contour(safe, levels=[2, 3],   colors=['gold', 'red'],        linewidths=0.7)
        ax.contour(safe, levels=[-3, -2], colors=['royalblue', 'cyan'],  linewidths=0.7)
    except Exception:
        pass
