"""Adopted PSF flux calibration — the rules that turn fits into adopted fluxes.

Dependency-free (stdlib only) so every consumer imports the *same* rule, whether
it is a pandas-heavy notebook (via ``nbtools``) or the lightweight catalogue
exporter (``export_psffitting_python``).

The numbers these rules use (``PSF_APER_CORRECTION``, ``BG_VAR_FLAG_THRESHOLDS``)
now live in :mod:`config`, the single store for all critical pipeline numbers;
they are re-exported here for back-compat so existing
``from psf_calibration import PSF_APER_CORRECTION`` imports keep working.

The PSF fit reports ``flux_uncorrected`` (Jy) on its own scale; aperture
photometry reports ``apflux_corrected`` (Jy) already on the EEF-corrected
aperture scale. To put everything on one scale we multiply PSF fluxes by the
adopted per-band factor (``PSF_APER_CORRECTION``), derived in the
``psf_aperture_scaling`` notebook and cross-checked by the empty-field slope in
the ``ideal_uncertainties`` notebook.
"""

from __future__ import annotations

# Numbers live in config (the single store); re-exported here for back-compat.
from config import PSF_APER_CORRECTION, BG_VAR_FLAG_THRESHOLDS  # noqa: F401


def psf_aper_factor(wav) -> float:
    """Adopted PSF->aperture factor for a band (1.0 for unknown bands)."""
    return PSF_APER_CORRECTION.get(int(round(float(wav))), 1.0)


def bg_var_flag(rand_e_aper, e_flux):
    """Graded background-variation flag (0/1/2) from R = rand_e_aper / e_flux.

    Returns None when either error is missing or non-positive. A high ratio means
    the random-aperture noise (sensitive to diffuse background structure) far
    exceeds the PSF formal error, marking clear background variation in the field.
    """
    try:
        r = float(rand_e_aper) / float(e_flux)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    if not (r > 0):
        return None
    lo, hi = BG_VAR_FLAG_THRESHOLDS
    if r >= hi:
        return 2
    if r >= lo:
        return 1
    return 0


def adopted_source_flux(
    wav,
    flux_uncorrected,
    apflux_corrected,
    e_flux,
    rand_e_aper,
    aperture_override: bool = False,
):
    """Return ``(flux, error, kind, factor)`` on the aperture flux scale.

    Flux rule: leave fluxes as they come from the aperture
    correction, and bring PSF fluxes onto that scale.

    Adopted flux+error rule (FINAL). The flux estimator and its
    uncertainty are chosen together by aperture:

    - **Point sources (default aperture):** the PSF fit flux, scaled by the band
      factor, with the PSF formal error ``e_flux`` scaled by the same factor.
      ``e_flux`` is the validated uncertainty -- the empty-field test gives a unit
      Gaussian SNR, and the detected-source injection test shows the
      recovered scatter approaches ``e_flux`` at the faint end where it matters
      (``field_injection`` fig.). Using ``e_flux`` for all point sources (rather
      than switching to ``rand_e_aper`` above some SNR) minimises spurious
      detections from the wandering fit; well-detected point sources are already
      high-SNR so the small error tightening is not worth it.
    - **Larger apertures (``aperture_override``; resolved sources):** the
      EEF-corrected aperture flux and its random-aperture error ``rand_e_aper``.
      For resolved/well-detected sources the injection test shows ``rand_e_aper``
      is the better (less conservative) error; a source resolved enough to need a
      larger aperture is by construction out of the low-SNR wander regime.

    ``None`` inputs propagate to ``None`` so missing measurements stay missing.
    """
    factor = psf_aper_factor(wav)
    if aperture_override:
        return apflux_corrected, rand_e_aper, "aperture", factor
    flux = None if flux_uncorrected is None else float(flux_uncorrected) * factor
    err = None if e_flux is None else float(e_flux) * factor
    return flux, err, "psf", factor
