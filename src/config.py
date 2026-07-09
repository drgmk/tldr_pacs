"""Critical pipeline & analysis numbers --- the single place to find them.

Every "magic number" that the photometry pipeline, the catalogue exporter, and
the validation notebooks all need to agree on lives here, with a comment saying
what it is and where it was derived. Change a number once, here, and every
consumer follows.

Dependency-free (stdlib only) on purpose, so it can be imported by anything: the
heavy pandas notebooks (via ``nbtools``), the photometry core
(``psf_photometry``), the pipeline driver (``run_psf_pipeline``), and the
lightweight catalogue exporter (``export_psffitting_python``) all import the
*same* objects rather than redefining them.

The paper mirrors these in ``paper/values.tex`` (source-stored constants copied
verbatim); keep the two in sync when a number is finalised.

Triplet/dict keys are PACS/SPIRE band wavelengths in um.
"""

from __future__ import annotations

import os
from pathlib import Path

# --- Filesystem paths ------------------------------------------------------

# The single place every stage resolves data locations from. Anything
# machine-specific goes here (and can be overridden by an environment variable
# for portability); no other module should hard-code an absolute path.

# Repository root. This file lives at <repo>/src/config.py.
REPO_ROOT = Path(__file__).resolve().parent.parent

# SQLite science database shared by every stage (also mirrored as
# db_access.DEFAULT_DB, which is the canonical accessor default).
DB_PATH = REPO_ROOT / 'databases' / 'herscheldb.sqlite'

# Root of the Herschel Science Archive data tree on disk. Set the
# HERSCHEL_DATA_ROOT env var to relocate the whole tree on another machine.
HERSCHEL_DATA_ROOT = Path(os.environ.get(
    'HERSCHEL_DATA_ROOT', '/Users/grant/astro/data/herschel/herschel-archive'))

# Downloaded Level-2/2.5 PACS scan maps (download.py output). The photometry
# core reads maps back from here in an obsid-pair sub-directory layout.
DATA_ROOT = HERSCHEL_DATA_ROOT / 'auto'

# Pipeline products (per-obsid fitstate pickles, diagnostic PNGs, JSON fit logs)
# go to a folder that mirrors the fit's DB result table, so the on-disk folder
# name always encodes the configuration (map product + background region + DC) —
# no more static 'psffitting_hsa' whose name didn't match its table. The pipeline
# derives this per run from its results-table (see run_psf_pipeline); pass
# --output to override.
def psf_output_dir(results_table: str) -> Path:
    """Product directory for a fit configuration: HERSCHEL_DATA_ROOT/<table>."""
    return HERSCHEL_DATA_ROOT / results_table


# Adopted science product (the psffitting_python view points at this table). Must
# match db_access.psf_results_table_for_product('jsmap', 'annulus', True). Used as
# the fallback product dir for programmatic calls that don't derive their own.
PSF_DEFAULT_TABLE = 'tldr_pacs_jsmap_annulus_dc'
PSF_OUTPUT_DIR = psf_output_dir(PSF_DEFAULT_TABLE)

# All PSF/beam calibration now lives inside the repo at <repo>/data/beams (the
# per-reduction PACS beams from build_beams.py + the empirical SPIRE models); see
# psf_photometry.BEAM_DIR. There is deliberately no external template dir.

# --- Bands & map geometry --------------------------------------------------

# The three PACS bands the analysis works in.
WAVS = (70, 100, 160)

# Nominal map pixel scales (arcsec/pixel) for the HSA maps used by the pipeline.
# PACS 70/100 are both 1.6"/pix. Used to estimate crop size before loading.
PIXEL_SCALE = {70: 1.6, 100: 1.6, 160: 3.2, 250: 6.0, 350: 10.0, 500: 14.0}

# Default photometric aperture radii (arcsec) per band. PACS values are the
# standard radii used for the EEF-corrected aperture flux; SPIRE included for
# completeness. The notebooks use the PACS subset (see nbtools.DEFAULT_APRAD).
DEFAULT_APRAD = {70: 4.0, 100: 5.0, 160: 8.0, 250: 22.0, 350: 30.0, 500: 42.0}

# Max PSF position offset from the catalogue start, per axis (arcsec): the fit
# "wander box" half-width. 3.2" = 2 px at the 1.6"/px PACS scale. Shared by the
# pipeline, the error test, and the fit inspector.
POS_LIMIT_ARCSEC = 3.2

# --- Annulus sky background (--background annulus) --------------------------

# Inner/outer radii (arcsec) of the per-source sky annulus, per band, used only
# by the `annulus` background option. The inner radius must clear the source
# (bright resolved disks reach ~20"); the outer radius sets how much sky is
# sampled. This is a LOCAL sky measured per source at aperture time (Path A) --
# it does not change the PSF fit, which keeps using the clipped-median crop
# scalar. Wider radii at 160um match the coarser beam/pixels.
# 2026-07-04: 160um outer/inner widened 25-35" -> 30-40" so the annulus clears the
# fuller JScanam-beam skirt (real 160 skirt reaches ~30"). Effect on the bright-
# calibrator agreement is marginal (aperture/model 0.9950 -> 0.9961), but it is
# marginally better and more consistent with the new beam. See [[jsmap-beams]].
ANNULUS_RADII = {70: (20.0, 30.0), 100: (20.0, 30.0), 160: (30.0, 40.0)}

# The sky annulus must sit OUTSIDE the photometric aperture, or it measures the
# source itself as sky (fatal for the large manual apertures on resolved disks,
# e.g. Vega's 50"). When the configured inner radius is not at least this far
# beyond the aperture edge, the annulus is pushed out to (aprad + this gap),
# keeping the configured width. Set the config radii for the common small
# apertures; this guard handles the big-aperture disks automatically.
ANNULUS_APERTURE_GAP = 5.0

# A pixel within this many arcsec of ANOTHER source's fitted position is dropped
# from an annulus, so a neighbour's flux is never mistaken for sky (belt-and-
# braces on top of the neighbour-model subtraction the aperture already does).
ANNULUS_NEIGHBOUR_EXCLUDE = 12.0

# Minimum number of surviving annulus pixels for a robust sky estimate; below
# this the source falls back to no extra (annulus) subtraction and keeps the
# clipped-median crop scalar only.
ANNULUS_MIN_PIX = 30

# --- PSF flux calibration (psf_aperture_scaling; cross-checked ideal_uncertainties) ---

# Multiply PSF fluxes by these to land on the EEF-corrected aperture flux scale.
# The PSF fit reports flux_uncorrected (Jy) on its own scale; aperture photometry
# reports apflux_corrected (Jy) already on the EEF-corrected aperture scale.
# Re-derived 2026-07-05 from tldr_pacs_jsmap_annulus_dc (point sources, aperture
# S/N > 20) after switching to the JScanam-derived beam (build_beams.py): the beam
# change shifts the *uncorrected* PSF flux by +1.5/+1.6/-2.8% (70/100/160), so this
# scalar (= 1/median(PSF/aperture)) moves the opposite way to keep the final PSF flux
# on the aperture scale. Previous {70:1.121,100:1.147,160:1.081} were on the HPF-beam
# PSF scale (which itself followed the 2026-07-04 pixfrac-0.1 EEF fix; the pre-EEF
# values were {70:1.175,100:1.184,160:1.143}). See [[jsmap-beams]].
PSF_APER_CORRECTION = {70: 1.107, 100: 1.129, 160: 1.108}

# --- Background-variation flag (background_variation) ----------------------

# Graded background-variation flag (0/1/2) from R = rand_e_aper / e_flux. The
# random-aperture error captures diffuse background structure (cirrus) the PSF
# formal error does not, so their ratio is an objective field-structure
# diagnostic. Clean fields sit at R ~ 0.75-0.85 (p95 <~ 1.3); cirrus pushes R > 1.
# Graded to mirror the visual cirrus_*_flag. Tracks diffuse cirrus, NOT point-
# source confusion (random apertures avoid sources).
BG_VAR_FLAG_THRESHOLDS = (1.5, 2.5)  # R >= 1.5 -> 1 (moderate); R >= 2.5 -> 2 (strong)

# Noise inflation factor: PACS images have correlated noise from drizzling, so
# the formal least-squares uncertainty is underestimated by this factor.
# this is the factor calculated in Kennedy+12 (99 Her)
NOISEFAC_PACS = 3.57
NOISEFAC_SPIRE = 1.0

# --- Fit quality -----------------------------------------------------------

# Reduced chi-square above this flags a likely-problematic fit in the per-target
# log (PSF mismatch on bright sources, near-zero-error pixels, etc.). Median
# chisq_dof across the sample is ~1.3 with a long tail, so this is deliberately loose.
CHISQ_DOF_WARN = 5.0

# --- Sample selection ------------------------------------------------------

# The analysis sample = classification_flag in {1, 3} (debris disks + photospheres).
# All figures and quoted statistics use this sample unless stated otherwise.
SAMPLE_FLAGS = (1, 3)

# --- Cross-instrument photometry (mips24_calibration) ----------------------

# PACS colour corrections: divide the pipeline's quoted (filter-integrated) flux
# by these to get a monochromatic flux for comparison with model SEDs / MIPS.
# PICC-ME-TN-038; warm-photosphere (Rayleigh-Jeans) column.
# COLOR_CORRECTION = {70: 1.016, 100: 1.033, 160: 1.074}
# derived with sdf, unclear why different, but these give better agreement
# with the calibrators
COLOR_CORRECTION = {70: 1.0143, 100: 1.0291, 160: 1.0565}

# MIPS 24 um effective wavelength (um); MIPS itself needs ~no colour correction
# (<1%) for warm stars.
MIPS_EFF_WAV = 23.675
