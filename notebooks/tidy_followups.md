# Tidy-up follow-ups (deferred from the structural pass)

The structural/mechanical tidy is done (see what was applied at the bottom). The
items below were deliberately deferred because they change what an analysis
*does* — restructures, new plots, notebook merges, reorderings — and need to be
developed against the live databases (and ideally re-run). Grouped by notebook.
Tick as you go.

## Cross-cutting
- [x] **Merge `gaspar_comparison` + `hppsc_calibration`** → DONE:
  `external_catalog_comparison.ipynb` (shared per-band adopted-flux-ratio plotter
  coloured by PSF/aperture; HPPSC 3 bands → `hppsc_flux.pdf`, Gáspár 100µm →
  `gaspar_flux.pdf`; Gáspár confusion-crosstab/deblends/largest-discrepancies
  kept). Originals archived to `archive/notebooks/`. Validated (runs clean, both
  paper figures regenerated). Paper `fig:hppsc` caption updated to match.
  (The Gáspár MIPS-70 aside was dropped per your `[x]`, not folded in.)
- [ ] **Replace non-diagnostic printed dataframes with plots** across notebooks.
  Keep printed tables only where the point is to look up the specific sources
  flagged for some reason (e.g. largest offsets, outliers, deblends).
- [ ] **Stop saving the figures not used by the paper** (optional, later): see the
  "generated but NOT in paper" list in `notebooks.md` — `field_consistency`,
  `field_hppsc`, `idl_eef`, `idl_position`, `ideal_snr`, `ideal_fluxdist`,
  `hppsc_position`, `psf_aper_oneone`, `mips_corrections`, `mips_snr`,
  `startpos_*`, etc.

## aperture_error_diagnostics
- [x] Added a per-band population scatter of `rand_e_aper` for converged vs
  `bg_nonconverge` ObsIDs (via `aggregate_fitlogs`, 53/2284 ObsIDs flagged), noting
  `bg_nonconverge` is recorded in the fit logs but not used downstream. Validated.

## gaspar_comparison / hppsc_calibration  → merged into external_catalog_comparison
- [x] Delete the Gáspár "Aside: PACS 70 vs MIPS 70" + `clean_mips70` (dropped).
- [x] Delete HPPSC Summary-statistics + Position-stats printed-table cells.
- [x] Delete HPPSC Position-comparisons cell (`hppsc_position.pdf`, not in paper).
- [x] Flux-ratio plot: now shows the adopted flux vs catalogue, coloured by
  PSF/aperture (in the merged notebook).
- [x] Deblend table "survey" column clarified: it is the Gáspár VizieR field `S`
  (survey membership, `D`/`Db`), **not** a binary/blend flag — so the proposed
  blend-match plot does not apply. Noted in the notebook.

## ideal_uncertainties
- [x] Removed the four-source injection mode from `run_error_test`; all error
  tests now use one isolated source at the off-centre test position.
- [x] Removed the bg-off conditions; the notebook now runs only the clipped-median
  {wander, fixed} runs (background-off comparison noted as living in the IDL
  notebook). Flux-distribution plot reframed as wander-vs-fixed. Validated.
- [x] Audited uncertainty scaling: preserve raw `e_flux`, create explicit
  `flux_corrected` and `e_flux_corrected` columns using the same PSF-to-aperture
  factor, and assert that the correction leaves PSF S/N unchanged. Updated the
  stale four-condition and aperture-rescaling text; no HPPSC dependency existed.
- [x] Restrict the wandering/fixed comparison to the common `(ObsId, wav)` set
  and report any mismatch, while leaving all primary map-quality selection in
  `run_error_test.py`.

## mips24_calibration
- [x] Restructured to compare the **merged final flux** vs MIPS prediction
  (replacing the correction-factor framing); Gáspár-24µm robustness presented the
  same way. Residual/uncertainty check now uses the merged adopted flux+error
  (paper `fig:mips`). Validated. Paper §abscal updated: 100µm ratio 1.018 (was
  1.015), Gáspár 1.021 (was 1.010, n=74), intrinsic k≈2% (was 4%), σ_z≈0.9/1.0/0.7.
- [x] Removed the ratio-summary + correction-factors (`mips_corrections.pdf`)
  cells and interpretation/correction-factor language.
- [x] Fix the pre-existing doc/code mismatch: intro now says `classification_flag
  in (3,4)` / `within 4 arcsec`, matching the code.

## position_diagnostics
- [x] Prune the now-dead Tycho2/2MASS branches in `simplify_catalog_name`
  (fallback removed 2026-06-13). DONE.
- [x] Review the image-centre comparison and the direct coord-kind scatter
  sections — likely superseded by the separation-vs-proper-motion figure; trim if
  the start-coordinate decision is settled. Decide to leave, can be good to
  show the same thing different ways.

## psf_aperture_scaling
- [x] Re-derive the PSF→aperture factor after the catalogue is regenerated with
  the `clipped-median` background default, and finalise
  `psf_calibration.PSF_APER_CORRECTION` from it (currently 1.19/1.18/1.16).
  New values derived, this time as median rather than based on high SNR.
- [x] `psf_aper_oneone.pdf` not used in the paper — stopped saving it (kept the
  cell; its `slopes` dict feeds the ratio summary downstream).

## uncertainties_in_field
- [x] Reordered: setup → programmes → error estimation (consistency, sqrt(chisq),
  error-vs-coverage, single-coverage injection,
  std-vs-coverage). The cirrus maps and `bg_var_flag` derivation were later moved
  to `background_variation.ipynb`; all HPPSC setup and comparisons were removed.
- [x] Trimmed: removed the coverage-range test (`field_covrange`) and the (A)
  scatter + (C) heatmap; kept (B) `field_stdcov`.
- [x] Removed the later `R<0.9` injection-map cut: it selected on an uncertainty
  being tested and removed 7/30/42% of otherwise usable 70/100/160-µm maps.
  Injection maps now use the common `run_error_test.py` cleanliness criteria;
  finite positive coverage is the only notebook-level validity requirement.
- [x] `PSF_APER_CORRECTION` sourced from `nbtools.PSF_APER_CORRECTION`.
- [x] Put PSF-fit fluxes, residuals, and `e_flux` onto the EEF-corrected aperture
  scale before comparing them with `rand_e_aper`. Ratio-based background
  diagnostics remain in `background_variation.ipynb`, not this selection.
- [x] Resolve the open `TODO(export)` about applying scaling to aperture-adopted
  sources (logic change — now not TODO - decided not to do it).

## src/
- [x] **download.py** — DONE: now populates the SQLite `AllFits` table in
  `databases/herscheldb.sqlite` directly (creates it via `ALLFITS_SCHEMA` if
  missing; `no` INTEGER PK auto-assigns so runs append incrementally). Dropped
  `import mysql.connector`; `insert_allfits` uses a parameterised sqlite insert
  with double-quoted identifiers (handles the hyphenated `date-obs` column, the
  comma-joined level-2.5 OBSID, and apostrophes in `object`); dup-check uses
  `obsid LIKE ?`. The HSA acquisition path (TAP query, AIO download, header
  parsing) is unchanged. Validated offline against a temp DB (schema, comma-OBSID
  round-trip, apostrophe, hyphen column, auto-`no`, dup-check LIKE, idempotent
  schema); not re-run against the HSA (no re-download needed).
- [x] **run_notebooks.py** — **KEEP** (decision): it is the documented notebook
  executor with useful error-reporting and nothing imports it; no nbconvert
  migration.

---

## Already applied in the structural pass (for reference)
- Helpers consolidated into `nbtools` (`nmad`, `rsig`, `angular_sep_arcsec`,
  `pct_diff`, `flux_snr`, `rolling_median`) + constants (`COLOR_CORRECTION`,
  `MIPS_EFF_WAV`, `SAMPLE_FLAGS`, `sample` column alongside `focus`). Notebooks now
  import these instead of redefining them.
- Removed paper-section / `paper_plan` cross-references from notebook prose;
  intro cells made self-contained; "focus sample/stars/targets" prose → "the
  {1,3} sample" (the `.focus` column kept in code via a back-compat alias).
- Deleted dead cells: empty trailing cells (ideal/mips24/paper_figures/fitinspector),
  the `ideal_uncertainties` "Provisional conclusions" stub, the
  `position_diagnostics` raw-dataframe debug dump, the `aperture_error_diagnostics`
  "What to look for" guide; removed the stale commented DB path / IDL-appendix note.
- Conclusions cells migrated into `paper_plan.md` (S2 updated to the 1.2″
  radial-RMS + mission-evolution result; S3.1 clipped-median caveat; S3.2
  sqrt(chisq/dof) verdict; A.1 EEF large-aperture note) and removed from the
  notebooks.
- `injection_tests.ipynb` (obsoleted) and `psf_image_comparison.ipynb` (IDL-parity
  diagnostic) staged in `archive/notebooks/`; `match_hppsc_simbad.py` moved to
  `archive/one_off_scripts/`.
- All figure-export (`savefig` to `paper/figures/`) blocks verified intact.
