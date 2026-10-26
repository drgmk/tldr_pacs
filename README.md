# Herschel PACS PSF-fitting catalogue (`tldr_pacs`)

Pipeline and analysis for the PACS PSF-fitting catalogue.

Herschel Docs: https://www.cosmos.esa.int/web/herschel/legacy-documentation

## Layout — what everything is and where it comes from

Reproduction model: **one root needs human review** — `herscheldb.sqlite` (the
PSF fits + classifications, produced by `run_psf_pipeline` then curated in the
fitinspector). A handful of **external/static inputs** are downloaded or supplied
once. **Everything else is generated** from those by a named script or notebook.

Legend: **[ROOT]** by-hand source · **[INPUT]** external/static, kept
as-is (not generated here) · **[made: …]** regenerable, run the given command ·
**[lib]** imported code, produces nothing on its own · **[local-only]** kept
locally but excluded from the public repo (see `.gitignore`).

```
tldr_pacs/
├── archive/                      [local-only] history etc.
├── src/                          Python modules, flat (library + CLI). Table below.
├── notebooks/                    analysis/paper notebooks; each writes paper/figures/*.
│                                 [made: python src/run_notebooks.py notebooks/*.ipynb]
├── tests/                        pytest suite  [made: python -m pytest tests/]
├── web/                          static catalogue/product publisher; see web/README.md
├── data/                         STATIC INPUTS (not generated)
│   ├── EEF_{blu,grn,red}_20.txt  [INPUT] PACS encircled-energy curves (PICC-ME-TN-033 v2.0)
│   └── programs.txt              [INPUT] Herschel programme list
├── databases/
│   ├── herscheldb.sqlite         [ROOT] science DB: fits, review, classifications +
│   │                             external-catalogue caches. Per-table origins below.
│   ├── comparisons.sqlite        [made: match_hppsc_to_psf.py; match_hppsc_v2_to_psf.py;
│   │                             match_gaspar_to_psf.py; match_hppsc_simbad.py]
│   ├── external/                 [local-only] third-party catalogues, omitted due to large size
│   └── validation/
│       ├── errtest_bg.sqlite             [made: run_error_test.py … (FITS)]  see below
│       ├── errtest_fixed_bg.sqlite       [made: run_error_test.py … (FITS)]
│       ├── errtest_levels_all.sqlite     [made: run_error_test.py … (FITS)]
│       └── herscheldb_idltest.sqlite     [made: build_idltest_db.py (+run_psf_pipeline
│                                         variants; FITS)]  IDL comparison (idl_comparison.ipynb)
├── paper/                        [local-only] paper writing and figures
├── products/                     final catalogues (git-shipped)
│   ├── tldr_pacs.{csv,sql}                [made: export_merged_catalog.py]  merged, 1/source/band
│   ├── tldr_pacs_all_sources.{csv,sql}    [made: export_psffitting_python.py]  full per-fit
│   └── tldr_pacs_simbad_ids.{csv,sql}     [made: export_simbad_id_lookup.py]  Simbad-ID lookup
└── conftest.py                   For pytest
```

### `src/` modules

Artifact-producing entry points (CLI; run by file path):

| Module | Produces |
|--------|----------|
| `run_psf_pipeline.py` | Fits → the concrete `tldr_pacs_*` table for the config + a per-fit pickle/PDF tree written to a folder **mirroring that table name** (both auto-derived; `--results-table`/`--output` override). `--map-product {hpf,jsmap}` (default `jsmap`, the JScanam maps; needs `alt_maps`). The beam set defaults to match the map (`--beams {jsmap,hpf,uni}` overrides: each reduction has its own repo beam from `build_beams.py`). Use `--all --missing-only` after new downloads to fit only AllFits map groups with no rows yet in the selected result table. |
| `build_beams.py` | `data/beams/{jsmap,hpf,uni}_beam_{70,100,160}.fits` — empirical PACS beams, one per reduction, co-added from α Tau + α Boo calibrator maps of that reduction (de-rotated to a common scan frame). `jsmap` is the default the fitter uses. `--product`/`--wav` subset; `--figure` writes a construction figure per product. All beams (+ the empirical SPIRE models) now live in `data/beams`, so no external template dir (`PSF_DIR`) is needed. |
| `catalog_alt_maps.py` | `alt_maps` — JScanam sibling-map paths per (obsid, wav), found on disk from the HSA tars `download.py` already extracted. |
| `select_map_product.py` | Points the `psffitting_python` **view** at any selectable table (`--product`/`--status`): base `hpf`/`jsmap` or the DC variants `hpf-annulus-dc`/`jsmap-annulus-dc`. Everything reading the view follows (incl. `mips24_calibration`). Migrates the legacy table to the HPF base on first run. |
| `fit_inspector.py` | Interactive review → `psf_offset`/`psf_ap`/`psf_extra`, classification & review flags. |
| `regenerate_products.py` | Re-renders per-fit diagnostic PDFs from pickles (no re-fit). |
| `cache_external_catalogs.py` | `simbad_sources`, `tycho2_sources`, `external_catalog_queries`, plus a post-cache sync of fitted sources into `psf_source_simbad` (per-field cone-search caches in the main DB for confusion flags — not bulk reference tables). The `psf_source_simbad` sync defaults to the current `psffitting_python` view; use `--results-table` to target a concrete fit table, `--sync-only` to repair matches from the existing cache without network queries, or `--no-sync-psf-source-simbad` to disable it. |
| `cache_vizier.py` | `external/vizier.sqlite` — every VizieR reference catalogue in one DB: HPPSC v1 (`VIII/106`) `HPPSC_0*_v1`, HPPSC v2 (`J/A+A/688/A203`) `HPPSC_0*_v2`, Rieke `rieke05`, Engelbracht `engelbracht_table5/7`, Gáspár `gaspar_debris_dunes`. `--only <cat>` rebuilds one. |
| `ingest_sed_results.py` | `psf_sed_summary` from `paper/tldr_pacs.xml`. |
| `ingest_debris_fulldepth.py` | `external/debris_fulldepth.sqlite` from the DEBRIS final-results dump. |
| `ingest_debris_psffitting.py` | `external/debris_psffitting.sqlite` from the raw DEBRIS per-obs PSF-fitting dump (uncorrected PSF + aperture flux; `--verify` checks vs full-depth). |
| `match_hppsc_to_psf.py`, `match_hppsc_v2_to_psf.py`, `match_gaspar_to_psf.py`, `match_hppsc_simbad.py` | tables in `comparisons.sqlite` (`match_hppsc_v2` is positional, not ObsId-restricted). |
| `export_merged_catalog.py`, `export_psffitting_python.py` | `products/tldr_pacs.{csv,sql}` and `products/tldr_pacs_all_sources.{csv,sql}`. |
| `export_simbad_id_lookup.py` | `products/tldr_pacs_simbad_ids.{csv,sql}` — one row per `(tldr_pacs_name, simbad_id)` alias, built from the public merged source list and Simbad TAP `ident` aliases. |
| `run_error_test.py` | `validation/errtest*.sqlite` (FITS). `--map-product {hpf,jsmap}` + `--background {crop,annulus,none}` + `--no-fit-dc` run the blank-field test for a given product/background (point `--output-dir` at that run's fitstates); the DC term is fit by default as the pipeline does. |
| `build_idltest_db.py` | assembles `validation/herscheldb_idltest.sqlite`. |
| `convert_to_sqlite.py` | imports the legacy MySQL dump → `AllFits`, `programs`, … |
| `backfill_large_offset_flag.py` | back-fills `psf_observation_review.large_offset_flag`. |
| `run_notebooks.py` | executes notebooks in place (→ `paper/figures/*`). |
| `aggregate_fitlogs.py` | summarises the per-fit `*-fitlog.json` files. |

Libraries (imported, no artifacts): `config.py` (single store of critical
numbers), `db_access.py`, `psf_photometry.py`, `psf_calibration.py`,
`catalog_positions.py`, `diagnostics.py`, `fit_logging.py`, `download.py`,
`nbtools.py` (notebook helpers), `idl_assumption_comparison.py` (analysis).

### Notebooks

One notebook per paper section; `run_notebooks.py` runs them in place and each
writes its figures to `paper/figures/`. Inputs: all read `herscheldb.sqlite`;
`external_catalog_comparison`/`mips24_calibration` also read `comparisons.sqlite`
+ the external catalogues; `idl_comparison` reads `validation/herscheldb_idltest`;
the `*uncertainties*` pair read `validation/errtest*`; `paper_figures` also reads
`paper/tldr_pacs.xml`. Several resolve Simbad/VizieR live (network). `fitinspector`
is the interactive review tool (no figures). `map_product_comparison` compares HPF
vs JScanam fluxes per wav (reads `psffitting_python` + `tldr_pacs_jsmap_annulus_nodc`).
`calibrator_flux_check` compares
the catalogue flux (PSF and aperture) of five bright FIR calibrator giants against
model photosphere fluxes, per band (an absolute-scale / PSF_APER_CORRECTION check).

## Running

- **Scripts** — run by file path; Python puts `src/` on the path automatically:
  ```
  python src/run_psf_pipeline.py --all
  python src/regenerate_products.py              # re-render diagnostic PDFs from pickles (no re-fit)
  python src/export_merged_catalog.py            # writes products/tldr_pacs.*
  python src/export_psffitting_python.py         # writes products/tldr_pacs_all_sources.*
  python src/export_simbad_id_lookup.py          # writes products/tldr_pacs_simbad_ids.* (network: Simbad TAP)
  python src/cache_vizier.py                     # rebuild the VizieR reference cache
  python src/run_notebooks.py notebooks/*.ipynb  # execute the notebook series
  ```
  The sky handling is two independent knobs. `run_psf_pipeline.py --background`
  chooses the region: `crop` (whole-crop clipped-median scalar for fit + aperture),
  `annulus` (default; per-source local sky in a robust, neighbour-excluding annulus
  for the aperture; the fit keeps the clipped-median scalar unless a DC term is
  fit), or `none` (IDL repro). The fit floats a per-wavelength DC over a disk of
  radius r_out around the sources by default (a crop-size-independent local sky);
  `--no-fit-dc` turns that off and pre-subtracts a scalar instead. The adopted
  product is the default `--background annulus` with the DC on. Annulus radii are
  `config.ANNULUS_RADII` (per band), overridable with
  `--annulus-inner/--annulus-outer`; they are auto-pushed outside large manual
  apertures (see `ANNULUS_APERTURE_GAP`) and drawn faintly on the diagnostic PDFs.
- **Tests** — `python -m pytest tests/` from the repo root (the root
  `conftest.py` adds `src/` to the path).
- **Notebooks** — open from `notebooks/`; the first cell hops to the repo root
  and adds `src/` to `sys.path`, so `import nbtools` etc. work and the DBs resolve
  under `databases/`.
- **Archived scripts** — run with `src/` on the path, e.g.
  `PYTHONPATH=src python archive/idl_import/prepare_herschel_db.py`.

### Catalogue products

`products/tldr_pacs.{csv,sql}` is the primary public catalogue: one merged,
adopted flux per `(Simbad source, wavelength)` for the focus sample
(`classification_flag` 1 and 3 by default). `products/tldr_pacs_all_sources.*`
is the complete per-fit table: one row per `(obsid, fitted-source name,
wavelength)`, including unvetted/background sources and repeats.

`products/tldr_pacs_simbad_ids.{csv,sql}` is an identifier lookup table for the
primary public catalogue. It has one row per alias returned by Simbad for a
published TLDR PACS source:

| Column | Meaning |
|--------|---------|
| `tldr_pacs_name` | The source key used in `tldr_pacs.simbad_name`. |
| `simbad_main_id` | Simbad's current main identifier for the object. |
| `simbad_id` | One Simbad identifier/alias associated with that same object. |
| `is_tldr_pacs_name` | 1 when `simbad_id` is exactly the TLDR PACS source name. |
| `is_main_id` | 1 when `simbad_id` is Simbad's current main identifier. |

The lookup exporter builds its source list with the same merge logic as
`export_merged_catalog.py`, then refreshes aliases with batched Simbad TAP
queries against the `ident` table. This means names such as HD, HIP, Gaia, 2MASS,
WISE, TIC, and other Simbad cross-identifiers can be joined back to the TLDR PACS
source. Use `--tap never` only for offline testing; the local `simbad_sources`
cache is sparse for aliases and gives a much less complete lookup.

### Web publication

`web/build.py` generates a stand-alone static catalogue browser and versioned
`manifest.json` from the three exported CSVs and a configurable pipeline-product
root. It creates canonical OBSID pages (preserving all fitted sources), merged
source pages, SIMBAD-alias search and multi-OBSID diagnostic collections. Only
explicitly allow-listed diagnostics, FITS and fit logs are copied; fitstate
pickles are never published. The science DB and pipeline products are unchanged.

```bash
python web/build.py \
  --product-root /path/to/tldr_pacs_jsmap_annulus_dc \
  --output web/build/release-1 --base-url /herschel/
python -m pytest web/test_publication.py
```

The output must be a new directory. It can be copied to Apache or opened locally
at `index.html`. The [web documentation](web/README.md) describes preview options,
stable URL patterns, checksums, the manifest v1 downstream contract, flux/error
and quality-flag semantics, and deployment. No hosted service is required.

### Rebuild order (from `herscheldb.sqlite`)

Given the **[ROOT]** science DB (`herscheldb.sqlite` — the fits + classifications;
see the reproduction model above) plus the committed code and static
**[INPUT]** files, everything else regenerates in this order. Steps 1–4 are cheap
and offline-ish (a few need Simbad/VizieR); step 5 needs the FITS archive; step 6
consumes the outputs of 1–5. Run from the repo root in the `herschel-psf` env.

0. **Acquisition (only if rebuilding `AllFits` from scratch):**
   `python src/download.py` — queries the HSA and populates the `AllFits` table
   directly in `herscheldb.sqlite` (creates it if missing). Not part of a normal
   rebuild — `AllFits` already lives in the science DB.
1. **Network caches:** `cache_external_catalogs.py --all --footprint`
   (Simbad/Tycho-2 → `herscheldb.sqlite`, per-field confusion caches, then
   fitted-source cross-matches → `psf_source_simbad`) and
   `cache_vizier.py` (every VizieR reference catalogue → `external/vizier.sqlite`).
   All hit the network; run a full `--all` catalogue rebuild against a scratch
   copy, not the root DB. See "Rebuilding the external VizieR cache" below.
2. **Ingests:** `ingest_sed_results.py` (`psf_sed_summary` from
   `paper/tldr_pacs.xml`), `ingest_debris_fulldepth.py`
   (`external/debris_fulldepth.sqlite`), and `ingest_debris_psffitting.py`
   (`external/debris_psffitting.sqlite`, raw DEBRIS PSF-fitting).
3. **Comparisons** (→ `comparisons.sqlite`, reading `external/vizier.sqlite`):
   `match_hppsc_to_psf.py`, `match_hppsc_v2_to_psf.py`, `match_gaspar_to_psf.py`,
   `match_hppsc_simbad.py`.
4. **Products** (→ `products/`): `export_merged_catalog.py --format both`,
   `export_psffitting_python.py --format both`, and
   `export_simbad_id_lookup.py --format both` (network: Simbad TAP unless
   `--tap never` is used for a cache-only, less-complete lookup).
5. **Heavy — needs the FITS archive:** `run_psf_pipeline.py` (variants) writes
   `tldr_pacs_jsmap_annulus_dc` by default (JScanam map + annulus + DC, after
   `catalog_alt_maps.py`); other variants via `--map-product`/`--background`/
   `--no-fit-dc`; then
   `select_map_product.py --product jsmap-annulus-dc` (re)creates the `psffitting_python` view.
   Also → `validation/errtest*.sqlite` via `run_error_test.py` (see "Rebuilding the
   uncertainty-test databases" below); assemble
   `validation/herscheldb_idltest.sqlite` with `build_idltest_db.py`.
6. **Figures:** `run_notebooks.py notebooks/*.ipynb` — runs the notebook series
   in place, writing `paper/figures/*`. This is also the check that every paper
   figure has a live generator.

(The dependency map and per-artifact verification status live in history.md under
"Reproducibility audit".)

### Rebuilding the external VizieR cache

Every VizieR reference catalogue the analysis compares against is cached together
in one reproducible DB, `databases/external/vizier.sqlite` (one table per
catalogue/band, each with recorded provenance in a `metadata` table), built by a
single script. Rebuild from the repository root (network access required):

```bash
conda activate herschel-psf
python src/cache_vizier.py                 # rebuild every catalogue
python src/cache_vizier.py --only rieke    # rebuild just one
```

Catalogues: HPPSC v1 (`VIII/106`, Marton+2017) → `HPPSC_0*_v1`; HPPSC v2
(`J/A+A/688/A203`, Marton+2024) → `HPPSC_0*_v2`; Rieke+2005 (`J/ApJ/620/1010`)
→ `rieke05`; Engelbracht+2007 (`J/PASP/119/994`) → `engelbracht_table5/7`;
Gáspár+2013 (`J/ApJ/768/25`) → `gaspar_debris_dunes`. The HPPSC v1 catalogue is
sourced from VizieR (VIII/106) rather than the old non-reproducible bulk dump;
its row counts match the dump exactly. Tycho-2/Simbad are *not* here — those are
per-field cone-search caches written into the main DB (`cache_external_catalogs.py`)
for confusion flags, not bulk reference tables.

### Rebuilding the uncertainty-test databases

`ideal_uncertainties.ipynb` reads the two empty-field databases
`errtest_bg.sqlite` and `errtest_fixed_bg.sqlite`.
`uncertainties_in_field.ipynb` reads `errtest_levels_all.sqlite` for its
fixed-depth injection tests. Rebuild them from the repository root in the
`herschel-psf` environment:

All three builds use the same primary map criteria in `run_error_test.py`: one
fitted source, standard apertures in every available band, peak aperture flux
below 100 mJy, no cirrus/confusion review flags, and no residual pixel beyond
5σ. Galactic latitude is not used as a cleanliness proxy. The notebooks add no
ratio-based map-quality cut; `ideal_uncertainties` intersects the two ideal-run
map-band keys so wander and fixed fits are compared on identical data.

```bash
conda activate herschel-psf

# Empty field, catalogue configuration: one zero-flux source allowed to wander.
python src/run_error_test.py \
  --db databases/herscheldb.sqlite \
  --out databases/validation/errtest_bg.sqlite \
  --background crop --no-fit-dc --resid-clip 5 \
  --half 15 --pos-limit 3.2 --galactic-lat 0 \
  --flux-max-mjy 0 --workers 8

# Empty field, fixed-position limiting case.
python src/run_error_test.py \
  --db databases/herscheldb.sqlite \
  --out databases/validation/errtest_fixed_bg.sqlite \
  --background crop --no-fit-dc --resid-clip 5 \
  --half 15 --pos-limit 0.000001 --galactic-lat 0 \
  --flux-max-mjy 0 --workers 8

# One wandering source per map and flux level; levels are doubled at 160 µm.
python src/run_error_test.py \
  --db databases/herscheldb.sqlite \
  --out databases/validation/errtest_levels_all.sqlite \
  --background crop --no-fit-dc --resid-clip 5 \
  --half 15 --pos-limit 3.2 --galactic-lat 0 \
  --inject-levels 0.1,0.2,0.5,1,2,5,10,20 \
  --inject-160-scale 2 --workers 8
```

Change `--workers` to suit the machine. Fit-state files are read from the
product folder that mirrors the source table (e.g.
`…/tldr_pacs_jsmap_annulus_dc`); pass `--output-dir` if they are elsewhere. Every mode injects exactly one isolated source at the `(+half,
+half)` offset; the former multi-source square was removed because its sources
were close enough to couple the recovered photometry. Each command replaces its
output database. At completion,
`run_error_test.py` also refreshes map-level coverage from `AllFits` and the
full-map `rand_e_aper` value from the current science catalogue.

After all three database builds finish successfully, regenerate the two
dependent notebooks and their paper figures in place:

```bash
python src/run_notebooks.py \
  notebooks/ideal_uncertainties.ipynb \
  notebooks/uncertainties_in_field.ipynb
```

## Main database tables and how each is (re)produced

`databases/herscheldb.sqlite` holds only the product + what the pipeline needs.
Every table can be regenerated, either programmatically or via human review in the
fitinspector:

| Table | Origin / how to reproduce |
|-------|---------------------------|
| `psffitting_python` | The catalogue — a **view** over the `tldr_pacs_{map}_{region}_{dc}` tables; switch with `select_map_product.py --product`. Science default: `jsmap-annulus-dc`. |
| `tldr_pacs_hpf_annulus_nodc` / `tldr_pacs_jsmap_annulus_nodc` | Concrete base (no-DC) per-map-product fits, annulus sky. `run_psf_pipeline.py --all --background annulus --no-fit-dc` (HPF base via `--map-product hpf …`). Both reductions use the annulus sky and their own repo beam. |
| `tldr_pacs_hpf_annulus_dc` / `tldr_pacs_jsmap_annulus_dc` | DC-in-fit re-fits (annulus sky), same schema; the default `--background annulus` (DC on) auto-targets these. `jsmap_annulus_dc` is the adopted product. Selectable by the view (`--product hpf-annulus-dc`/`jsmap-annulus-dc`). |
| `alt_maps` | JScanam sibling-map paths per (obsid, wav), for `run_psf_pipeline --map-product`. `python src/catalog_alt_maps.py`. |
| `psf_offset` | Per-source position offsets (start positions / fitinspector). |
| `psf_ap` | Per-band aperture overrides for extended sources — set in the fitinspector. |
| `psf_extra` | Manually added extra (`…Xn`) sources — set in the fitinspector. |
| `psf_source_classification` | Classification flags — curated in the fitinspector (originally seeded from the legacy `DD_classification`, now dropped). |
| `psf_observation_review` | Cirrus / confusion / large-offset flags — curated in the fitinspector (same lineage). |
| `psf_source_simbad` | Simbad cross-match of fitted sources. `cache_external_catalogs.py` inserts missing rows and refreshes blank automatic matches from the local `simbad_sources` cache after each `--all`/`--obsid` run; `cache_external_catalogs.py --sync-only` does the same sync without catalogue queries. Use `--overwrite-psf-source-simbad` only when deliberately replacing existing matches. |
| `psf_sed_summary` | Per-source SED-fit summary. `python src/ingest_sed_results.py` (from `paper/tldr_pacs.xml`, the sdb SED-fit output). |
| `simbad_sources`, `tycho2_sources`, `external_catalog_queries` | External-catalogue caches: `python src/cache_external_catalogs.py --all --footprint` (Simbad + Tycho-2, one per-ObsID footprint region each). |
| `AllFits` | Fit-input registry (map files + FITS-header metadata). Populated by `download.py` (HSA query → downloads maps → writes rows directly to SQLite). Historically imported from the legacy DB by `convert_to_sqlite.py` (`archive/idl_import/herscheldb_2026-05-09.sql`). |
| `programs` | Programme list; mirrors `data/programs.txt`. Imported as above. |

Every table can be reproduced programmatically except `AllFits`/`programs`, which
are imports from the legacy DB dump.

Dropped during the tidy (recoverable from the mysql dump and
`archive/db_backups/herscheldb.sqlite.bak-pre-tablecleanup`): `DD_classification`,
`target_properties`, `pacs_model_batch_input` (legacy mysql resolved-fitting
tables), `ObsIDs` (obsolete legacy HSA file→obsid registry, unused by code),
`LogReport`, `resolved_config`/`resolved_fitting`, the IDL reference tables (now
only in `databases/validation/`), and two simbad backup tables.
