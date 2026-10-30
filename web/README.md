# TLDR PACS Static Publication

`build.py` publishes the three exported CSV catalogues and an explicit subset
of the pipeline's diagnostic products. It does not access SQLite, query SIMBAD,
unpickle fitstates, or change photometry. New implementation files live here;
the generated site is disposable and is not committed.

## Build

From the repository root, with Python 3.10 or newer:

```bash
python web/build.py \
  --product-root /path/to/tldr_pacs_jsmap_annulus_dc \
  --output web/build/release-1 \
  --base-url https://example.org/herschel/
```

The CSV inputs default to `products/tldr_pacs.csv`,
`products/tldr_pacs_all_sources.csv`, and `products/tldr_pacs_simbad_ids.csv`.
Override with `--catalogue`, `--all-sources`, and `--aliases`. Export these
together from the same science DB/configuration before building.

The output **must not already exist** and must be separate from the pipeline
root. Builds stage into a private temporary directory and rename into place
only on success. This prevents stale files (especially old, private products)
from leaking into a later publication. Copy the resulting directory contents
to the Apache `/herschel/` document tree, or point an Apache Alias at it.
Do not serve the pipeline directory itself. No PHP, database service, rewrite
rules, npm packages, network services, or external fonts are required.

`--base-url` accepts an absolute HTTP(S) URL, `/herschel/`, or the default empty
value. It is metadata/canonical-URL configuration; all navigation and product
links are relative so the whole publication remains relocatable. With a mount
path canonical links are site-relative; an absolute URL produces absolute
canonical links. The input filesystem root is never written into the pages or
manifest. Fit logs/FITS are copied as-is and may contain original provenance.

### Local Preview

```bash
python web/build.py \
  --product-root /path/to/tldr_pacs_jsmap_annulus_dc \
  --output web/build/preview \
  --obsids 1342223848,1342223850,1342233097
```

Open `web/build/preview/index.html` directly in a browser. Search and collections
use embedded data, not `fetch`, and therefore also work over `file://`.
`--obsids` is an optional **partial publication**, not a flux re-selection:
adopted catalogue measurements and their full contributing-OBSID provenance
remain unchanged, but only selected observation pages/products are included.
Sources record both the included `obsids` and complete `all_obsids`; partial
source pages identify the subset. Use a full build for downstream hand-off.

PSF-fit, coverage and random-aperture diagnostics are displayed as inline PNGs,
never embedded PDF viewers. Existing `*-psffit.png`, `*-full-crop-coverage.png`
and `*-random-aperture-distribution.png` files are used when present. Otherwise
`--previews auto` (default) renders the first page of each diagnostic PDF at
**300 dpi**, using Poppler `pdftoppm` or Ghostscript `gs`. Typical fit/coverage
previews are about 3,200 pixels wide, sufficient for high-density displays and
zooming. `--preview-dpi` adjusts this (72-600 dpi); `--regenerate-previews`
re-renders from the PDF even if the pipeline already supplied a PNG. This is
real PDF rasterisation, not upscaling a low-resolution bitmap. The macOS `sips`
fallback has been removed because it rendered at screen resolution.
`--preview-timeout` sets the per-PDF rendering ceiling (default 120 seconds);
shorter deployment builds can lower it without changing successfully rendered
image resolution.
The generated PNG is recorded with its checksum, parent PDF checksum, `dpi`
and `renderer`. Identical renderer/version
and inputs are needed for byte-identical previews. `--previews none` needs no
renderer: it displays any existing PNGs and provides PDF download links without
generating missing images. The previous `--previews pdf` spelling remains a
legacy alias for this download-only mode; it no longer embeds PDFs. Clicking
an image opens the full PNG; PDF downloads are separate links. Pipeline
diagnostic rendering itself is unchanged in this first implementation.
If an individual PDF times out or fails conversion, the full publication still
completes: its PDF download remains available and the manifest records the
missing preview in `missing_products` and `preview_errors`.

## URLs and Search

- Observation: `observations/1342223848.html` (the canonical URL, one per OBSID).
- Published source: `sources/<source_key>.html`; obtain it from the manifest.
- Collection: `collection.html?obsid=1342223848,1342223850`. Repeated OBSIDs are
  removed; unknown values are reported without constructing arbitrary URLs.
- Search: `index.html?q=HR%208799`, or enter any retained SIMBAD identifier,
  fitted-source name, or OBSID. Case and whitespace are ignored for matching.

A source key is the first 24 hex digits of SHA-256 of the catalogue's exact
UTF-8 `simbad_name`. It stays stable while that catalogue identifier stays the
same; aliases and current SIMBAD main IDs are lookup terms, not filenames.
Use the manifest rather than reconstructing source keys downstream. Canonical
observation URLs do not depend on source naming, programme names or directories.

Each observation page includes every fitted source, including unnamed and
background XN sources, with its per-band position, adopted flux/error and
flags. It then shows PSF-fit, full/crop coverage, and random-aperture noise
diagnostics, followed by the fit log and band FITS downloads. Published source
pages show merged photometry and link to **all** associated observations (not
only whichever observation supplied an adopted band).

## Manifest v1

`manifest.json` is UTF-8 JSON. Unknown future keys may be ignored; consumers
must check `schema_version` before interpreting changed schemas. Internal URLs
are URL paths relative to the manifest's directory, **not filesystem paths**.
For HTTP consumers, resolve them against the manifest URL/public `base_url`.

Top-level fields:

| Field | Contract |
| --- | --- |
| `schema_version` | Integer `1`. |
| `generated_at` | UTC ISO-8601 generation timestamp. |
| `base_url` | Configured public prefix (possibly empty); no local input path. |
| `inputs` | SHA-256 and byte length of each of the three CSV inputs, by role. |
| `catalogue_digest` | SHA-256 of the canonical input-role/checksum/size object. Identifies the catalogue release independent of publication location or product previews. |
| `content_digest` | SHA-256 of the canonical manifest excluding `content_digest`, `generated_at` and `base_url`. Includes catalogue identity, scope, metadata, and every published product checksum. |
| `scope` | `all` or `subset`. Downstream release imports should require `all`. |
| `units` | Jy, degrees, microns, arcsec for fluxes, positions, bands and aperture radii. |
| `photometry_contract`, `flag_definitions` | Scientific interpretation, below. |
| `routes` | Source, observation and collection route templates. |
| `sources` | Object keyed by catalogue `source_key`. |
| `observations` | Object keyed by decimal OBSID **strings**. |

`sources[key]` contains `key`, `simbad_name` (catalogue identity),
`simbad_main_id` (current alias-lookup main ID), deduplicated `aliases`, `url`,
`obsids`, `all_obsids`, and `photometry` (one adopted measurement per band).
Aliases include the lookup CSV identifiers, catalogue name, current main ID,
and the fitted names retained in the merged CSV. Alias collisions between
different published sources are preserved: search returns all candidates.

Each adopted `photometry` row preserves the exported column names and values:
`wav`, `ra`, `de`, `final_flux`, `final_flux_err`, `final_flux_kind`, `aprad`,
classification/review flags, `n_obs`, `n_flagged`, programme/name and review
timestamp. `obsids` is converted from a CSV string to a deduplicated array.
Empty/nonfinite numerical values become JSON `null`; zero and negative fluxes
are retained. No corrections or new photometric cuts are applied here.

`observations[obsid]` contains `obsid`, `url`, `programmes`, `bands`,
`fitted_sources`, `files`, and `missing_products`. Each fitted source has
`name`, `simbad_name`, optional published `source_key`, and per-band
`measurements` preserving the export's typed science columns (including
position, PSF/aperture fluxes/errors, review flags and fit-quality values).
The original input-map `filename` is deliberately omitted. Rows repeated
identically are removed; conflicting repeated `(obsid, name, wav)` rows fail
the build instead of choosing silently.

`files` maps roles (`psffit`, `psffit_preview`, `coverage`, `coverage_preview`,
`noise`, `noise_preview`, `fitlog`,
`fits_70`, `fits_100`, `fits_160`) to `{url, sha256, bytes}`. Generated previews
also have `derived_from` (the PDF's SHA-256), `dpi` and `renderer`. Missing files are not linked;
expected missing roles are listed in `missing_products`. Digest canonicalisation
uses Python JSON with sorted keys, ASCII escaping, no NaN, and separators
`,`, `:` (no whitespace). Both digests exclude absolute input filenames.

## Fluxes, Uncertainties and Flags

The publication **does not change** the science exporters' choices:

- `final_flux` is on the PACS quoted, aperture-corrected flux scale. PSF fluxes
  already include the empirical PSF-to-aperture factor. PACS colour corrections
  have **not** been applied. Do not apply the empirical factor a second time.
- `final_flux_err` is the exported estimator uncertainty. In the current code
  this is the scaled formal PSF error for default-aperture point sources, or
  random-aperture noise for an aperture override. This reflects the project's
  later uncertainty validation, not the earlier all-random-aperture convention.
  Merged errors also contain weighted repeat scatter in quadrature. See
  `src/psf_calibration.py:adopted_source_flux` and
  `src/export_merged_catalog.py:combine_flux`.
- **Absolute PACS calibration uncertainty is not included**: `sdf` or another
  spectral-fit consumer must supply it separately, under its chosen calibration
  and inter-band correlation policy. This publisher does not prescribe a new
  calibration percentage or colour correction.
- `classification_flag`: 1 debris disk; 2 protoplanetary/CTTS disk; 3 photosphere;
  4 not debris-disk science; 5 background/confusion; 6 large-scale cross-match
  programmes. The primary catalogue is normally limited to 1 and 3; the full
  observation catalogue is not. Null/other historical classes are not silently
  promoted to a science class.
- Cirrus/confusion: 0 clean, 1 caution, 2 seriously affected (often unusable or
  upper-limit only). They are observation-level, per-band review flags; merged
  band rows retain the maximum severity, **not a bitwise OR**.
- `large_offset_flag` is an observation-level displacement warning. It warrants
  inspection, not automatic exclusion of all its fitted sources.
- `n_flagged` counts contributing rows failing the merge exporter's consistency
  checks (position, flux, error or chi-square). It is not a bitmask, count of
  cirrus flags, or claim those rows were removed from the merge. Source identity
  inconsistencies are a separate export diagnostic.

## Security and Limits

Only these exact basenames can be copied: `<obsid>-psffit.pdf`,
`<obsid>-psffit.png`, `<obsid>-full-crop-coverage.{pdf,png}`,
`<obsid>-random-aperture-distribution.{pdf,png}`, `<obsid>-fitlog.json`, and
`<obsid>-{70,100,160}um.fits` for a band actually present in the catalogue.
Arbitrary files and **`*-fitstate.pkl.gz` are never published or opened**.
The pipeline's `_fitlog_errors` directory is excluded: failed attempts must not
be mistaken for the diagnostic logs belonging to successful observation fits.
Copied products are flattened into `products/<obsid>/`, so user-supplied
programme/source names never become output paths. Products resolving outside
the configured root are rejected, as are escaping directory symlinks.
Directory symlinks are not traversed. Multiple matching products for the same
OBSID/role fail explicitly (use one pipeline-variant root per publication).
Checksums are verified on copied files; do not rebuild the input tree while
publishing it. The manifest identifies the actual static product content,
not an assurance that an older diagnostic was generated from today's CSV rows.

The generator scans once at build time and copies files (never symlinks).
There is no request-time filesystem lookup. Search/collection selection use
JavaScript, but individual source/observation pages require none. Collections
contain pre-generated diagnostic HTML, so full publications can produce a large
collection page. Pagination/lazy per-observation loading could be a later
optimisation if the catalogue grows. No hosted deployment or `sdb` changes are
performed by this CLI.

## Checks

```bash
python -m pytest web/test_publication.py
```

Offline fixtures test aliases, multi-source and duplicate OBSIDs, missing
optional files, HTML/URL escaping, digest stability, symlink confinement,
conflicting products/rows, output safety and relative links. An additional
acceptance test runs when the local catalogue/archive are present: HR 8799 /
HD 218396 must have 70/100/160-um photometry, exactly the two requested
observation pages, and preserve its extra fitted source.
