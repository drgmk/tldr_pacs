# TLDR PACS web-product publication

## Stand-alone Herschel product browser

Create a portable, generated web view of the published TLDR PACS catalogue and
its diagnostic products. This is the upstream half of an SDB/SDF integration:
SDB will import the catalogue photometry and link to these pages, while this
project remains the authority for the catalogue rows, observation products,
and their relationships.

The inputs are:

- `products/tldr_pacs.csv`: one adopted flux per SIMBAD source and PACS band;
- `products/tldr_pacs_all_sources.csv`: per-observation/per-fitted-source rows;
- `products/tldr_pacs_simbad_ids.csv`: aliases for published sources; and
- the pipeline product tree, currently
  `/Users/grant/astro/data/herschel/herschel-archive/tldr_pacs_jsmap_annulus_dc`.

The result should stand alone and be usable from links outside SDB. Prefer a
generated static site and machine-readable manifest over an application that
must search the product filesystem for every request. A static result can be
served under `/herschel/` by Apache, copied to another host, or inspected
locally without the SDB or SDF services.

### Required work

1. Add a documented CLI/generator that builds a publishable directory from the
   three catalogue products and a configurable pipeline-product root.
2. Generate a versioned JSON or YAML manifest that describes:
   - catalogue source key and SIMBAD main identifier;
   - all retained aliases;
   - OBSID, programme, fitted-source name, bands and sky position;
   - adopted per-band flux, uncertainty, measurement kind and quality flags;
   - the allow-listed files available for each observation; and
   - the catalogue/product content digest and generation time.
3. Generate stable, independently linkable views for:
   - one observation/OBSID;
   - one published catalogue source with all of its observations and bands;
   - a collection of OBSIDs, compatible in spirit with
     `find.php?obsid=1342223848,1342223850`; and
   - search by OBSID or any retained SIMBAD alias.
4. On an observation page show the programme, bands and all fitted sources,
   followed by the PSF-fit, coverage and random-aperture diagnostics. Link to
   the diagnostic PDFs, band FITS files, fit log and Herschel Science Archive.
5. Deduplicate repeated OBSIDs. An OBSID identifies an observation rather than
   a single astrophysical source, so preserve all fitted sources on that page.
6. Publish only an explicit file allow-list. In particular, do not expose
   `*-fitstate.pkl.gz` or arbitrary files found below the product root.
7. Add a browser-friendly image for the main diagnostic. Prefer having the
   pipeline and `regenerate_products.py` write a PNG alongside the existing
   `*-psffit.pdf`; an initial implementation may embed the PDF or perform a
   one-time deterministic conversion for existing products.
8. Make deployment paths configurable. Generated pages and manifests must not
   contain the current absolute local product path.
9. Keep canonical observation URLs based on OBSID. Source and multi-observation
   pages may gather those canonical pages; aliases are lookup terms, not file
   paths that must remain forever stable.
10. Add focused tests for manifest construction, aliases, a multi-source OBSID,
    repeated OBSID removal, missing optional products, URL/path escaping, and
    rejection of files outside the configured product root.

### Downstream hand-off contract

The SDB follow-up should not have to inspect the web directory or reproduce
TLDR-specific path rules. When this work is complete, document and provide:

- the command used to build the web publication;
- the public/base URL configuration;
- the manifest schema and version;
- how a source page or OBSID collection URL is formed;
- the release/content digest that identifies the input catalogue;
- whether `final_flux_err` already contains every uncertainty SDF should fit,
  or whether PACS calibration uncertainty must be supplied separately; and
- the intended interpretation of `classification_flag`, `cirrus_flag`,
  `confusion_flag`, `large_offset_flag`, and `n_flagged` for downstream
  inclusion/exclusion policy.

### Acceptance check

Use HD 218396 / HR 8799 as the first end-to-end example. Its source page should
show OBSIDs `1342223848` and `1342223850`, the 70/100/160-micron measurements,
and working links or previews for the associated diagnostics without repeating
either OBSID. Also test an observation containing more than one fitted source.

