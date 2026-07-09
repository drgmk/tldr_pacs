#!/usr/bin/env python
"""Point the ``psffitting_python`` catalogue view at one map product.

Concrete result tables are named ``tldr_pacs_{map}_{region}_{dc}`` (all with the
same columns), encoding the map product and the two fit knobs:

    tldr_pacs_hpf_annulus_nodc     high-pass-filtered maps, annulus sky, no DC
    tldr_pacs_jsmap_annulus_nodc   JScanam maps, annulus sky, no DC
    tldr_pacs_hpf_annulus_dc       HPF, annulus sky, DC in fit
    tldr_pacs_jsmap_annulus_dc     JScanam, annulus sky, DC in fit (adopted)

Both products now use the annulus sky (hpf mirrors jsmap); the older
tldr_pacs_hpf_crop_nodc was retired when hpf was refit on the JScanam beam.

``psffitting_python`` itself is a **view** selecting one of them, so every
notebook (many hard-code the view name) sees the chosen product with a single
switch and no edits. Fits are always written to the concrete tables (the pipeline
picks the one for its ``--map-product`` + ``--background`` + DC choice;
``fit_inspector`` writes the HPF base table by default), never to the view —
SQLite views are read-only.

    python src/select_map_product.py --product jsmap-annulus-dc   # switch
    python src/select_map_product.py --status                     # current target

The first run migrates a legacy ``psffitting_python`` *table* to the HPF base
table and replaces it with the view. Idempotent and safe: it only renames (no
data copy) and recreates the view.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from db_access import PSF_SELECTABLE_TABLES, PSF_HPF_TABLE  # noqa: E402

# The view may point at any base map product or background-variant table.
PSF_PRODUCT_TABLES = PSF_SELECTABLE_TABLES

DEFAULT_DB = HERE.parent / "databases" / "herscheldb.sqlite"
VIEW = "psffitting_python"

# Canonical column order the view always presents, regardless of the underlying
# product table's physical column order (they hold the same 20 columns).
CANON_COLS = [
    "ObsId", "name", "coverage", "wav", "ra", "de",
    "flux_uncorrected", "e_flux", "chisq_dof", "chisq_model", "resid_model_corr",
    "filename", "xoff_arcsec", "yoff_arcsec", "fit_x_arcsec", "fit_y_arcsec",
    "apflux_corrected", "aprad", "rand_e_aper", "bg_var_flag",
]


def _kind(con: sqlite3.Connection, name: str) -> str | None:
    r = con.execute(
        "SELECT type FROM sqlite_master WHERE name = ? AND type IN ('table','view')",
        (name,)).fetchone()
    return r[0] if r else None


def _migrate_legacy_hpf(con: sqlite3.Connection) -> None:
    """Move a legacy ``psffitting_python`` table to the HPF base table."""
    view_kind = _kind(con, VIEW)
    hpf_kind = _kind(con, PSF_HPF_TABLE)
    if view_kind == "table":
        if hpf_kind is None:
            con.execute(f'ALTER TABLE "{VIEW}" RENAME TO "{PSF_HPF_TABLE}"')
            print(f"migrated legacy table {VIEW} -> {PSF_HPF_TABLE}")
        else:
            raise SystemExit(
                f"both {VIEW} (table) and {PSF_HPF_TABLE} exist — resolve manually "
                "before switching (one is stale).")


def _view_target(con: sqlite3.Connection) -> str | None:
    """Return the product-table name the current view selects from, if any."""
    if _kind(con, VIEW) != "view":
        return None
    sql = con.execute(
        "SELECT sql FROM sqlite_master WHERE name = ? AND type = 'view'",
        (VIEW,)).fetchone()
    if not sql:
        return None
    for product, table in PSF_PRODUCT_TABLES.items():
        if table in sql[0]:
            return table
    return "?"


def set_product(con: sqlite3.Connection, product: str) -> None:
    table = PSF_PRODUCT_TABLES[product]
    _migrate_legacy_hpf(con)
    if _kind(con, table) != "table":
        raise SystemExit(
            f"{table} does not exist — run the fits for '{product}' first "
            f"(run_psf_pipeline --map-product {product}).")
    if _kind(con, VIEW) == "table":
        raise SystemExit(f"{VIEW} is still a table after migration; aborting.")
    con.execute(f'DROP VIEW IF EXISTS "{VIEW}"')
    cols = ", ".join(CANON_COLS)
    con.execute(f'CREATE VIEW "{VIEW}" AS SELECT {cols} FROM "{table}"')
    con.commit()
    n = con.execute(f'SELECT COUNT(*) FROM "{VIEW}"').fetchone()[0]
    print(f"{VIEW} -> {table} ({product}); {n} rows visible")


def status(con: sqlite3.Connection) -> None:
    view_kind = _kind(con, VIEW)
    if view_kind == "table":
        print(f"{VIEW} is a plain TABLE (pre-migration; treated as hpf).")
    elif view_kind == "view":
        tgt = _view_target(con)
        prod = next((p for p, t in PSF_PRODUCT_TABLES.items() if t == tgt), "?")
        print(f"{VIEW} is a VIEW -> {tgt} ({prod})")
    else:
        print(f"{VIEW} does not exist.")
    print("concrete tables:")
    for product, table in PSF_PRODUCT_TABLES.items():
        if _kind(con, table) == "table":
            n = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            obs = con.execute(f'SELECT COUNT(DISTINCT ObsId) FROM "{table}"').fetchone()[0]
            print(f"  {product:>18}: {table:<30} {n:>6} rows, {obs} obsids")
        else:
            print(f"  {product:>18}: {table:<30} (absent)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--product", choices=sorted(PSF_PRODUCT_TABLES))
    ap.add_argument("--status", action="store_true", help="show current target and exit")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = ap.parse_args()

    con = sqlite3.connect(args.db)
    try:
        if args.status or not args.product:
            status(con)
            return
        set_product(con, args.product)
    finally:
        con.close()


if __name__ == "__main__":
    main()
