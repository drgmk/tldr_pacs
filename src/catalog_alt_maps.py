#!/usr/bin/env python
"""Catalogue the alternate PACS map product (JScanam) for the fitting sample.

The download step (``download.py``) extracts the whole HSA tar, so each
observation's JScanam (``HPPJSMAP*``) maps sit on disk *beside* the
high-pass-filtered (``HPPHPFMAP*``) maps that ``AllFits`` records and the pipeline
fits by default.  The HPF maps deliberately strip large-scale emission, so bright
resolved sources (e.g. Vega) are under-measured; JScanam preserves extended flux
and is what the catalogue is fit on.

This walks the ``AllFits`` HPF rows, locates the sibling JScanam file for
the same (obsid, wavelength) by swapping the product directory token
(``HPPHPFMAP`` -> ``HPPJSMAP``) and matching the same camera/colour
token (``_blue_``/``_green_`` for the blue camera; the red camera has one file).
The results go into a standalone ``alt_maps`` table so ``run_psf_pipeline
--map-product`` can fit those maps *without touching AllFits* (leaving the default
HPF runs byte-for-byte unchanged).

The stored ``path`` is the real (remapped) on-disk directory, which is idempotent
under ``psf_photometry.remap_path`` so the fitter resolves it unchanged.

    python src/catalog_alt_maps.py [--products jsmap] [--db ...] [--dry-run]

Idempotent: rebuilds the ``alt_maps`` table each run.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from psf_photometry import remap_path  # noqa: E402

DEFAULT_DB = HERE.parent / "databases" / "herscheldb.sqlite"

# map-product key -> product directory/filename token that replaces HPPHPFMAP.
# 'hpf' is the identity swap (the maps AllFits already records); it lets callers
# resolve every PACS reduction (HPF/JScanam/Unimap) through one code path (e.g.
# build_beams.py builds a beam per product). The default --products stays jsmap.
PRODUCT_TOKEN = {"jsmap": "HPPJSMAP", "hpf": "HPPHPFMAP", "uni": "HPPUNIMAP"}
HPF_TOKEN = "HPPHPFMAP"
CAMERA_TOKENS = ("_blue_", "_green_")

SCHEMA = """
CREATE TABLE alt_maps (
    obsid TEXT NOT NULL,
    wavelnth INTEGER NOT NULL,
    level REAL,
    product TEXT NOT NULL,
    file TEXT,
    path TEXT,
    hpf_no INTEGER,
    hpf_file TEXT,
    PRIMARY KEY (obsid, wavelnth, product)
)
"""


def _hpf_rows(con: sqlite3.Connection):
    """AllFits HPF rows the pipeline actually fits (one per obsid/wavelength)."""
    cur = con.execute(
        '''SELECT "no", obsid, wavelnth, level, file, path
           FROM "AllFits"
           WHERE LOWER(COALESCE(file, '')) LIKE '%hpfmap%'
           ORDER BY obsid, wavelnth'''
    )
    return cur.fetchall()


def _camera_token(hpf_file: str) -> str | None:
    for tok in CAMERA_TOKENS:
        if tok in (hpf_file or ""):
            return tok
    return None


def resolve_alt(hpf_path: str, hpf_file: str, product: str) -> Path | None:
    """Return the on-disk alternate-product FITS for one HPF row, or None."""
    token = PRODUCT_TOKEN[product]
    alt_dir = Path(str(remap_path(hpf_path)).replace(HPF_TOKEN, token))
    if not alt_dir.is_dir():
        return None
    cands = sorted(alt_dir.glob("*.fits.gz"))
    cam = _camera_token(hpf_file)
    if cam:
        cands = [c for c in cands if cam in c.name]
    return cands[0] if cands else None


def build_records(con: sqlite3.Connection, products: list[str]) -> tuple[list[dict], dict]:
    records: list[dict] = []
    misses: dict[str, int] = {p: 0 for p in products}
    for no, obsid, wav, level, file, path in _hpf_rows(con):
        for product in products:
            alt = resolve_alt(path, file, product)
            if alt is None:
                misses[product] += 1
                continue
            records.append({
                "obsid": obsid,
                "wavelnth": int(wav) if wav is not None else None,
                "level": level,
                "product": product,
                "file": alt.name,
                "path": str(alt.parent) + "/",
                "hpf_no": int(no),
                "hpf_file": file,
            })
    return records, misses


def write_db(con: sqlite3.Connection, records: list[dict]) -> None:
    con.execute("DROP TABLE IF EXISTS alt_maps")
    con.executescript(SCHEMA)
    cols = ["obsid", "wavelnth", "level", "product", "file", "path", "hpf_no", "hpf_file"]
    con.executemany(
        f"INSERT OR REPLACE INTO alt_maps ({', '.join(cols)}) "
        f"VALUES ({', '.join('?' * len(cols))})",
        [tuple(r[c] for c in cols) for r in records])
    con.execute("CREATE INDEX idx_alt_maps_lookup ON alt_maps (obsid, product, wavelnth)")
    con.commit()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--products", nargs="+", default=["jsmap"],
                    choices=sorted(PRODUCT_TOKEN))
    ap.add_argument("--dry-run", action="store_true", help="report only; write nothing")
    args = ap.parse_args()

    con = sqlite3.connect(args.db)
    try:
        n_hpf = len(_hpf_rows(con))
        records, misses = build_records(con, args.products)
        print(f"{n_hpf} HPF AllFits rows scanned.")
        for product in args.products:
            got = sum(r["product"] == product for r in records)
            print(f"  {product:>7}: {got} (obsid,wav) resolved, {misses[product]} without a sibling map")
        n_obs = len({r["obsid"] for r in records})
        print(f"total {len(records)} alt-map rows across {n_obs} observations")
        if args.dry_run:
            print("(dry-run: nothing written)")
            return
        write_db(con, records)
        print(f"wrote alt_maps to {args.db}")
    finally:
        con.close()


if __name__ == "__main__":
    main()
