#!/usr/bin/env python
"""Assemble the Appendix-A IDL-comparison database, ``herscheldb_idltest.sqlite``.

This validation DB is the *only* thing the A.1 notebook (``idl_comparison.ipynb``)
and ``idl_assumption_comparison.py`` read. It is a small, self-contained snapshot
holding five tables -- three Python fit variants, the IDL reference fits, and the
per-source classifications -- so the Python-vs-IDL flux/position comparison is
reproducible in isolation from the evolving science DB.

The five tables and where each comes from:

  psffitting_python       science baseline  (clean PSF + clipped-median background)
                          -> copied from the science DB (--science-db).
  psffitting_python_nobg  clean PSF, NO background  -- a FITS re-fit:
      run_psf_pipeline.py --all --psf-method clean \
          --background none --results-table psffitting_python_nobg \
          --db <variants-db> --output <a scratch products dir>
  psffitting_python_idl   idl PSF model  -- a FITS re-fit:
      run_psf_pipeline.py --all --psf-method idl \
          --results-table psffitting_python_idl \
          --db <variants-db> --output <a scratch products dir>
  psffitting_IDL          the legacy IDL reference fits (static; never changes).
                          Originates from the IDL MySQL dump
                          (archive/idl_import/herscheldb_2026-05-09.sql): converting
                          it with archive/idl_import/prepare_herschel_db.py renames
                          the imported ``psffitting_archive`` -> ``psffitting_IDL``.
  psf_source_classification  the {1,3,...} flags -> copied from the science DB.

Because the two ``_nobg``/``_idl`` variants are expensive FITS re-fits and the IDL
reference is a fixed historical artifact, ``--variants-db`` and ``--idl-db``
default to the *existing* output DB: a routine rebuild (e.g. after re-fitting or
re-classifying the science catalogue) refreshes the baseline + classifications
while preserving the costly/static tables. For a true from-scratch build, produce
the two variant tables with the ``run_psf_pipeline`` commands above (into any DB)
and point ``--variants-db`` at it, and point ``--idl-db`` at a converted IDL dump.

CONSISTENCY: the three fit variants should share the same (ObsId, name, wav) key
set. The script prints a report and warns if the baseline and a variant disagree
(which happens if you refresh the baseline from the science DB but keep older
variant re-fits -- re-run all three together to keep the comparison honest).

    python src/build_idltest_db.py [--science-db ...] [--idl-db ...]
                                   [--variants-db ...] [--out ...] [--dry-run]

Idempotent: writes a fresh DB atomically (temp file + replace).
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_SCIENCE = ROOT / "databases" / "herscheldb.sqlite"
DEFAULT_OUT = ROOT / "databases" / "validation" / "herscheldb_idltest.sqlite"

# (source alias, table) -> which source DB supplies it.
FROM_SCIENCE = ("psffitting_python", "psf_source_classification")
FROM_IDL = ("psffitting_IDL",)
FROM_VARIANTS = ("psffitting_python_nobg", "psffitting_python_idl")
ALL_TABLES = FROM_SCIENCE + FROM_VARIANTS + FROM_IDL


def _table_exists(con: sqlite3.Connection, alias: str, table: str) -> bool:
    q = f"SELECT 1 FROM {alias}.sqlite_master WHERE type='table' AND name=?"
    return con.execute(q, (table,)).fetchone() is not None


def _copy_table(con: sqlite3.Connection, alias: str, table: str) -> int:
    """Recreate `alias`.`table` in main with its original schema, copy all rows."""
    row = con.execute(
        f"SELECT sql FROM {alias}.sqlite_master WHERE type='table' AND name=?",
        (table,)).fetchone()
    if row is None or not row[0]:
        raise RuntimeError(f"table {table!r} not found in the {alias} source DB")
    con.execute(f"DROP TABLE IF EXISTS main.{table}")
    con.execute(row[0])                                   # CREATE TABLE ...
    con.execute(f"INSERT INTO main.{table} SELECT * FROM {alias}.{table}")
    return con.execute(f"SELECT count(*) FROM main.{table}").fetchone()[0]


def _keys(con: sqlite3.Connection, table: str) -> set:
    return set(con.execute(
        f"SELECT DISTINCT ObsId, name, wav FROM main.{table}").fetchall())


def build(science_db: Path, idl_db: Path, variants_db: Path,
          out: Path, dry_run: bool = False) -> None:
    sources = {"sci": science_db, "idl": idl_db, "var": variants_db}
    for alias, path in sources.items():
        if not Path(path).exists():
            raise SystemExit(
                f"source DB for '{alias}' does not exist: {path}\n"
                "  (--idl-db/--variants-db default to --out; for a from-scratch "
                "build point them at a converted IDL dump and a run_psf_pipeline "
                "variants DB -- see the module docstring.)")

    # Assemble into a temp file so --idl-db/--variants-db == --out is safe.
    fd, tmp = tempfile.mkstemp(suffix=".sqlite", dir=str(Path(out).parent))
    os.close(fd)
    con = sqlite3.connect(tmp)
    try:
        for alias, path in sources.items():
            con.execute(f"ATTACH ? AS {alias}", (str(path),))
        # Validate every table is reachable before writing anything.
        plan = ([("sci", t) for t in FROM_SCIENCE]
                + [("var", t) for t in FROM_VARIANTS]
                + [("idl", t) for t in FROM_IDL])
        missing = [(a, t) for a, t in plan if not _table_exists(con, a, t)]
        if missing:
            raise SystemExit("missing source tables: "
                             + ", ".join(f"{t} (in {sources[a]})" for a, t in missing))

        counts = {}
        for alias, table in plan:
            counts[table] = _copy_table(con, alias, table)

        # Consistency: report each variant's key set vs the baseline. The clean
        # `_nobg` variant should match psffitting_python exactly (same fits, only
        # the background differs) -- a mismatch there means the baseline was
        # refreshed without re-fitting the variant. The `_idl` variant legitimately
        # fits fewer sources (the idl PSF model converges on fewer), so its drift
        # is expected and only informational.
        base = _keys(con, "psffitting_python")
        report, warnings = [], []
        for v in FROM_VARIANTS:
            kv = _keys(con, v)
            if kv == base:
                continue
            line = (f"  {v}: {len(kv)} keys vs psffitting_python {len(base)} "
                    f"(+{len(kv - base)} extra, -{len(base - kv)} missing)")
            (warnings if v == "psffitting_python_nobg" else report).append(line)
        con.commit()
    finally:
        con.close()

    print("Assembled herscheldb_idltest.sqlite tables:")
    for t in ALL_TABLES:
        src = ("science" if t in FROM_SCIENCE
               else "idl-ref" if t in FROM_IDL else "variant")
        print(f"  {t:26s} {counts[t]:6d} rows   [{src}]")
    if report:
        print("\nKey-set note (expected: the idl-PSF variant fits fewer sources):")
        print("\n".join(report))
    if warnings:
        print("\nWARNING: psffitting_python_nobg does not match the baseline key "
              "set -- the baseline was refreshed but the variant is an older re-fit:")
        print("\n".join(warnings))
        print("  -> re-run the two run_psf_pipeline variants against the current "
              "science fits to keep the comparison consistent (see docstring).")

    if dry_run:
        os.unlink(tmp)
        print(f"\n(dry-run: nothing written; would replace {out})")
        return
    os.replace(tmp, out)
    print(f"\nwrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--science-db", type=Path, default=DEFAULT_SCIENCE,
                    help="source of psffitting_python + psf_source_classification")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--idl-db", type=Path, default=None,
                    help="source of psffitting_IDL (default: the existing --out)")
    ap.add_argument("--variants-db", type=Path, default=None,
                    help="source of the two _nobg/_idl re-fit tables "
                         "(default: the existing --out)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    idl_db = args.idl_db or args.out
    variants_db = args.variants_db or args.out
    build(args.science_db, idl_db, variants_db, args.out, args.dry_run)


if __name__ == "__main__":
    main()
