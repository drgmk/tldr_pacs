#!/usr/bin/env python
"""Export a TLDR PACS <-> SIMBAD identifier lookup table.

The public ``tldr_pacs`` catalogue is keyed by the adopted Simbad source name,
but readers often arrive with a different identifier (HD, HIP, Gaia, 2MASS,
etc.).  This exporter writes one row per ``(tldr_pacs_name, simbad_id)`` so a
consumer can map any known Simbad alias back onto the PACS catalogue source.

Alias data can come from the local ``simbad_sources.ids`` cache populated by
``cache_external_catalogs.py``, but the normal export refreshes all aliases from
SIMBAD TAP in batches by joining ``ident`` to ``basic``.  This is deliberately a
separate export step rather than part of the photometry product build, because
Simbad aliases can change with time.
"""

from __future__ import annotations

import argparse
import csv
import math
import sqlite3
from pathlib import Path

from export_merged_catalog import DEFAULT_CLASSES, DEFAULT_DB, Tol, build_merged
from export_psffitting_python import _mysql_literal, sql_table_name


DEFAULT_OUT_STEM = Path(__file__).resolve().parent.parent / "products" / "tldr_pacs_simbad_ids"
CATALOG_TABLE = "tldr_pacs_simbad_ids"
COLUMNS = [
    ("tldr_pacs_name", "VARCHAR(255)", "text"),
    ("simbad_main_id", "VARCHAR(255)", "text"),
    ("simbad_id", "VARCHAR(255)", "text"),
    ("is_tldr_pacs_name", "TINYINT", "int"),
    ("is_main_id", "TINYINT", "int"),
]
COLUMN_NAMES = [c[0] for c in COLUMNS]
COLUMN_KINDS = {c[0]: c[2] for c in COLUMNS}


def _norm_id(value) -> str:
    """Collapse Simbad's variable internal whitespace for reliable matching."""
    return " ".join(str(value).split())


def _split_ids(value) -> list[str]:
    if value in (None, ""):
        return []
    # Cached IDs are comma-separated; raw Simbad fields are pipe-separated.
    sep = "|" if "|" in str(value) else ","
    seen: dict[str, None] = {}
    for part in str(value).split(sep):
        ident = _norm_id(part)
        if ident:
            seen.setdefault(ident, None)
    return list(seen)


def _col(row, *names: str):
    names_l = {n.lower() for n in names}
    for name in row.colnames:
        if name.lower() in names_l:
            return row[name]
    return None


def _adql_literal(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def parse_classes(text: str):
    if text.strip().lower() in ("all", ""):
        return None
    return tuple(int(c) for c in text.split(",") if c.strip())


def tldr_source_names(con: sqlite3.Connection, classes=DEFAULT_CLASSES) -> list[str]:
    """Return distinct public ``tldr_pacs`` source names using exporter logic."""
    rows, _ = build_merged(con, Tol(), classes=classes)
    return sorted({str(r["simbad_name"]) for r in rows if r.get("simbad_name")})


def aliases_from_cache(con: sqlite3.Connection) -> dict[str, dict]:
    """Return normalized-name -> {'main_id': main_id, 'ids': set(...)}."""
    try:
        rows = con.execute("SELECT main_id, ids FROM simbad_sources").fetchall()
    except sqlite3.OperationalError:
        return {}

    by_name: dict[str, dict] = {}
    for main_id, ids in rows:
        main = _norm_id(main_id)
        aliases = set(_split_ids(ids))
        aliases.add(main)
        entry = {"main_id": main, "ids": aliases}
        by_name.setdefault(_norm_id(main), entry)
        for alias in aliases:
            by_name.setdefault(_norm_id(alias), entry)
    return by_name


def query_simbad_aliases_tap(names: list[str],
                             chunk_size: int = 100,
                             server: str | None = None) -> dict[str, dict]:
    """Fetch aliases from SIMBAD TAP by resolving names through ``ident``."""
    from astroquery.simbad import Simbad

    names = list(dict.fromkeys(n for n in names if n))
    if not names:
        return {}

    simbad = Simbad()
    if server:
        simbad.server = server

    out: dict[str, dict] = {}
    for start in range(0, len(names), max(int(chunk_size), 1)):
        chunk = names[start:start + max(int(chunk_size), 1)]
        by_norm = {_norm_id(n): n for n in chunk}
        literals = ",".join(_adql_literal(n) for n in chunk)
        query = f"""
            SELECT q.id AS query_id, b.main_id, i.id AS simbad_id
            FROM ident AS q
            JOIN basic AS b ON q.oidref = b.oid
            JOIN ident AS i ON i.oidref = b.oid
            WHERE q.id IN ({literals})
        """
        table = simbad.query_tap(query, maxrec=max(10000, 500 * len(chunk)))
        if table is None:
            continue
        for r in table:
            query_id = _col(r, "query_id", "QUERY_ID")
            main_id = _col(r, "main_id", "MAIN_ID")
            simbad_id = _col(r, "simbad_id", "SIMBAD_ID", "id", "ID")
            if query_id is None or main_id is None or simbad_id is None:
                continue
            source_name = by_norm.get(_norm_id(query_id))
            if source_name is None:
                continue
            entry = out.setdefault(
                source_name,
                {"main_id": _norm_id(main_id), "ids": set()},
            )
            entry["ids"].add(_norm_id(simbad_id))
            entry["ids"].add(entry["main_id"])
    return out


def build_lookup_rows(con: sqlite3.Connection,
                      classes=DEFAULT_CLASSES,
                      tap: str = "missing",
                      tap_chunk_size: int = 100,
                      simbad_server: str | None = None) -> tuple[list[dict], list[str]]:
    """Build lookup rows and return ``(rows, names_missing_aliases)``."""
    names = tldr_source_names(con, classes=classes)
    cache = aliases_from_cache(con)

    alias_map: dict[str, dict] = {}
    missing = []
    for name in names:
        entry = cache.get(_norm_id(name))
        if entry is None:
            missing.append(name)
        else:
            alias_map[name] = {
                "main_id": entry["main_id"],
                "ids": set(entry["ids"]),
            }

    if tap in ("missing", "always"):
        tap_names = names if tap == "always" else missing
        tap_aliases = query_simbad_aliases_tap(
            tap_names, chunk_size=tap_chunk_size, server=simbad_server)
        for name, entry in tap_aliases.items():
            current = alias_map.setdefault(
                name, {"main_id": entry["main_id"], "ids": set()})
            current["main_id"] = current.get("main_id") or entry["main_id"]
            current["ids"].update(entry["ids"])

    rows = []
    names_missing_aliases = []
    for name in names:
        entry = alias_map.get(name)
        if entry is None or not entry["ids"]:
            names_missing_aliases.append(name)
            main_id = name
            ids = {name}
        else:
            main_id = entry["main_id"] or name
            ids = set(entry["ids"])
            ids.add(name)
            ids.add(main_id)
        for alias in sorted(ids, key=lambda v: (_norm_id(v).lower(), v)):
            rows.append({
                "tldr_pacs_name": name,
                "simbad_main_id": main_id,
                "simbad_id": alias,
                "is_tldr_pacs_name": int(_norm_id(alias) == _norm_id(name)),
                "is_main_id": int(_norm_id(alias) == _norm_id(main_id)),
            })
    return rows, names_missing_aliases


def write_csv(rows: list[dict], out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(COLUMN_NAMES)
        for r in rows:
            writer.writerow(["" if r[c] is None or (isinstance(r[c], float) and math.isnan(r[c]))
                             else r[c] for c in COLUMN_NAMES])
    return len(rows)


def write_mysql_dump(rows: list[dict],
                     out_path: Path,
                     table: str,
                     rows_per_insert: int = 500) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    col_defs = ",\n".join(f"  `{n}` {t} DEFAULT NULL" for n, t, _ in COLUMNS)
    with out_path.open("w", newline="") as fh:
        fh.write("-- TLDR PACS <-> SIMBAD identifier lookup (export_simbad_id_lookup.py)\n")
        fh.write("SET NAMES utf8mb4;\n\n")
        fh.write(f"DROP TABLE IF EXISTS `{table}`;\n")
        fh.write(f"CREATE TABLE `{table}` (\n{col_defs}\n);\n\n")
        fh.write(f"LOCK TABLES `{table}` WRITE;\n")
        batch = []

        def flush():
            if not batch:
                return
            fh.write(f"INSERT INTO `{table}` VALUES\n")
            fh.write(",\n".join(batch))
            fh.write(";\n")
            batch.clear()

        for r in rows:
            batch.append("(" + ",".join(_mysql_literal(r[c], COLUMN_KINDS[c])
                                        for c in COLUMN_NAMES) + ")")
            if len(batch) >= rows_per_insert:
                flush()
        flush()
        fh.write("UNLOCK TABLES;\n")
    return len(rows)


def parse_args():
    from astroquery.simbad import conf as simbad_conf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_STEM,
                        help=f"output stem (default: {DEFAULT_OUT_STEM})")
    parser.add_argument("--format", choices=("csv", "sql", "both"), default="both")
    parser.add_argument("--classes", default=",".join(str(c) for c in DEFAULT_CLASSES),
                        help="classification_flag values to include; 'all' keeps every class")
    parser.add_argument("--tap", choices=("missing", "always", "never"), default="always",
                        help="whether to query SIMBAD TAP for aliases (default: always)")
    parser.add_argument("--tap-chunk-size", type=int, default=100)
    parser.add_argument("--simbad-server", default=None,
                        choices=list(simbad_conf.servers_list),
                        help=f"SIMBAD mirror; default astroquery config ({simbad_conf.server})")
    return parser.parse_args()


def main():
    args = parse_args()
    classes = parse_classes(args.classes)

    db_uri = f"file:{args.db.resolve().as_posix()}?mode=ro"
    with sqlite3.connect(db_uri, uri=True) as con:
        rows, missing = build_lookup_rows(
            con,
            classes=classes,
            tap=args.tap,
            tap_chunk_size=args.tap_chunk_size,
            simbad_server=args.simbad_server,
        )

    n_sources = len({r["tldr_pacs_name"] for r in rows})
    print(f"lookup aliases: {len(rows)} rows for {n_sources} TLDR PACS sources")
    if missing:
        print(f"WARNING: {len(missing)} source(s) have only their TLDR PACS name as an alias")
        for name in missing[:20]:
            print(f"  {name}")
        if len(missing) > 20:
            print(f"  ... {len(missing) - 20} more")

    targets = ("csv", "sql") if args.format == "both" else (args.format,)
    for kind in targets:
        if kind == "csv":
            out = args.out.with_suffix(".csv")
            n = write_csv(rows, out)
        else:
            out = args.out.with_suffix(".sql")
            table = CATALOG_TABLE if args.out == DEFAULT_OUT_STEM else sql_table_name(args.out)
            n = write_mysql_dump(rows, out, table=table)
        print(f"Wrote {n} rows to {out}")


if __name__ == "__main__":
    main()
