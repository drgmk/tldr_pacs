"""Convert a MySQL dump (SequelPro format) to a SQLite database.

Usage:
    python convert_to_sqlite.py [--sql archive/idl_import/herscheldb_2026-05-09.sql] [--out herscheldb.sqlite]
"""

import re
import sqlite3
import argparse
from pathlib import Path


# MySQL → SQLite type substitutions applied to CREATE TABLE bodies
_TYPE_SUBS = [
    (r'\bint\s+unsigned\b', 'INTEGER'),
    (r'\btinyint\s*\(\d+\)', 'INTEGER'),
    (r'\bint\b', 'INTEGER'),
    (r'\btinyint\b', 'INTEGER'),
    (r'\bsmallint\b', 'INTEGER'),
    (r'\bmediumint\b', 'INTEGER'),
    (r'\bbigint\b', 'INTEGER'),
    (r'\bdouble\b', 'REAL'),
    (r'\bfloat\b', 'REAL'),
    (r'\bvarchar\s*\(\d+\)', 'TEXT'),
    (r'\bchar\s*\(\d+\)', 'TEXT'),
    (r'\btext\b', 'TEXT'),
    (r'\bmediumtext\b', 'TEXT'),
    (r'\blongtext\b', 'TEXT'),
    (r'\btinytext\b', 'TEXT'),
    (r'\benum\s*\([^)]*\)', 'TEXT'),
    (r'\bset\s*\([^)]*\)', 'TEXT'),
    (r'\bdatetime\b', 'TEXT'),
    (r'\bdate\b', 'TEXT'),
    (r'\btimestamp\b', 'TEXT'),
]


# MySQL backslash escape sequence -> the actual character it represents.
# Any other escaped character (\X) decodes to X (the backslash is dropped),
# matching MySQL string-literal semantics.
_MYSQL_ESCAPE_MAP = {
    '0': '\0', "'": "'", '"': '"', 'b': '\b', 'n': '\n',
    'r': '\r', 't': '\t', 'Z': '\x1a', '\\': '\\',
}


def _clean_sql(stmt: str) -> str:
    """Translate a MySQL dump statement to SQLite-compatible SQL.

    Single pass, string-literal aware:
      * Outside string literals, MySQL backtick identifier quoting becomes
        SQLite double quotes (backticks inside string data are left intact).
      * Inside single-quoted string literals, MySQL backslash escapes
        (\\', \\", \\\\, \\n, \\r, \\t, \\0, \\Z, ...) and doubled quotes are
        decoded to their actual characters, then the literal is re-emitted in
        SQLite form (only a single quote doubled; no backslash escaping).

    This replaces the previous naive ``\\' -> ''`` substitution, which left
    literal backslashes and other escapes (notably in DD_classification.notes)
    mangled.
    """
    out = []
    i = 0
    n = len(stmt)
    while i < n:
        ch = stmt[i]
        if ch == '`':
            out.append('"')
            i += 1
        elif ch == "'":
            i += 1
            content = []
            while i < n:
                c = stmt[i]
                if c == '\\' and i + 1 < n:
                    content.append(_MYSQL_ESCAPE_MAP.get(stmt[i + 1], stmt[i + 1]))
                    i += 2
                elif c == "'":
                    if i + 1 < n and stmt[i + 1] == "'":
                        content.append("'")
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    content.append(c)
                    i += 1
            out.append("'" + ''.join(content).replace("'", "''") + "'")
        else:
            out.append(ch)
            i += 1
    return ''.join(out)


def _fix_create_table(stmt: str) -> str | None:
    """Transform a CREATE TABLE statement for SQLite compatibility."""
    stmt = _clean_sql(stmt)

    # Find the opening paren and extract table name
    m = re.match(r'(CREATE\s+TABLE\s+\S+\s*)\(', stmt, re.IGNORECASE)
    if not m:
        return None
    header = m.group(1).rstrip()

    # Find the matching closing paren (the last ')' before ENGINE= or at end)
    # Since MySQL table options come after the closing paren, find the last ')' followed
    # by optional whitespace and then either end or ENGINE/CHARSET/etc.
    # Safest: find the position of the matching ')' by counting depth.
    start = stmt.index('(')
    depth = 0
    close = -1
    for i, ch in enumerate(stmt[start:], start):
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
            if depth == 0:
                close = i
                break
    if close < 0:
        return None

    body = stmt[start + 1:close]

    # Process column/constraint lines
    lines = []
    for raw_line in body.split('\n'):
        line = raw_line.strip().rstrip(',')

        # Skip MySQL-specific index lines inside table body
        if re.match(r'(UNIQUE\s+)?KEY\s+', line, re.IGNORECASE):
            continue
        if re.match(r'(UNIQUE\s+)?INDEX\s+', line, re.IGNORECASE):
            continue
        if not line:
            continue

        # Remove AUTO_INCREMENT
        line = re.sub(r'\s+AUTO_INCREMENT\b', '', line, flags=re.IGNORECASE)

        # Apply type substitutions only to the portion AFTER the column name,
        # to avoid matching type-like words inside quoted column names (e.g. "date-obs").
        # Column name is either a double-quoted string or a bare word at the start.
        col_m = re.match(r'^(".*?"|[^"\s]+)(\s+.*)$', line, re.DOTALL)
        if col_m:
            col_name, rest = col_m.group(1), col_m.group(2)
            for pattern, replacement in _TYPE_SUBS:
                rest = re.sub(pattern, replacement, rest, flags=re.IGNORECASE)
            line = col_name + rest
        else:
            # constraint lines (PRIMARY KEY, etc.) — no type subs needed
            pass

        lines.append(line)

    body_clean = ',\n  '.join(lines)
    return f'{header} (\n  {body_clean}\n)'


def _is_skip_line(line: str) -> bool:
    """Return True for lines that should be dropped entirely."""
    stripped = line.strip()
    if not stripped:
        return True
    if stripped.startswith('#'):
        return True
    if stripped.startswith('--'):
        return True
    if stripped.startswith('/*!') or stripped.startswith('*/'):
        return True
    if re.match(r'SET\s+', stripped, re.IGNORECASE) and not stripped.upper().startswith('SET NAMES utf8mb4'):
        # keep SET NAMES for reference but we'll drop it too
        return True
    if re.match(r'SET\s+NAMES\b', stripped, re.IGNORECASE):
        return True
    if re.match(r'LOCK\s+TABLES\b', stripped, re.IGNORECASE):
        return True
    if re.match(r'UNLOCK\s+TABLES\b', stripped, re.IGNORECASE):
        return True
    if re.match(r'ALTER\s+TABLE\b', stripped, re.IGNORECASE):
        return True
    return False


def _iter_statements(sql_path: Path):
    """Yield complete SQL statements from the dump file."""
    buf = []
    in_string = False
    escaped = False

    with open(sql_path, encoding='utf-8', errors='replace') as fh:
        for line in fh:
            # Skip obviously unwanted lines when not mid-statement
            if not buf and _is_skip_line(line):
                continue
            # Skip MySQL conditional comments that appear as full lines
            stripped = line.rstrip()
            if not buf and (stripped.startswith('/*!') or stripped == '*/;'):
                continue

            buf.append(line)
            # Track MySQL single-quoted literals to avoid semicolons inside
            # notes/text fields.  Sequel Pro uses backslash escapes, e.g.
            # 'Kapteyn\\'s star', which must not close the string.
            i = 0
            while i < len(line):
                ch = line[i]
                if in_string:
                    if escaped:
                        escaped = False
                    elif ch == '\\':
                        escaped = True
                    elif ch == "'":
                        if i + 1 < len(line) and line[i + 1] == "'":
                            i += 1
                        else:
                            in_string = False
                elif ch == "'":
                    in_string = True
                    escaped = False
                i += 1

            # Statement ends at ';' outside a string
            joined = ''.join(buf)
            if not in_string and joined.rstrip().endswith(';'):
                stmt = joined.strip().rstrip(';').strip()
                if stmt:
                    yield stmt
                buf = []


def convert(sql_path: Path, out_path: Path) -> None:
    if out_path.exists():
        out_path.unlink()

    con = sqlite3.connect(out_path)
    con.execute('PRAGMA journal_mode=WAL')
    con.execute('PRAGMA synchronous=NORMAL')

    n_ok = n_skip = n_err = 0

    for stmt in _iter_statements(sql_path):
        upper = stmt.lstrip().upper()

        # Skip MySQL-only statements we don't need
        if upper.startswith('SET ') or upper.startswith('LOCK ') or upper.startswith('UNLOCK '):
            n_skip += 1
            continue
        if upper.startswith('ALTER TABLE'):
            n_skip += 1
            continue

        if upper.startswith('CREATE TABLE'):
            clean = _fix_create_table(stmt)
            if clean is None:
                print(f'[WARN] Could not parse CREATE TABLE:\n{stmt[:120]}')
                n_skip += 1
                continue
            try:
                con.execute(clean)
                con.commit()
                n_ok += 1
            except sqlite3.Error as e:
                print(f'[ERR] CREATE TABLE: {e}\n  {clean[:120]}')
                n_err += 1
            continue

        if upper.startswith('DROP TABLE'):
            clean = _clean_sql(stmt)
            try:
                con.execute(clean)
                con.commit()
                n_ok += 1
            except sqlite3.Error as e:
                print(f'[ERR] DROP TABLE: {e}')
                n_err += 1
            continue

        if upper.startswith('INSERT INTO'):
            clean = _clean_sql(stmt)
            try:
                con.execute(clean)
                con.commit()
                n_ok += 1
            except sqlite3.Error as e:
                print(f'[ERR] INSERT: {e}\n  {clean[:120]}')
                n_err += 1
            continue

        # Everything else: try as-is after stripping backticks
        clean = _clean_sql(stmt)
        try:
            con.execute(clean)
            con.commit()
            n_ok += 1
        except sqlite3.Error:
            n_skip += 1

    con.close()
    print(f'Done: {n_ok} ok, {n_skip} skipped, {n_err} errors → {out_path}')


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--sql',
                    default=str(root / 'archive' / 'idl_import' / 'herscheldb_2026-05-09.sql'))
    ap.add_argument('--out', default=str(root / 'databases' / 'herscheldb.sqlite'))
    args = ap.parse_args()
    convert(Path(args.sql), Path(args.out))


if __name__ == '__main__':
    main()
