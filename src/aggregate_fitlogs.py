"""Aggregate per-target ``<obsid>-fitlog.json`` files into one summary table.

The PSF pipeline writes a structured JSON log next to each fit's products (see
fit_logging.py).  This walks an output tree (including the ``_fitlog_errors/``
fallback dir), flattens each log into one row, and emits a table for bulk
triage of problematic fits.

Usage:
    python aggregate_fitlogs.py [--root DIR] [--out summary.csv] [--warnings-only]

``--root`` defaults to the science output directory.  Without ``--out`` a
breakdown is printed to stdout.  ``summarize_fitlogs(root)`` returns the
DataFrame for use in notebooks.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from config import PSF_OUTPUT_DIR as DEFAULT_ROOT

FITLOG_GLOB = '*-fitlog.json'
BG_NONCONVERGE_MSG = 'estimate_background did not converge'


def _row_from_fitlog(path: Path) -> dict:
    """Flatten one fit-log JSON into a single summary row."""
    try:
        d = json.loads(path.read_text())
    except Exception as exc:
        return {'obsid': None, 'path': str(path), 'parse_error': repr(exc)}

    events = d.get('events', []) or []
    logs = d.get('log_records', []) or []
    kinds = Counter(e.get('event') for e in events)

    def first(kind):
        for e in events:
            if e.get('event') == kind:
                return e
        return {}

    fit = first('fit')
    cat = first('catalog_start')
    sim = first('simbad_cache')

    bg_nonconverge = sum(
        1 for r in logs if BG_NONCONVERGE_MSG in (r.get('message') or ''))

    return {
        'obsid': d.get('obsid'),
        'programme': d.get('programme'),
        'primary_name': d.get('primary_name'),
        'n_warnings': d.get('n_warnings', 0),
        'failed': bool(d.get('failed', False)),
        'error': d.get('error'),
        # fit quality
        'chisq_dof': fit.get('chisq_dof'),
        'n_sources': fit.get('n_sources'),
        'success': fit.get('success'),
        'pos_at_limit': fit.get('pos_at_limit'),
        # catalogue start
        'catalog': cat.get('catalog'),
        'fell_back': cat.get('fell_back'),
        'simbad_cache_n': sim.get('n_sources'),
        'simbad_load_error': sim.get('load_error'),
        # warning-event flags / counts
        'high_pm_no_catalog_pm': kinds.get('high_pm_no_catalog_pm', 0),
        'high_chisq': kinds.get('high_chisq', 0),
        'not_converged': kinds.get('not_converged', 0),
        'pos_at_limit_warn': kinds.get('pos_at_limit', 0),
        'image_load_error': kinds.get('image_load_error', 0),
        'primary_off_map': kinds.get('primary_off_map', 0),
        'catalog_fallback': kinds.get('catalog_fallback', 0),
        # captured low-level logger warnings
        'bg_nonconverge': bg_nonconverge,
        'event_kinds': ','.join(sorted(kinds)),
        'path': str(path),
    }


def summarize_fitlogs(root: str | Path = DEFAULT_ROOT) -> pd.DataFrame:
    """Return one row per fit-log JSON found under ``root`` (recursive)."""
    root = Path(root)
    paths = sorted(root.rglob(FITLOG_GLOB))
    rows = [_row_from_fitlog(p) for p in paths]
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default=str(DEFAULT_ROOT),
                    help=f'Directory to scan recursively (default: {DEFAULT_ROOT})')
    ap.add_argument('--out', default=None, help='Write the full table to this CSV')
    ap.add_argument('--warnings-only', action='store_true',
                    help='Restrict output to rows with n_warnings > 0')
    args = ap.parse_args()

    df = summarize_fitlogs(args.root)
    if df.empty:
        print(f'No {FITLOG_GLOB} found under {args.root}')
        return

    if args.warnings_only:
        df = df[df['n_warnings'] > 0]

    if args.out:
        df.to_csv(args.out, index=False)
        print(f'Wrote {len(df)} rows -> {args.out}')

    total = len(df)
    print(f'\nfit logs: {total}')
    flag_cols = ['catalog_fallback', 'high_pm_no_catalog_pm', 'image_load_error',
                 'primary_off_map', 'pos_at_limit_warn', 'not_converged',
                 'high_chisq', 'bg_nonconverge', 'failed']
    print('\nObsIDs with each condition (>=1 occurrence):')
    for c in flag_cols:
        if c in df:
            n = int((df[c].fillna(0).astype(float) > 0).sum())
            print(f'  {c:24s} {n:5d}  ({100*n/total:.1f}%)')
    if 'chisq_dof' in df:
        cd = pd.to_numeric(df['chisq_dof'], errors='coerce').dropna()
        if len(cd):
            print(f'\nchisq_dof: median {cd.median():.2f}, '
                  f'p90 {cd.quantile(0.9):.1f}, max {cd.max():.3g}')


if __name__ == '__main__':
    main()
