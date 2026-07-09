"""Regenerate per-fit diagnostic products from saved fitstate pickles.

Re-renders the diagnostic and image-error PDFs and refreshes the pickle's cached
catalogue overlay (now Tycho-2 + Simbad) WITHOUT re-running the PSF fit: each
``{obsid}-fitstate.pkl.gz`` already holds the crop/full frames, models,
residuals, WCS and results, so the figure builders are pure functions of it.

For every pickle under the products root this loads the fitstate, re-queries the
cached catalogue sources from the science DB, resaves the pickle with the
refreshed overlay, and overwrites the PDFs next to it.

DB result rows (``psffitting_python``) are NOT touched: Tycho-2 is a diagnostic
overlay only and never enters the fit (start positions come from Simbad via
CatalogMatchStore), so regeneration cannot change any catalogue flux/position.

Usage:
    python src/regenerate_products.py                 # all fits under OUTPUT_DIR
    python src/regenerate_products.py --obsids 1342215374 ...
    python src/regenerate_products.py --root /path --limit 5 --dry-run
"""

from __future__ import annotations

import argparse
import gzip
import pickle
from pathlib import Path

from db_access import DEFAULT_DB, HerschelDB
from run_psf_pipeline import (
    OUTPUT_DIR,
    catalog_sources_for_fitstate,
    save_diagnostic_pdf,
    save_image_error_diagnostic_pdf,
    save_random_aperture_diagnostic_pdf,
    _save_fitstate_pickle,
)


def _obsid_from_path(path: Path) -> int | None:
    try:
        return int(path.name.split('-', 1)[0])
    except (ValueError, IndexError):
        return None


def find_fitstates(root: Path,
                   obsids: list[int] | None = None) -> list[Path]:
    """Return every ``*-fitstate.pkl.gz`` under root, optionally filtered."""
    paths = sorted(Path(root).glob('**/*-fitstate.pkl.gz'))
    if obsids:
        want = {int(o) for o in obsids}
        paths = [p for p in paths if _obsid_from_path(p) in want]
    return paths


def regenerate_one(db: HerschelDB,
                   path: Path,
                   refresh_pickle: bool = True) -> int:
    """Re-render the diagnostic PDFs for one fitstate pickle.

    Returns the number of catalogue overlay sources found for the fit.
    """
    with gzip.open(path, 'rb') as fh:
        fitstate = pickle.load(fh)
    fit_dir = path.parent
    obsid = fitstate['obsid']

    fitstate['catalog_sources'] = catalog_sources_for_fitstate(db, fitstate)
    if refresh_pickle:
        _save_fitstate_pickle(fitstate, fit_dir)
    save_diagnostic_pdf(obsid, fitstate, fit_dir)
    save_image_error_diagnostic_pdf(obsid, fitstate, fit_dir)
    save_random_aperture_diagnostic_pdf(obsid, fitstate, fit_dir)
    return len(fitstate['catalog_sources'])


def main() -> None:
    ap = argparse.ArgumentParser(
        description='Regenerate diagnostic PDFs from saved fitstate pickles '
                    '(no re-fitting; refreshes the Tycho-2/Simbad overlay).')
    ap.add_argument('--root', type=Path, default=OUTPUT_DIR,
                    help=f'Products root to walk (default: {OUTPUT_DIR})')
    ap.add_argument('--db', type=Path, default=DEFAULT_DB,
                    help='Science DB providing the catalogue caches')
    ap.add_argument('--obsids', type=int, nargs='+', default=None,
                    help='Only regenerate these ObsIDs')
    ap.add_argument('--limit', type=int, default=None,
                    help='Process at most N pickles (useful for smoke tests)')
    ap.add_argument('--no-refresh-pickle', action='store_true',
                    help='Re-render PDFs but leave the pickle untouched')
    ap.add_argument('--dry-run', action='store_true',
                    help='List the pickles that would be regenerated and exit')
    args = ap.parse_args()

    paths = find_fitstates(args.root, args.obsids)
    if args.limit is not None:
        paths = paths[:max(int(args.limit), 0)]
    print(f'{len(paths)} fitstate pickle(s) under {args.root}', flush=True)

    if args.dry_run:
        for p in paths:
            print('  would regenerate', p)
        return

    with HerschelDB(args.db) as db:
        ok = 0
        for i, p in enumerate(paths, start=1):
            try:
                n = regenerate_one(
                    db, p, refresh_pickle=not args.no_refresh_pickle)
                ok += 1
                print(f'[{i}/{len(paths)}] {p.parent.name}: '
                      f'{n} catalog source(s)', flush=True)
            except Exception as exc:
                print(f'[{i}/{len(paths)}] {p.name}: ERROR {exc}', flush=True)
        print(f'Regenerated {ok}/{len(paths)} fit(s).', flush=True)


if __name__ == '__main__':
    main()
