"""Cache Tycho-2 and Simbad sources around Herschel fields.

The fit inspector reads these cached tables; it should not query network
services while reviewing fits.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

from db_access import DEFAULT_DB, PSF_RESULTS_TABLE, HerschelDB


CATALOG_ALIASES = {
    'tycho2': 'tycho2',
    'tyc2': 'tycho2',
    'tycho-2': 'tycho2',
    'simbad': 'simbad',
}


def _clean_value(value: Any):
    """Convert astropy table scalars/masked values into SQLite-friendly values."""
    try:
        if np.ma.is_masked(value):
            return None
    except Exception:
        pass
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    try:
        if hasattr(value, 'item'):
            value = value.item()
    except Exception:
        pass
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _col(row, *names: str):
    """Case-insensitive row column lookup."""
    names_l = {n.lower() for n in names}
    for name in row.colnames:
        if name.lower() in names_l:
            return _clean_value(row[name])
    return None


def _float_or_none(value):
    value = _clean_value(value)
    if value is None:
        return None
    try:
        value = float(value)
    except Exception:
        return None
    return value if np.isfinite(value) else None


def _norm_main_id(value) -> str:
    """Canonicalise a Simbad main_id for joining.

    Simbad right-justifies the number in catalogue designations, so it returns
    e.g. ``'*  51 Peg'`` while our ``psf_source_simbad.simbad_name`` carries the
    single-spaced ``'* 51 Peg'``.  Collapse internal whitespace runs to one space
    (and strip) so the two forms match.  Verified collision-free on the cache.
    """
    return ' '.join(str(value).split())


def _parse_ids(value) -> str | None:
    """Normalise Simbad's pipe-separated ``ids`` field to a comma list.

    Each identifier is whitespace-collapsed (so it matches our stored names) and
    de-duplicated; commas let us test ``name in ids.split(',')`` for an exact
    alias match without a separate lookup table.
    """
    value = _clean_value(value)
    if value is None:
        return None
    seen: dict[str, None] = {}
    for part in str(value).split('|'):
        norm = _norm_main_id(part)
        if norm:
            seen.setdefault(norm, None)
    return ','.join(seen) if seen else None


TYCHO2_CATALOG = 'I/259/tyc2'
TYCHO2_COLUMNS = ['_RAJ2000', '_DEJ2000', 'TYC1', 'TYC2', 'TYC3',
                  'pmRA', 'pmDE', 'BTmag', 'VTmag', 'HIP']


def query_tycho2(ra: float, dec: float, radius_arcsec: float,
                 row_limit: int | None = None) -> list[dict]:
    """Query Tycho-2 (Vizier I/259/tyc2) and return normalized rows.

    Positions are Vizier's ``_RAJ2000``/``_DEJ2000`` (FK5 J2000, proper motions
    applied), so the cached coordinates are epoch 2000.0 — matching Simbad — and
    ``pmRA``/``pmDE`` (mas/yr, pmRA already ``*cos(dec)``) carry them forward.
    """
    from astroquery.vizier import Vizier

    viz = Vizier(columns=list(TYCHO2_COLUMNS))
    viz.ROW_LIMIT = int(row_limit) if row_limit else -1
    coord = SkyCoord(float(ra) * u.deg, float(dec) * u.deg, frame='icrs')
    result = viz.query_region(
        coord, radius=float(radius_arcsec) * u.arcsec, catalog=TYCHO2_CATALOG)
    if not result:
        return []
    table = result[0]

    rows = []
    for r in table:
        ra_deg = _float_or_none(_col(r, '_RAJ2000'))
        dec_deg = _float_or_none(_col(r, '_DEJ2000'))
        t1, t2, t3 = _col(r, 'TYC1'), _col(r, 'TYC2'), _col(r, 'TYC3')
        if ra_deg is None or dec_deg is None or None in (t1, t2, t3):
            continue
        hip = _col(r, 'HIP')
        rows.append({
            'tyc_id': f'{int(t1)}-{int(t2)}-{int(t3)}',
            'ra': ra_deg,
            'dec': dec_deg,
            'pmra': _float_or_none(_col(r, 'pmRA')),
            'pmdec': _float_or_none(_col(r, 'pmDE')),
            'bt_mag': _float_or_none(_col(r, 'BTmag')),
            'vt_mag': _float_or_none(_col(r, 'VTmag')),
            'hip': int(hip) if hip is not None else None,
            'coord_epoch': 2000.0,
        })
    return rows


def _simbad_radec(row) -> tuple[float, float] | None:
    ra = _col(row, 'ra', 'RA')
    dec = _col(row, 'dec', 'DEC')
    ra_deg = _float_or_none(ra)
    dec_deg = _float_or_none(dec)
    if ra_deg is not None and dec_deg is not None:
        return ra_deg, dec_deg
    try:
        coord = SkyCoord(str(ra), str(dec), unit=(u.hourangle, u.deg), frame='icrs')
        return float(coord.ra.deg), float(coord.dec.deg)
    except Exception:
        return None


def query_simbad(ra: float, dec: float, radius_arcsec: float,
                 row_limit: int | None = None,
                 server: str | None = None) -> list[dict]:
    """Query Simbad with astroquery and return normalized rows."""
    return query_simbad_many(
        [(ra, dec)], radius_arcsec, row_limit=row_limit, server=server)


def _configured_simbad(row_limit: int | None = None,
                       server: str | None = None):
    """Return a Simbad instance with fields and optional mirror configured."""
    from astroquery.simbad import Simbad

    simbad = Simbad()
    if server:
        simbad.server = server
    if row_limit:
        simbad.ROW_LIMIT = int(row_limit)
    else:
        simbad.ROW_LIMIT = -1
    try:
        simbad.add_votable_fields('otype', 'sp_type', 'pmra', 'pmdec', 'V', 'G')
    except Exception:
        try:
            simbad.add_votable_fields('otype', 'sp_type', 'pmra', 'pmdec')
        except Exception:
            try:
                simbad.add_votable_fields('otype', 'sp_type')
            except Exception:
                pass
    try:
        simbad.add_votable_fields('ids')   # all cross-identifiers, '|'-separated
    except Exception:
        pass
    return simbad


def _simbad_row(r) -> dict | None:
    """Build a cache row dict from one astroquery Simbad result row."""
    radec = _simbad_radec(r)
    main_id = _col(r, 'main_id', 'MAIN_ID')
    if radec is None or main_id is None:
        return None
    return {
        'main_id': _norm_main_id(main_id),
        'ra': radec[0],
        'dec': radec[1],
        'otype': _col(r, 'otype', 'OTYPE'),
        'sp_type': _col(r, 'sp_type', 'SP_TYPE', 'SP_TYPE_2'),
        'flux_v': _float_or_none(_col(r, 'flux_v', 'FLUX_V', 'V')),
        'flux_g': _float_or_none(_col(r, 'flux_g', 'FLUX_G', 'G')),
        'pmra': _float_or_none(_col(r, 'pmra', 'PMRA')),
        'pmdec': _float_or_none(_col(r, 'pmdec', 'PMDEC')),
        'coord_epoch': 2000.0,
        'ids': _parse_ids(_col(r, 'ids', 'IDS')),
    }


def query_simbad_many(positions: list[tuple[float, float]],
                      radius_arcsec: float,
                      row_limit: int | None = None,
                      server: str | None = None) -> list[dict]:
    """Query Simbad around several positions in one astroquery call."""
    if not positions:
        return []
    if row_limit is not None and len(positions) > 1:
        raise ValueError('row_limit is only supported for one-position Simbad queries')

    simbad = _configured_simbad(row_limit=row_limit, server=server)

    ra = np.asarray([float(p[0]) for p in positions], dtype=float)
    dec = np.asarray([float(p[1]) for p in positions], dtype=float)
    coord = SkyCoord(ra * u.deg, dec * u.deg, frame='icrs')
    if len(positions) == 1:
        coord = coord[0]
    table = simbad.query_region(coord, radius=float(radius_arcsec) * u.arcsec)
    if table is None:
        return []

    rows = []
    for r in table:
        row = _simbad_row(r)
        if row is not None:
            rows.append(row)
    return rows


def query_simbad_by_names(names: list[str], server: str | None = None) -> dict:
    """Resolve Simbad object names to cache-row dicts (incl. comma ``ids``).

    Returns ``{input_name: row}`` for the names Simbad could resolve.  Used to
    repair sources stored under a non-preferred designation: resolving the name
    yields the canonical ``main_id`` and the full identifier list, which is
    authoritative (it cannot pick up a binary companion the way a positional
    match can).
    """
    names = list(dict.fromkeys(n for n in names if n))
    if not names:
        return {}
    simbad = _configured_simbad(server=server)
    table = simbad.query_objects(names)
    if table is None:
        return {}
    out: dict[str, dict] = {}
    for r in table:
        row = _simbad_row(r)
        if row is None:
            continue
        uid = _col(r, 'user_specified_id', 'USER_SPECIFIED_ID', 'TYPED_ID')
        key = _norm_main_id(uid) if uid is not None else row['main_id']
        out[key] = row
    return out


def cache_catalog_for_position(db: HerschelDB,
                               catalog: str,
                               ra: float,
                               dec: float,
                               radius_arcsec: float,
                               force: bool = False,
                               row_limit: int | None = None,
                               simbad_server: str | None = None) -> int:
    """Query one catalogue around one position and cache the returned sources."""
    catalog = CATALOG_ALIASES[catalog.lower()]
    if not force and db.has_external_catalog_query(catalog, ra, dec, radius_arcsec):
        return -1

    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    try:
        if catalog == 'tycho2':
            rows = query_tycho2(ra, dec, radius_arcsec, row_limit=row_limit)
            db.write_tycho2_sources(rows)
        elif catalog == 'simbad':
            rows = query_simbad(ra, dec, radius_arcsec, row_limit=row_limit,
                                server=simbad_server)
            db.write_simbad_sources(rows)
        else:
            raise ValueError(f'Unknown catalog: {catalog}')
        db.record_external_catalog_query(
            catalog, ra, dec, radius_arcsec, now, 'ok', len(rows), None)
        return len(rows)
    except Exception as exc:
        db.record_external_catalog_query(
            catalog, ra, dec, radius_arcsec, now, 'error', None, str(exc))
        raise


def fetch_catalog_for_position(catalog: str,
                               ra: float,
                               dec: float,
                               radius_arcsec: float,
                               row_limit: int | None = None,
                               simbad_server: str | None = None) -> tuple[str, list[dict]]:
    """Network-only catalogue fetch for worker threads."""
    catalog = CATALOG_ALIASES[catalog.lower()]
    if catalog == 'tycho2':
        return catalog, query_tycho2(ra, dec, radius_arcsec, row_limit=row_limit)
    if catalog == 'simbad':
        return catalog, query_simbad(ra, dec, radius_arcsec, row_limit=row_limit,
                                     server=simbad_server)
    raise ValueError(f'Unknown catalog: {catalog}')


def fetch_simbad_batch(positions: list[tuple[int, float, float]],
                       radius_arcsec: float,
                       server: str | None = None) -> list[dict]:
    """Fetch one batch of Simbad positions; SQLite writes happen in parent."""
    sky_positions = [(ra, dec) for _, ra, dec in positions]
    return query_simbad_many(sky_positions, radius_arcsec, server=server)


def obsid_positions(db: HerschelDB, obsids: list[int] | None = None
                    ) -> list[tuple[int, float, float]]:
    """Return one nominal position per ObsID from AllFits."""
    if obsids is None:
        obsids = [int(o) for o in db.get_all_obsids()]
    positions = []
    seen = set()
    for obsid in obsids:
        radec = db.get_nominal_radec(obsid)
        if radec is None:
            continue
        key = (round(radec[0], 7), round(radec[1], 7))
        if key in seen:
            continue
        seen.add(key)
        positions.append((int(obsid), float(radec[0]), float(radec[1])))
    return positions


def _map_footprint(path: str, file: str) -> tuple[float, float, float]:
    """Return (centre_ra, centre_dec, radius_arcsec) covering a map's FITS rect.

    The radius is the centre-to-corner distance, so a cone of this radius around
    the centre contains the whole rectangular footprint (a little larger than the
    valid-data region, but not by much).
    """
    from astropy.io import fits
    from astropy.wcs import WCS
    from psf_photometry import remap_path

    p = remap_path(str(path)) / str(file)
    with fits.open(p, memmap=True) as hdul:
        hdr = hdul['image'].header
        nx, ny = int(hdr['NAXIS1']), int(hdr['NAXIS2'])
        wcs = WCS(hdr)
    cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
    pix = np.array([[cx, cy], [0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], float)
    world = wcs.all_pix2world(pix, 0)
    centre = SkyCoord(world[0, 0] * u.deg, world[0, 1] * u.deg, frame='icrs')
    corners = SkyCoord(world[1:, 0] * u.deg, world[1:, 1] * u.deg, frame='icrs')
    radius = float(centre.separation(corners).max().to(u.arcsec).value)
    return float(world[0, 0]), float(world[0, 1]), radius


def obsid_footprints(db: HerschelDB,
                     obsids: list[int] | None = None,
                     pad_arcsec: float = 0.0,
                     fallback_radius_arcsec: float = 90.0
                     ) -> list[tuple[int, float, float, float]]:
    """One query region per ObsID covering its largest map's FITS footprint.

    Returns (obsid, centre_ra, centre_dec, radius_arcsec). Falls back to the
    AllFits nominal position + ``fallback_radius_arcsec`` when no map FITS opens.
    """
    if obsids is None:
        obsids = [int(o) for o in db.get_all_obsids()]
    files_by_obsid: dict[int, list[tuple[str, str]]] = {}
    for obsid_field, path, file in db.con.execute(
            'SELECT obsid, path, file FROM AllFits '
            'WHERE file IS NOT NULL AND path IS NOT NULL').fetchall():
        for tok in str(obsid_field).split(','):
            tok = tok.strip()
            if tok.isdigit():
                files_by_obsid.setdefault(int(tok), []).append((path, file))

    out = []
    for obsid in dict.fromkeys(int(o) for o in obsids):
        best = None  # (ra, dec, radius) with the largest radius
        for path, file in files_by_obsid.get(obsid, []):
            try:
                ra, dec, rad = _map_footprint(path, file)
            except Exception:
                continue
            if best is None or rad > best[2]:
                best = (ra, dec, rad)
        if best is None:
            radec = db.get_nominal_radec(obsid)
            if radec is None:
                continue
            out.append((obsid, float(radec[0]), float(radec[1]), float(fallback_radius_arcsec)))
        else:
            out.append((obsid, best[0], best[1], best[2] + float(pad_arcsec)))
    return out


def normalize_catalogs(text: str) -> list[str]:
    catalogs = []
    for item in text.split(','):
        item = item.strip().lower()
        if not item:
            continue
        if item not in CATALOG_ALIASES:
            raise ValueError(f'Unknown catalog {item!r}; use tycho2,simbad')
        catalog = CATALOG_ALIASES[item]
        if catalog not in catalogs:
            catalogs.append(catalog)
    return catalogs


def chunks(items: list, size: int):
    size = max(int(size), 1)
    for start in range(0, len(items), size):
        yield items[start:start + size]


def sync_psf_source_simbad_after_cache(db: HerschelDB,
                                       args: argparse.Namespace,
                                       positions: list[tuple[int, float, float, float]] | None
                                       ) -> None:
    """Refresh fitted-source Simbad matches from the now-cached sources."""
    if args.no_sync_psf_source_simbad:
        return
    if positions is not None and getattr(args, 'ra_dec', None) is not None:
        return
    obsids = None
    if positions is not None:
        obsids = sorted({int(obsid) for obsid, _, _, _ in positions
                         if int(obsid) > 0})
    counts = db.sync_psf_source_simbad(
        table=args.results_table,
        obsids=obsids,
        refresh_blank=True,
        overwrite=args.overwrite_psf_source_simbad,
        remove_stale=False,
    )
    print(
        'psf_source_simbad sync: '
        f"{counts['simbad_inserted']} inserted, "
        f"{counts['simbad_refreshed']} blank/automatic row(s) refreshed, "
        f"{counts['classification_inserted']} classification row(s) inserted "
        f"from {counts['sources']} fitted source(s) in "
        f"{counts['obsids']} ObsID(s)",
        flush=True,
    )


def main() -> None:
    from astroquery.simbad import conf as simbad_conf

    parser = argparse.ArgumentParser(
        description='Cache Tycho-2 and Simbad sources around Herschel fields')
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--all', action='store_true',
                        help='Query one ra_nom/dec_nom position per AllFits PSF ObsID')
    target.add_argument('--obsid', '--obsids', dest='obsids',
                        type=int, nargs='+',
                        help='Query the AllFits ra_nom/dec_nom position for one or more ObsIDs')
    target.add_argument('--ra-dec', nargs=2, type=float, metavar=('RA', 'DEC'),
                        help='Query an explicit ICRS sky position in degrees')
    target.add_argument('--sync-only', action='store_true',
                        help='Do not query catalogues; only sync current fitted '
                             'sources into psf_source_simbad from the existing '
                             'simbad_sources cache')
    parser.add_argument('--db', type=Path, default=DEFAULT_DB)
    parser.add_argument('--radius-arcsec', type=float, default=90.0,
                        help='Fixed cone radius (ignored per-field when --footprint is set)')
    parser.add_argument('--footprint', action='store_true',
                        help='Per-ObsID radius covering the map FITS footprint '
                             '(centre-to-corner), instead of the fixed --radius-arcsec')
    parser.add_argument('--footprint-pad', type=float, default=30.0,
                        help='Extra arcsec added to each footprint radius (default: 30)')
    parser.add_argument('--catalogs', default='tycho2,simbad')
    parser.add_argument('--results-table', default=PSF_RESULTS_TABLE,
                        help='Fit result table/view used to populate '
                             'psf_source_simbad (default: psffitting_python)')
    parser.add_argument('--no-sync-psf-source-simbad', action='store_true',
                        help='Only cache external catalogue rows; do not add or '
                             'refresh fitted-source rows in psf_source_simbad')
    parser.add_argument('--overwrite-psf-source-simbad', action='store_true',
                        help='Overwrite existing psf_source_simbad matches. '
                             'Default only inserts missing rows and refreshes '
                             'blank automatic rows.')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of positions queried')
    parser.add_argument('--row-limit', type=int, default=None,
                        help='Optional per-query catalogue row limit')
    parser.add_argument('--workers', type=int, default=1,
                        help='Network worker threads; SQLite writes stay serial')
    parser.add_argument('--simbad-server', default=None,
                        choices=list(simbad_conf.servers_list),
                        help=('SIMBAD mirror to use; default is astroquery config '
                              f'({simbad_conf.server})'))
    parser.add_argument('--simbad-batch-size', type=int, default=100,
                        help='Positions per Simbad multi-cone query (default: 100; use 1 for per-field)')
    parser.add_argument('--force', action='store_true',
                        help='Re-query regions even if marked successful')
    args = parser.parse_args()

    catalogs = normalize_catalogs(args.catalogs)
    with HerschelDB(args.db) as db:
        db.ensure_external_catalog_tables()
        if args.sync_only:
            sync_psf_source_simbad_after_cache(db, args, None)
            return

        def with_radius(triples):
            return [(o, ra, dec, float(args.radius_arcsec)) for o, ra, dec in triples]

        if args.all:
            positions = (obsid_footprints(db, pad_arcsec=args.footprint_pad)
                         if args.footprint else with_radius(obsid_positions(db)))
        elif args.obsids is not None:
            missing = [int(o) for o in args.obsids
                       if db.get_nominal_radec(o) is None]
            if missing:
                raise SystemExit(
                    'No AllFits nominal position for ObsID(s): '
                    + ', '.join(str(o) for o in missing))
            positions = (obsid_footprints(db, args.obsids, pad_arcsec=args.footprint_pad)
                         if args.footprint else with_radius(obsid_positions(db, args.obsids)))
        else:
            positions = [(0, float(args.ra_dec[0]), float(args.ra_dec[1]),
                          float(args.radius_arcsec))]

        if args.limit is not None:
            positions = positions[:max(int(args.limit), 0)]

        rdesc = 'per-field footprint' if args.footprint else f'{args.radius_arcsec}"'
        print(f'Querying {len(positions)} position(s), radius={rdesc}', flush=True)

        if args.workers <= 1:
            for i, (obsid, ra, dec, radius) in enumerate(positions, start=1):
                label = f'ObsID {obsid}' if obsid else 'position'
                print(f'[{i}/{len(positions)}] {label}: RA={ra:.6f}, Dec={dec:.6f}, '
                      f'r={radius:.0f}"', flush=True)
                for catalog in catalogs:
                    try:
                        n = cache_catalog_for_position(
                            db, catalog, ra, dec, radius,
                            force=args.force, row_limit=args.row_limit,
                            simbad_server=args.simbad_server)
                        msg = 'cached already' if n < 0 else f'{n} source(s)'
                        print(f'  {catalog}: {msg}', flush=True)
                    except Exception as exc:
                        print(f'  {catalog}: ERROR {exc}', flush=True)
            sync_psf_source_simbad_after_cache(db, args, positions)
            return

        tasks = []
        simbad_tasks = []
        for obsid, ra, dec, radius in positions:
            for catalog in catalogs:
                if not args.force and db.has_external_catalog_query(
                        catalog, ra, dec, radius):
                    continue
                task = (int(obsid), catalog, float(ra), float(dec), float(radius))
                # multi-cone batching needs a shared radius, so skip it for --footprint
                if (catalog == 'simbad' and not args.footprint
                        and args.simbad_batch_size > 1 and args.row_limit is None):
                    simbad_tasks.append(task)
                else:
                    tasks.append(task)

        simbad_batches = [
            [(obsid, ra, dec) for obsid, _, ra, dec, _ in batch]
            for batch in chunks(simbad_tasks, args.simbad_batch_size)
        ]

        total_units = len(tasks) + len(simbad_batches)
        print(f'{len(tasks) + len(simbad_tasks)} catalogue region(s) pending '
              f'({len(simbad_batches)} Simbad batch query task(s)); '
              f'{args.workers} worker(s)', flush=True)
        done = 0
        with ThreadPoolExecutor(max_workers=max(int(args.workers), 1)) as pool:
            future_to_task = {
                pool.submit(
                    fetch_catalog_for_position,
                    catalog, ra, dec, radius, args.row_limit, args.simbad_server
                ): (obsid, catalog, ra, dec, radius)
                for obsid, catalog, ra, dec, radius in tasks
            }
            future_to_batch = {
                pool.submit(
                    fetch_simbad_batch,
                    batch, args.radius_arcsec, args.simbad_server
                ): batch
                for batch in simbad_batches
            }
            all_futures = set(future_to_task) | set(future_to_batch)
            for future in as_completed(all_futures):
                now = datetime.now(timezone.utc).isoformat(timespec='seconds')
                done += 1
                if future in future_to_batch:
                    batch = future_to_batch[future]
                    try:
                        rows = future.result()
                        db.write_simbad_sources(rows)
                        for obsid_b, ra_b, dec_b in batch:
                            db.record_external_catalog_query(
                                'simbad', ra_b, dec_b, args.radius_arcsec,
                                now, 'ok', None, None)
                        print(f'[{done}/{total_units}] simbad batch '
                              f'{len(batch)} region(s): {len(rows)} source row(s)',
                              flush=True)
                    except Exception as exc:
                        for obsid_b, ra_b, dec_b in batch:
                            db.record_external_catalog_query(
                                'simbad', ra_b, dec_b, args.radius_arcsec,
                                now, 'error', None, str(exc))
                        obsids = ','.join(str(v[0]) for v in batch[:3])
                        suffix = '...' if len(batch) > 3 else ''
                        print(f'[{done}/{total_units}] simbad batch '
                              f'{obsids}{suffix}: ERROR {exc}', flush=True)
                    continue

                obsid, catalog, ra, dec, radius = future_to_task[future]
                try:
                    catalog_done, rows = future.result()
                    if catalog_done == 'tycho2':
                        db.write_tycho2_sources(rows)
                    else:
                        db.write_simbad_sources(rows)
                    db.record_external_catalog_query(
                        catalog_done, ra, dec, radius,
                        now, 'ok', len(rows), None)
                    print(f'[{done}/{len(tasks)}] ObsID {obsid} '
                          f'{catalog_done}: {len(rows)} source(s)', flush=True)
                except Exception as exc:
                    db.record_external_catalog_query(
                        catalog, ra, dec, radius,
                        now, 'error', None, str(exc))
                    print(f'[{done}/{len(tasks)}] ObsID {obsid} '
                          f'{catalog}: ERROR {exc}', flush=True)
        sync_psf_source_simbad_after_cache(db, args, positions)


if __name__ == '__main__':
    main()
