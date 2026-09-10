"""SQLite access layer for herscheldb.

Provides read/write access to the tables needed by the PSF fitting pipeline.
All queries use parameterised statements.
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import math
import re

import pandas as pd

from config import DB_PATH as DEFAULT_DB
# The catalogue read name. Since the alt-map work this is a *view* that selects one
# of the concrete per-map-product tables below (switch with select_map_product.py);
# it stays a plain table on databases that predate the migration. Fits are always
# WRITTEN to the concrete product tables, never to this name.
PSF_RESULTS_TABLE = 'psffitting_python'

# Concrete result tables are named tldr_pacs_{map}_{region}_{dc}, encoding the
# two independent fit knobs: the background region ('crop' whole-crop clipped
# median, or 'annulus' local per-source sky; 'none' for IDL repro) and whether
# the fit floats a per-wavelength DC offset ('dc'/'nodc'). The stable
# psffitting_python VIEW selects among them (see select_map_product.py).
PSF_TABLE_PREFIX = 'tldr_pacs'


def psf_results_table_for_product(product: str,
                                  background: str = 'annulus',
                                  fit_dc: bool = True) -> str:
    """Concrete result-table name for a fit configuration.

    ``product`` in {'hpf','jsmap'}; ``background`` (region) in
    {'crop','annulus','none'}; ``fit_dc`` toggles the in-fit DC offset. Names are
    ``tldr_pacs_{product}_{region}_{dc|nodc}`` (``none`` has no DC suffix).
    """
    if product not in ('hpf', 'jsmap'):
        raise ValueError(f'unknown map product: {product!r}')
    if background not in ('crop', 'annulus', 'none'):
        raise ValueError(f'unknown background region: {background!r}')
    if background == 'none':
        return f'{PSF_TABLE_PREFIX}_{product}_none'
    return f'{PSF_TABLE_PREFIX}_{product}_{background}_{"dc" if fit_dc else "nodc"}'


# Per-map-product base tables (no DC). Both products now use the annulus sky, so
# hpf mirrors jsmap (base = annulus-nodc, DC variant below); the older hpf
# crop-nodc product was retired when hpf was refit on the JScanam-derived beam.
PSF_PRODUCT_TABLES = {
    'hpf': psf_results_table_for_product('hpf', 'annulus', False),
    'jsmap': psf_results_table_for_product('jsmap', 'annulus', False),
}
PSF_HPF_TABLE = PSF_PRODUCT_TABLES['hpf']

# DC-in-fit variants the view can also point at (the adopted product is
# jsmap-annulus-dc). Keyed by '{map}-{region}-dc'.
PSF_VARIANT_TABLES = {
    'hpf-annulus-dc': psf_results_table_for_product('hpf', 'annulus', True),
    'jsmap-annulus-dc': psf_results_table_for_product('jsmap', 'annulus', True),
}
PSF_ADOPTED_RESULTS_TABLE = psf_results_table_for_product('jsmap', 'annulus', True)
# Everything the psffitting_python view may be pointed at (select_map_product).
PSF_SELECTABLE_TABLES = {**PSF_PRODUCT_TABLES, **PSF_VARIANT_TABLES}

PSF_REFERENCE_TABLE = 'psffitting_IDL'
FALLBACK_PSF_REFERENCE_TABLE = 'psffitting_archive'
LEGACY_PSF_RESULTS_TABLE = 'psffitting'
PSF_OBSERVATION_REVIEW_TABLE = 'psf_observation_review'
PSF_SOURCE_CLASSIFICATION_TABLE = 'psf_source_classification'
PSF_SOURCE_SIMBAD_TABLE = 'psf_source_simbad'
# Cirrus/confusion review flags are graded: 0 (none), 1, or 2.
LEVEL_FLAG_COLUMNS = {
    'cirrus_70_flag',
    'cirrus_100_flag',
    'cirrus_160_flag',
    'confusion_70_flag',
    'confusion_100_flag',
    'confusion_160_flag',
}
OBSERVATION_REVIEW_COLUMNS = {
    'cirrus_70_flag',
    'cirrus_100_flag',
    'cirrus_160_flag',
    'confusion_70_flag',
    'confusion_100_flag',
    'confusion_160_flag',
    'large_offset_flag',
    'notes',
    'last_checked',
}
SOURCE_CLASSIFICATION_COLUMNS = {
    'classification_flag',
    'notes',
}


def _quote_identifier(name: str) -> str:
    """Return a safely quoted SQLite identifier."""
    text = str(name)
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', text):
        raise ValueError(f'Unsafe SQL identifier: {name!r}')
    return f'"{text}"'


def _finite_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        value = float(value)
    except Exception:
        return None
    return value if math.isfinite(value) else None


def _flag_level(value: Any) -> int:
    """Normalise a graded cirrus/confusion review flag to 0, 1, or 2."""
    if value is None:
        return 0
    try:
        if pd.isna(value):
            return 0
    except Exception:
        pass
    text = str(value).strip().lower()
    if text in {'', 'none', 'null', 'nan', 'false', 'f', 'no', 'n'}:
        return 0
    if text in {'true', 't', 'yes', 'y'}:
        return 1
    try:
        level = int(float(value))
    except Exception:
        return 0
    return max(0, min(level, 2))


def _decimal_year(value: Any, fallback: float = 2011.5) -> float:
    ts = pd.to_datetime(value, utc=True, errors='coerce')
    if pd.isna(ts):
        return float(fallback)
    start = pd.Timestamp(year=ts.year, month=1, day=1, tz='UTC')
    end = pd.Timestamp(year=ts.year + 1, month=1, day=1, tz='UTC')
    return float(ts.year + (ts - start) / (end - start))


def datetime_now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _propagate_catalog_position(ra: float,
                                dec: float,
                                pmra_masyr: float | None,
                                pmdec_masyr: float | None,
                                from_epoch: float,
                                to_epoch: float) -> tuple[float, float]:
    """Propagate ICRS position using catalog PM convention, pmra includes cos(dec)."""
    pmra = _finite_float_or_none(pmra_masyr)
    pmdec = _finite_float_or_none(pmdec_masyr)
    if pmra is None or pmdec is None:
        return float(ra), float(dec)
    dt = float(to_epoch) - float(from_epoch)
    cos_dec = math.cos(math.radians(float(dec)))
    if cos_dec == 0:
        cos_dec = 1e-10
    ra_new = float(ra) + (pmra / 1000.0 / 3600.0) * dt / cos_dec
    dec_new = float(dec) + (pmdec / 1000.0 / 3600.0) * dt
    return ra_new % 360.0, dec_new

# Path prefix in the database → local data root
# AllFits.path entries contain the substring 'herschel-archive/auto/' followed
# by the relative path we need. remap_path() in psf_photometry.py handles the
# translation, but DB queries return the raw stored value.


class HerschelDB:
    """Thin wrapper around the herscheldb SQLite database."""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB
        if not self.db_path.exists():
            raise FileNotFoundError(f'Database not found: {self.db_path}')
        self._con: sqlite3.Connection | None = None

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def connect(self) -> None:
        self._con = sqlite3.connect(self.db_path)
        self._con.row_factory = sqlite3.Row

    def close(self) -> None:
        if self._con:
            self._con.close()
            self._con = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.close()

    @property
    def con(self) -> sqlite3.Connection:
        if self._con is None:
            self.connect()
        return self._con

    def _fetchdf(self, sql: str, params: Any = ()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.con, params=params)

    # ------------------------------------------------------------------
    # Read: observations
    # ------------------------------------------------------------------

    def get_fits_for_obsid(self, obsid: str | int) -> pd.DataFrame:
        """Return all AllFits rows whose obsid column contains the given ObsID.

        AllFits.obsid is a string like '1342214157,1342214158' (comma-separated
        when two scans were combined).
        """
        obsid = str(obsid)
        return self._fetchdf(
            'SELECT * FROM "AllFits" WHERE obsid LIKE ?',
            (f'%{obsid}%',),
        )

    def get_alt_maps_for_obsid(self, obsid: str | int,
                               product: str) -> pd.DataFrame:
        """Return alt_maps rows (JScanam) for one ObsID and product.

        Built by ``catalog_alt_maps.py``.  Columns wavelnth/file/path mirror the
        AllFits fields the fitter reads, so ``run_one_obsid`` can override the map
        file per wavelength without any other change.  Empty if the table is
        absent (alt maps were never catalogued) or no rows match.
        """
        obsid = str(obsid)
        try:
            return self._fetchdf(
                'SELECT wavelnth, file, path FROM alt_maps '
                'WHERE product = ? AND obsid LIKE ?',
                (product, f'%{obsid}%'),
            )
        except Exception:
            return pd.DataFrame(columns=['wavelnth', 'file', 'path'])

    def get_nominal_radec(self, obsid: str | int) -> tuple[float, float] | None:
        """Return (ra_nom, dec_nom) from AllFits for this obsid.

        ra_nom/dec_nom is the observer-submitted nominal target position.  The
        fitting pipeline treats it as the epoch-2000 reference used for catalog
        matching and separately propagates matched catalog starts to the
        observation epoch.
        Returns None if no AllFits rows found.
        """
        obsid = str(obsid)
        rows = self._fetchdf(
            'SELECT ra_nom, dec_nom FROM "AllFits" WHERE obsid LIKE ? LIMIT 1',
            (f'%{obsid}%',),
        )
        if rows.empty:
            return None
        return (float(rows.iloc[0]['ra_nom']), float(rows.iloc[0]['dec_nom']))

    def get_idl_source_positions(self, obsid: int | str) -> list[dict]:
        """Return fitted source positions from the IDL reference table.

        Returns [{name, ra, de}, ...] — one entry per unique source name,
        using the first wavelength's coordinates (ra/de are the same across
        wavelengths for the same ObsID).  Ordered so the source with the
        smallest total offset appears first (primary source first).
        Returns [] if no archive entries exist for this ObsID.
        """
        obsid = int(obsid)
        table = self.get_psf_reference_table()
        rows = self._fetchdf(
            f'''SELECT name, ra, de
               FROM {table}
               WHERE ObsId = ?
               GROUP BY name''',
            (obsid,),
        )
        if rows.empty:
            return []
        return [{'name': str(r['name']), 'ra': float(r['ra']), 'de': float(r['de'])}
                for _, r in rows.iterrows()]

    def get_all_obsids(self) -> list[int]:
        """Return the IDL-style list of ObsIDs to process for a full PSF run.

        generic_psf_fitting_hsa.pro builds this from AllFits, not from the
        resolved-modelling pacs_model_batch_input table.  It selects map files
        whose names look like HSA products, including downloaded photProject,
        HPF, and JScanam maps.  It groups by the literal AllFits.obsid value and
        uses the first ObsID when that value is a comma-separated pair such as
        "1342186612,1342186613".
        """
        rows = self._fetchdf(
            '''SELECT obsid
               FROM "AllFits"
               WHERE LOWER(COALESCE(file, '')) LIKE '%hpppmap%'
                  OR LOWER(COALESCE(file, '')) LIKE '%hpfmap%'
                  OR LOWER(COALESCE(file, '')) LIKE '%hppjsmap%'
               GROUP BY obsid
               ORDER BY CAST(
                   CASE
                       WHEN instr(obsid, ',') > 0
                       THEN substr(obsid, 1, instr(obsid, ',') - 1)
                       ELSE obsid
                   END AS INTEGER
               )'''
        )
        obsids: list[int] = []
        seen: set[int] = set()
        for value in rows['obsid'].tolist():
            if pd.isna(value):
                continue
            first = str(value).split(',')[0].strip()
            if not first:
                continue
            obsid = int(first)
            if obsid not in seen:
                seen.add(obsid)
                obsids.append(obsid)
        return obsids

    def filter_obsids_without_psf_results(self, obsids: list[int] | list[str],
                                          table: str = PSF_RESULTS_TABLE
                                          ) -> list[int]:
        """Keep only ObsIDs that have no rows in a PSF result table."""
        obsids_int = [int(o) for o in obsids]
        if not obsids_int:
            return []
        self.ensure_psf_results_table(table=table)
        qtable = _quote_identifier(table)
        unique_obsids = sorted(set(obsids_int))
        placeholders = ','.join('?' for _ in unique_obsids)
        rows = self.con.execute(
            f'''SELECT DISTINCT ObsId
                FROM {qtable}
                WHERE ObsId IN ({placeholders})''',
            unique_obsids,
        ).fetchall()
        existing = {int(r[0]) for r in rows}
        return [obsid for obsid in obsids_int if obsid not in existing]

    def get_review_obsids(self,
                          classification_flags: tuple[int, ...] | list[int] | None = (1, 3),
                          order_by: str = 'chisq',
                          descending: bool = True,
                          limit: int | None = None,
                          unchecked_only: bool = False) -> list[int]:
        """Return ObsIDs useful for manual fit review.

        The default is the main debris-disc sample, ordered by decreasing
        reduced chi-squared so the worst fits appear first.
        """
        self.ensure_psf_review_tables()
        where = []
        params: list[Any] = []
        if classification_flags:
            placeholders = ','.join('?' for _ in classification_flags)
            where.append(f'c.classification_flag IN ({placeholders})')
            params.extend(int(v) for v in classification_flags)
        if unchecked_only:
            where.append(
                "(o.last_checked IS NULL OR TRIM(CAST(o.last_checked AS TEXT)) = '')")

        where_sql = f'WHERE {" AND ".join(where)}' if where else ''
        sort_exprs = {
            'chisq': 'sort_chisq',
            'chisq_dof': 'sort_chisq',
            'obsid': 'p.ObsId',
            'name': 'name',
            'classification': 'classification_flag',
            'last_checked': 'last_checked',
        }
        sort_expr = sort_exprs.get(order_by, 'sort_chisq')
        direction = 'DESC' if descending else 'ASC'
        limit_sql = ''
        if limit is not None:
            limit_sql = ' LIMIT ?'
            params.append(max(int(limit), 0))

        rows = self._fetchdf(
            f'''
            SELECT
                p.ObsId,
                MAX(COALESCE(p.chisq_dof, -1.0)) AS sort_chisq,
                MIN(c.name) AS name,
                MIN(c.classification_flag) AS classification_flag,
                MAX(o.last_checked) AS last_checked
            FROM {PSF_RESULTS_TABLE} AS p
            JOIN {PSF_SOURCE_CLASSIFICATION_TABLE} AS c
              ON p.ObsId = c.obsid AND p.name = c.name
            LEFT JOIN {PSF_OBSERVATION_REVIEW_TABLE} AS o
              ON o.obsid = p.ObsId
            {where_sql}
            GROUP BY p.ObsId
            ORDER BY {sort_expr} {direction}, p.ObsId ASC
            {limit_sql}
            ''',
            tuple(params),
        )
        return [int(v) for v in rows['ObsId'].tolist()]

    def get_obsids_from_query(self,
                              sql: str,
                              params: Any = (),
                              obsid_column: str | None = None) -> list[int]:
        """Return an ordered, de-duplicated ObsID list from a custom query.

        The query must be a SELECT or WITH query.  If obsid_column is omitted,
        the method looks for ObsId, obsid, or OBSID, then falls back to the
        first returned column.
        """
        text = str(sql).lstrip().lower()
        if not (text.startswith('select') or text.startswith('with')):
            raise ValueError('ObsID query must be a SELECT or WITH statement')
        self.ensure_psf_review_tables()
        rows = self._fetchdf(sql, params=params)
        if rows.empty:
            return []

        if obsid_column is None:
            for candidate in ('ObsId', 'obsid', 'OBSID'):
                if candidate in rows.columns:
                    obsid_column = candidate
                    break
            else:
                obsid_column = str(rows.columns[0])
        if obsid_column not in rows.columns:
            raise ValueError(
                f'ObsID column {obsid_column!r} is not in query results: '
                f'{list(rows.columns)!r}')

        obsids: list[int] = []
        seen: set[int] = set()
        for value in rows[obsid_column].tolist():
            if pd.isna(value):
                continue
            obsid = int(value)
            if obsid not in seen:
                seen.add(obsid)
                obsids.append(obsid)
        return obsids

    # ------------------------------------------------------------------
    # Read/write: cached external sky catalogues
    # ------------------------------------------------------------------

    def _ensure_columns(self, table: str, columns: dict[str, str]) -> None:
        existing = {
            str(row[1])
            for row in self.con.execute(f'PRAGMA table_info({table})').fetchall()
        }
        for name, sql_type in columns.items():
            if name not in existing:
                self.con.execute(f'ALTER TABLE {table} ADD COLUMN {name} {sql_type}')

    def _drop_column_if_exists(self, table: str, column: str) -> bool:
        """Drop a SQLite column when supported; return whether it was removed."""
        qtable = _quote_identifier(table)
        qcol = _quote_identifier(column)
        existing = {
            str(row[1])
            for row in self.con.execute(f'PRAGMA table_info({qtable})').fetchall()
        }
        if column not in existing:
            return False
        try:
            self.con.execute(f'ALTER TABLE {qtable} DROP COLUMN {qcol}')
        except sqlite3.OperationalError:
            return False
        self.con.commit()
        return True

    def ensure_external_catalog_tables(self) -> None:
        """Create cached Tycho-2/Simbad catalogue tables if they are absent."""
        self.con.execute(
            '''CREATE TABLE IF NOT EXISTS tycho2_sources (
                   tyc_id TEXT PRIMARY KEY,
                   ra REAL NOT NULL,
                   dec REAL NOT NULL,
                   pmra REAL DEFAULT NULL,
                   pmdec REAL DEFAULT NULL,
                   bt_mag REAL DEFAULT NULL,
                   vt_mag REAL DEFAULT NULL,
                   hip INTEGER DEFAULT NULL,
                   coord_epoch REAL DEFAULT 2000.0
               )'''
        )
        self.con.execute(
            '''CREATE TABLE IF NOT EXISTS simbad_sources (
                   main_id TEXT PRIMARY KEY,
                   ra REAL NOT NULL,
                   dec REAL NOT NULL,
	                   otype TEXT DEFAULT NULL,
	                   sp_type TEXT DEFAULT NULL,
	                   flux_v REAL DEFAULT NULL,
	                   flux_g REAL DEFAULT NULL,
	                   pmra REAL DEFAULT NULL,
	                   pmdec REAL DEFAULT NULL,
	                   coord_epoch REAL DEFAULT 2000.0,
	                   ids TEXT DEFAULT NULL
	               )'''
        )
        self.con.execute(
            '''CREATE TABLE IF NOT EXISTS external_catalog_queries (
                   catalog TEXT NOT NULL,
                   center_ra REAL NOT NULL,
                   center_dec REAL NOT NULL,
                   radius_arcsec REAL NOT NULL,
                   queried_at TEXT DEFAULT NULL,
                   status TEXT DEFAULT NULL,
                   n_sources INTEGER DEFAULT NULL,
                   error TEXT DEFAULT NULL,
                   PRIMARY KEY (catalog, center_ra, center_dec, radius_arcsec)
	               )'''
        )
        self._ensure_columns('simbad_sources', {
            'pmra': 'REAL DEFAULT NULL',
            'pmdec': 'REAL DEFAULT NULL',
            'coord_epoch': 'REAL DEFAULT 2000.0',
            'ids': 'TEXT DEFAULT NULL',
        })
        self.con.commit()

    def write_tycho2_sources(self, rows: list[dict]) -> None:
        """Insert/update cached Tycho-2 sources."""
        self.ensure_external_catalog_tables()
        for r in rows:
            self.con.execute(
                '''INSERT INTO tycho2_sources (
                       tyc_id, ra, dec, pmra, pmdec, bt_mag, vt_mag, hip,
                       coord_epoch)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(tyc_id) DO UPDATE SET
                       ra = excluded.ra,
                       dec = excluded.dec,
                       pmra = excluded.pmra,
                       pmdec = excluded.pmdec,
                       bt_mag = excluded.bt_mag,
                       vt_mag = excluded.vt_mag,
                       hip = excluded.hip,
                       coord_epoch = excluded.coord_epoch''',
                (
                    str(r['tyc_id']),
                    float(r['ra']),
                    float(r['dec']),
                    r.get('pmra'),
                    r.get('pmdec'),
                    r.get('bt_mag'),
                    r.get('vt_mag'),
                    r.get('hip'),
                    r.get('coord_epoch', 2000.0),
                ),
            )
        self.con.commit()

    def write_simbad_sources(self, rows: list[dict]) -> None:
        """Insert/update cached Simbad sources."""
        self.ensure_external_catalog_tables()
        for r in rows:
            self.con.execute(
                '''INSERT INTO simbad_sources (
	                       main_id, ra, dec, otype, sp_type, flux_v, flux_g,
	                       pmra, pmdec, coord_epoch, ids)
	                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
	                   ON CONFLICT(main_id) DO UPDATE SET
	                       ra = excluded.ra,
	                       dec = excluded.dec,
	                       otype = excluded.otype,
	                       sp_type = excluded.sp_type,
	                       flux_v = excluded.flux_v,
	                       flux_g = excluded.flux_g,
	                       pmra = excluded.pmra,
	                       pmdec = excluded.pmdec,
	                       coord_epoch = excluded.coord_epoch,
	                       ids = COALESCE(excluded.ids, simbad_sources.ids)''',
                (
                    str(r['main_id']),
                    float(r['ra']),
                    float(r['dec']),
                    r.get('otype'),
                    r.get('sp_type'),
                    r.get('flux_v'),
                    r.get('flux_g'),
                    r.get('pmra'),
                    r.get('pmdec'),
                    r.get('coord_epoch', 2000.0),
                    r.get('ids'),
                ),
            )
        self.con.commit()

    def record_external_catalog_query(self,
                                      catalog: str,
                                      center_ra: float,
                                      center_dec: float,
                                      radius_arcsec: float,
                                      queried_at: str,
                                      status: str,
                                      n_sources: int | None = None,
                                      error: str | None = None) -> None:
        """Record a completed/failed catalogue query region."""
        self.ensure_external_catalog_tables()
        self.con.execute(
            '''INSERT INTO external_catalog_queries (
                   catalog, center_ra, center_dec, radius_arcsec,
                   queried_at, status, n_sources, error)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(catalog, center_ra, center_dec, radius_arcsec)
               DO UPDATE SET
                   queried_at = excluded.queried_at,
                   status = excluded.status,
                   n_sources = excluded.n_sources,
                   error = excluded.error''',
            (
                str(catalog),
                float(center_ra),
                float(center_dec),
                float(radius_arcsec),
                str(queried_at),
                str(status),
                n_sources,
                error,
            ),
        )
        self.con.commit()

    def has_external_catalog_query(self,
                                   catalog: str,
                                   center_ra: float,
                                   center_dec: float,
                                   radius_arcsec: float) -> bool:
        """Return True when a successful query for the exact region is cached."""
        self.ensure_external_catalog_tables()
        rows = self._fetchdf(
            '''SELECT status FROM external_catalog_queries
               WHERE catalog = ? AND center_ra = ? AND center_dec = ?
                 AND radius_arcsec = ? AND status = 'ok'
               LIMIT 1''',
            (str(catalog), float(center_ra), float(center_dec), float(radius_arcsec)),
        )
        return not rows.empty

    def get_external_catalog_sources_near(
            self,
            ra: float,
            dec: float,
            radius_arcsec: float,
            catalogs: tuple[str, ...] | list[str] = ('tycho2', 'simbad'),
            observation_epoch: float = 2011.5,
    ) -> list[dict]:
        """Return cached Tycho-2/Simbad rows near a position, propagated to epoch.

        Both Tycho-2 (``_RAJ2000``) and Simbad cached coordinates are epoch
        2000.0; proper motions carry them to ``observation_epoch``.
        """
        if not self.table_exists('tycho2_sources') and not self.table_exists('simbad_sources'):
            return []

        ra0 = float(ra)
        dec0 = float(dec)
        radius_arcsec = float(radius_arcsec)
        # Loose SQL prefilter; exact filtering is done after PM propagation.
        radius_deg = (radius_arcsec + 60.0) / 3600.0
        dec_min = dec0 - radius_deg
        dec_max = dec0 + radius_deg
        cos_dec = math.cos(math.radians(dec0))
        if cos_dec == 0:
            cos_dec = 1e-10

        sources: list[dict] = []
        wanted = {str(c).lower() for c in catalogs}

        if 'tycho2' in wanted and self.table_exists('tycho2_sources'):
            rows = self._fetchdf(
                '''SELECT tyc_id, ra, dec, coord_epoch, pmra, pmdec, vt_mag, bt_mag
                   FROM tycho2_sources
                   WHERE dec BETWEEN ? AND ?''',
                (dec_min, dec_max),
            )
            for _, r in rows.iterrows():
                coord_epoch = _finite_float_or_none(r['coord_epoch']) or 2000.0
                ra_plot, dec_plot = _propagate_catalog_position(
                    float(r['ra']), float(r['dec']),
                    r.get('pmra'), r.get('pmdec'),
                    coord_epoch, observation_epoch)
                dra = ((ra_plot - ra0 + 180.0) % 360.0) - 180.0
                sep = math.hypot(dra * cos_dec, dec_plot - dec0) * 3600.0
                if sep <= radius_arcsec:
                    tid = str(r['tyc_id'])
                    mag = _finite_float_or_none(r.get('vt_mag'))
                    if mag is None:
                        mag = _finite_float_or_none(r.get('bt_mag'))
                    sources.append({
                        'catalog': 'Tycho-2',
                        'source_id': tid,
                        'label': f'TYC {tid}',
                        'ra': ra_plot,
                        'dec': dec_plot,
                        'catalog_ra': float(r['ra']),
                        'catalog_dec': float(r['dec']),
                        'coord_epoch': coord_epoch,
                        'plot_epoch': float(observation_epoch),
                        'pmra': _finite_float_or_none(r.get('pmra')),
                        'pmdec': _finite_float_or_none(r.get('pmdec')),
                        'sep_arcsec': sep,
                        'mag': mag,
                    })

        if 'simbad' in wanted and self.table_exists('simbad_sources'):
            simbad_cols = {
                str(row[1])
                for row in self.con.execute('PRAGMA table_info(simbad_sources)').fetchall()
            }
            pmra_expr = 'pmra' if 'pmra' in simbad_cols else 'NULL AS pmra'
            pmdec_expr = 'pmdec' if 'pmdec' in simbad_cols else 'NULL AS pmdec'
            epoch_expr = ('coord_epoch' if 'coord_epoch' in simbad_cols
                          else '2000.0 AS coord_epoch')
            rows = self._fetchdf(
                f'''SELECT main_id, ra, dec, otype,
                           {pmra_expr}, {pmdec_expr}, {epoch_expr}
                   FROM simbad_sources
                   WHERE dec BETWEEN ? AND ?''',
                (dec_min, dec_max),
            )
            for _, r in rows.iterrows():
                coord_epoch = _finite_float_or_none(r['coord_epoch']) or 2000.0
                ra_plot, dec_plot = _propagate_catalog_position(
                    float(r['ra']), float(r['dec']),
                    r.get('pmra'), r.get('pmdec'),
                    coord_epoch, observation_epoch)
                dra = ((ra_plot - ra0 + 180.0) % 360.0) - 180.0
                sep = math.hypot(dra * cos_dec, dec_plot - dec0) * 3600.0
                if sep <= radius_arcsec:
                    mid = str(r['main_id'])
                    sources.append({
                        'catalog': 'Simbad',
                        'source_id': mid,
                        'label': mid,
                        'ra': ra_plot,
                        'dec': dec_plot,
                        'catalog_ra': float(r['ra']),
                        'catalog_dec': float(r['dec']),
                        'coord_epoch': coord_epoch,
                        'plot_epoch': float(observation_epoch),
                        'pmra': _finite_float_or_none(r.get('pmra')),
                        'pmdec': _finite_float_or_none(r.get('pmdec')),
                        'sep_arcsec': sep,
                        'otype': None if pd.isna(r['otype']) else str(r['otype']),
                    })

        sources.sort(key=lambda r: (float(r['sep_arcsec']), str(r['catalog']), str(r['source_id'])))
        return sources

    # ------------------------------------------------------------------
    # Read/write: normalized PSF review tables
    # ------------------------------------------------------------------

    def ensure_psf_review_tables(self) -> None:
        """Create normalized review tables without modifying legacy DD rows."""
        self.con.execute(
            f'''CREATE TABLE IF NOT EXISTS {PSF_OBSERVATION_REVIEW_TABLE} (
                   obsid INTEGER PRIMARY KEY,
                   proposal TEXT DEFAULT NULL,
                   name TEXT DEFAULT NULL,
                   cirrus_70_flag INTEGER DEFAULT 0,
                   cirrus_100_flag INTEGER DEFAULT 0,
                   cirrus_160_flag INTEGER DEFAULT 0,
                   confusion_70_flag INTEGER DEFAULT 0,
                   confusion_100_flag INTEGER DEFAULT 0,
                   confusion_160_flag INTEGER DEFAULT 0,
                   large_offset_flag INTEGER DEFAULT 0,
                   notes TEXT DEFAULT NULL,
                   last_checked TEXT DEFAULT NULL
               )'''
        )
        self.con.execute(
            f'''CREATE TABLE IF NOT EXISTS {PSF_SOURCE_CLASSIFICATION_TABLE} (
                   obsid INTEGER NOT NULL,
                   name TEXT NOT NULL,
                   classification_flag INTEGER DEFAULT NULL,
                   notes TEXT DEFAULT NULL,
                   classification_source TEXT DEFAULT NULL,
                   PRIMARY KEY (obsid, name)
               )'''
        )
        self.con.execute(
            f'''CREATE TABLE IF NOT EXISTS {PSF_SOURCE_SIMBAD_TABLE} (
                   obsid INTEGER NOT NULL,
                   name TEXT NOT NULL,
                   simbad_name TEXT DEFAULT NULL,
                   match_source TEXT DEFAULT NULL,
                   match_sep_arcsec REAL DEFAULT NULL,
                   updated_at TEXT DEFAULT NULL,
                   PRIMARY KEY (obsid, name)
               )'''
        )
        self._drop_column_if_exists(
            PSF_SOURCE_CLASSIFICATION_TABLE, 'last_checked')
        # Drop the vestigial legacy_dd_name provenance column (the DD_classification
        # table it referenced has been removed) so a fresh build and an existing DB
        # share the same schema.
        for table in (PSF_OBSERVATION_REVIEW_TABLE,
                      PSF_SOURCE_CLASSIFICATION_TABLE,
                      PSF_SOURCE_SIMBAD_TABLE):
            self._drop_column_if_exists(table, 'legacy_dd_name')
        self.con.commit()

    def get_allfits_review_observations(self) -> list[dict]:
        """Return one review row per AllFits map-product ObsID."""
        rows = self._fetchdf(
            '''SELECT no, obsid, proposal, object
               FROM "AllFits"
               WHERE LOWER(COALESCE(file, '')) LIKE '%hpppmap%'
                  OR LOWER(COALESCE(file, '')) LIKE '%hpfmap%'
                  OR LOWER(COALESCE(file, '')) LIKE '%hppjsmap%'
               ORDER BY CAST(
                   CASE
                       WHEN instr(obsid, ',') > 0
                       THEN substr(obsid, 1, instr(obsid, ',') - 1)
                       ELSE obsid
                   END AS INTEGER
               ), no'''
        )
        out: list[dict] = []
        seen: set[int] = set()
        for _, row in rows.iterrows():
            if pd.isna(row['obsid']):
                continue
            first = str(row['obsid']).split(',')[0].strip()
            if not first:
                continue
            obsid = int(first)
            if obsid in seen:
                continue
            seen.add(obsid)
            name = '' if pd.isna(row['object']) else str(row['object']).strip()
            proposal = None if pd.isna(row['proposal']) else str(row['proposal'])
            out.append({'obsid': obsid, 'proposal': proposal, 'name': name})
        return out

    @staticmethod
    def _row_dict(row: pd.Series) -> dict:
        return {k: (None if pd.isna(v) else v) for k, v in row.items()}

    def _observation_epoch(self, obsid: int, fallback: float = 2011.5) -> float:
        # The two PACS wavelengths of an ObsID are observed simultaneously, so
        # every AllFits row in the group carries the same "date-obs".  Taking
        # the first by wavelength (LIMIT 1) is therefore well-defined: verified
        # 2026-06-13 that all 2284 ObsID groups have a single distinct date-obs.
        rows = self._fetchdf(
            '''SELECT "date-obs"
               FROM "AllFits"
               WHERE obsid LIKE ?
               ORDER BY wavelnth
               LIMIT 1''',
            (f'%{int(obsid)}%',),
        )
        if rows.empty:
            return float(fallback)
        return _decimal_year(rows.iloc[0]['date-obs'], fallback=fallback)

    def _nearest_cached_simbad(self,
                               ra: float | None,
                               dec: float | None,
                               obsid: int,
                               radius_arcsec: float = 6.0
                               ) -> tuple[str, float | None]:
        """Return nearest cached Simbad name to a fitted source, if available."""
        if ra is None or dec is None or not self.table_exists('simbad_sources'):
            return '', None
        try:
            ra0 = float(ra)
            dec0 = float(dec)
        except Exception:
            return '', None
        if not math.isfinite(ra0) or not math.isfinite(dec0):
            return '', None
        simbad_cols = {
            str(row[1])
            for row in self.con.execute('PRAGMA table_info(simbad_sources)').fetchall()
        }
        pmra_expr = 'pmra' if 'pmra' in simbad_cols else 'NULL AS pmra'
        pmdec_expr = 'pmdec' if 'pmdec' in simbad_cols else 'NULL AS pmdec'
        epoch_expr = 'coord_epoch' if 'coord_epoch' in simbad_cols else 'NULL AS coord_epoch'
        radius_deg = (float(radius_arcsec) + 60.0) / 3600.0
        rows = self._fetchdf(
            f'''SELECT main_id, ra, dec, {pmra_expr}, {pmdec_expr}, {epoch_expr}
                FROM simbad_sources
                WHERE dec BETWEEN ? AND ?''',
            (dec0 - radius_deg, dec0 + radius_deg),
        )
        if rows.empty:
            return '', None
        obs_epoch = self._observation_epoch(int(obsid))
        cos_dec = math.cos(math.radians(dec0)) or 1e-10
        best: tuple[float, str] | None = None
        for _, row in rows.iterrows():
            if pd.isna(row['ra']) or pd.isna(row['dec']):
                continue
            coord_epoch = _finite_float_or_none(row.get('coord_epoch')) or 2000.0
            ra_plot, dec_plot = _propagate_catalog_position(
                float(row['ra']), float(row['dec']),
                row.get('pmra'), row.get('pmdec'),
                coord_epoch, obs_epoch)
            dra = ((ra_plot - ra0 + 180.0) % 360.0) - 180.0
            sep = math.hypot(dra * cos_dec, dec_plot - dec0) * 3600.0
            if sep <= radius_arcsec:
                item = (float(sep), str(row['main_id']))
                if best is None or item < best:
                    best = item
        if best is None:
            return '', None
        return best[1], best[0]

    def _source_seed(self, source: dict) -> tuple[dict, dict]:
        """Build source-classification and source-Simbad seed rows.

        New PSF sources start unclassified (flag 5) for the fitinspector to
        review; the Simbad name is the nearest cached cross-match, if any.
        """
        obsid = int(source['obsid'])
        name = str(source['name'])
        simbad, sep = self._nearest_cached_simbad(
            source.get('ra'), source.get('dec'), obsid)

        classification = {
            'obsid': obsid,
            'name': name,
            'classification_flag': 5,
            'notes': None,
            'classification_source': 'new_psf_source',
        }
        simbad_row = {
            'obsid': obsid,
            'name': name,
            'simbad_name': simbad or None,
            'match_source': 'nearest_simbad' if simbad else None,
            'match_sep_arcsec': sep,
            'updated_at': datetime_now_utc(),
        }
        return classification, simbad_row

    def _current_psf_sources(self,
                             obsid: int | None = None,
                             table: str = PSF_RESULTS_TABLE) -> list[dict]:
        if not self.table_exists(table):
            return []
        qtable = _quote_identifier(table)
        where = ''
        params: tuple[Any, ...] = ()
        if obsid is not None:
            where = 'WHERE ObsId = ?'
            params = (int(obsid),)
        rows = self._fetchdf(
            f'''SELECT ObsId AS obsid, name,
                       AVG(ra) AS ra, AVG(de) AS dec,
                       COUNT(*) AS n_wav
                FROM {qtable}
                {where}
                GROUP BY ObsId, name
                ORDER BY ObsId, name''',
            params,
        )
        return [self._row_dict(r) for _, r in rows.iterrows()]

    def seed_psf_observation_review(self, replace: bool = False) -> int:
        """Seed one unreviewed per-ObsID review row per AllFits map product.

        ``replace=True`` rebuilds the table from scratch; ``replace=False`` only
        inserts rows for ObsIDs that are missing, leaving existing review edits
        untouched.
        """
        self.ensure_psf_review_tables()
        if replace:
            self.con.execute(f'DELETE FROM {PSF_OBSERVATION_REVIEW_TABLE}')
        count = 0
        for obs in self.get_allfits_review_observations():
            values = {
                'obsid': int(obs['obsid']),
                'proposal': obs.get('proposal'),
                'name': obs.get('name'),
                'cirrus_70_flag': 0,
                'cirrus_100_flag': 0,
                'cirrus_160_flag': 0,
                'confusion_70_flag': 0,
                'confusion_100_flag': 0,
                'confusion_160_flag': 0,
                'large_offset_flag': 0,
                'notes': None,
                'last_checked': None,
            }
            cols = list(values)
            placeholders = ','.join('?' for _ in cols)
            self.con.execute(
                f'''INSERT INTO {PSF_OBSERVATION_REVIEW_TABLE}
                    ({", ".join(cols)}) VALUES ({placeholders})
                    ON CONFLICT(obsid) DO NOTHING''',
                tuple(values[col] for col in cols),
            )
            count += 1
        self.con.commit()
        return count

    def sync_review_sources_for_obsid(self,
                                      obsid: int | str,
                                      table: str = PSF_RESULTS_TABLE,
                                      remove_stale: bool = True) -> int:
        """Make live per-source review tables match current fitted sources."""
        self.ensure_psf_review_tables()
        obsid = int(obsid)
        sources = self._current_psf_sources(obsid=obsid, table=table)
        names = {str(s['name']) for s in sources}
        if remove_stale:
            if names:
                placeholders = ','.join('?' for _ in names)
                params = [obsid, *sorted(names)]
                self.con.execute(
                    f'''DELETE FROM {PSF_SOURCE_CLASSIFICATION_TABLE}
                        WHERE obsid = ? AND name NOT IN ({placeholders})''',
                    params,
                )
                self.con.execute(
                    f'''DELETE FROM {PSF_SOURCE_SIMBAD_TABLE}
                        WHERE obsid = ? AND name NOT IN ({placeholders})''',
                    params,
                )
            else:
                self.con.execute(
                    f'DELETE FROM {PSF_SOURCE_CLASSIFICATION_TABLE} WHERE obsid = ?',
                    (obsid,),
                )
                self.con.execute(
                    f'DELETE FROM {PSF_SOURCE_SIMBAD_TABLE} WHERE obsid = ?',
                    (obsid,),
                )

        inserted = 0
        for source in sources:
            name = str(source['name'])
            exists = self.con.execute(
                f'''SELECT 1 FROM {PSF_SOURCE_CLASSIFICATION_TABLE}
                    WHERE obsid = ? AND name = ? LIMIT 1''',
                (obsid, name),
            ).fetchone()
            simbad_exists = self.con.execute(
                f'''SELECT 1 FROM {PSF_SOURCE_SIMBAD_TABLE}
                    WHERE obsid = ? AND name = ? LIMIT 1''',
                (obsid, name),
            ).fetchone()
            if exists and simbad_exists:
                continue
            class_row, simbad_row = self._source_seed(source)
            if not exists:
                cols = list(class_row)
                placeholders = ','.join('?' for _ in cols)
                self.con.execute(
                    f'''INSERT OR IGNORE INTO {PSF_SOURCE_CLASSIFICATION_TABLE}
                        ({", ".join(cols)}) VALUES ({placeholders})''',
                    tuple(class_row[col] for col in cols),
                )
                inserted += 1
            if not simbad_exists:
                cols = list(simbad_row)
                placeholders = ','.join('?' for _ in cols)
                self.con.execute(
                    f'''INSERT OR IGNORE INTO {PSF_SOURCE_SIMBAD_TABLE}
                        ({", ".join(cols)}) VALUES ({placeholders})''',
                    tuple(simbad_row[col] for col in cols),
                )
        self.con.commit()
        return inserted

    def sync_psf_source_simbad(self,
                               table: str = PSF_RESULTS_TABLE,
                               obsids: list[int] | list[str] | None = None,
                               refresh_blank: bool = True,
                               overwrite: bool = False,
                               remove_stale: bool = False) -> dict[str, int]:
        """Populate fitted-source review/Simbad rows from current fit results.

        This is deliberately conservative.  It inserts missing rows and, by
        default, repairs blank automatic ``psf_source_simbad`` rows once the
        ``simbad_sources`` cache has been populated.  Non-empty Simbad matches
        are left alone unless ``overwrite=True``.
        """
        self.ensure_psf_review_tables()
        counts = {
            'obsids': 0,
            'sources': 0,
            'classification_inserted': 0,
            'simbad_inserted': 0,
            'simbad_refreshed': 0,
            'stale_deleted': 0,
        }
        if not self.table_exists(table):
            return counts

        if obsids is None:
            qtable = _quote_identifier(table)
            rows = self._fetchdf(
                f'SELECT DISTINCT ObsId AS obsid FROM {qtable} ORDER BY ObsId')
            obsids = [int(v) for v in rows['obsid'].tolist() if not pd.isna(v)]
        else:
            obsids = [int(o) for o in obsids]

        for obsid in dict.fromkeys(obsids):
            sources = self._current_psf_sources(obsid=obsid, table=table)
            names = {str(s['name']) for s in sources}
            if remove_stale:
                before = self.con.total_changes
                if names:
                    placeholders = ','.join('?' for _ in names)
                    params = [obsid, *sorted(names)]
                    self.con.execute(
                        f'''DELETE FROM {PSF_SOURCE_CLASSIFICATION_TABLE}
                            WHERE obsid = ? AND name NOT IN ({placeholders})''',
                        params,
                    )
                    self.con.execute(
                        f'''DELETE FROM {PSF_SOURCE_SIMBAD_TABLE}
                            WHERE obsid = ? AND name NOT IN ({placeholders})''',
                        params,
                    )
                else:
                    self.con.execute(
                        f'''DELETE FROM {PSF_SOURCE_CLASSIFICATION_TABLE}
                            WHERE obsid = ?''',
                        (obsid,),
                    )
                    self.con.execute(
                        f'''DELETE FROM {PSF_SOURCE_SIMBAD_TABLE}
                            WHERE obsid = ?''',
                        (obsid,),
                    )
                counts['stale_deleted'] += self.con.total_changes - before

            counts['obsids'] += 1
            counts['sources'] += len(sources)
            for source in sources:
                name = str(source['name'])
                class_exists = self.con.execute(
                    f'''SELECT 1 FROM {PSF_SOURCE_CLASSIFICATION_TABLE}
                        WHERE obsid = ? AND name = ? LIMIT 1''',
                    (obsid, name),
                ).fetchone()
                simbad_existing = self.con.execute(
                    f'''SELECT simbad_name, match_source
                        FROM {PSF_SOURCE_SIMBAD_TABLE}
                        WHERE obsid = ? AND name = ?
                        LIMIT 1''',
                    (obsid, name),
                ).fetchone()

                class_row, simbad_row = self._source_seed(source)
                if not class_exists:
                    cols = list(class_row)
                    placeholders = ','.join('?' for _ in cols)
                    self.con.execute(
                        f'''INSERT OR IGNORE INTO {PSF_SOURCE_CLASSIFICATION_TABLE}
                            ({", ".join(cols)}) VALUES ({placeholders})''',
                        tuple(class_row[col] for col in cols),
                    )
                    counts['classification_inserted'] += 1

                if simbad_existing is None:
                    cols = list(simbad_row)
                    placeholders = ','.join('?' for _ in cols)
                    self.con.execute(
                        f'''INSERT OR IGNORE INTO {PSF_SOURCE_SIMBAD_TABLE}
                            ({", ".join(cols)}) VALUES ({placeholders})''',
                        tuple(simbad_row[col] for col in cols),
                    )
                    counts['simbad_inserted'] += 1
                    continue

                current_name = simbad_existing['simbad_name']
                current_match_source = simbad_existing['match_source']
                blank = current_name is None or str(current_name).strip() == ''
                automatic = (current_match_source is None
                             or str(current_match_source).strip() in {
                                 '', 'nearest_simbad'})
                should_refresh = overwrite or (refresh_blank and blank and automatic)
                if not should_refresh:
                    continue
                if simbad_row['simbad_name'] is None and not overwrite:
                    continue
                self.con.execute(
                    f'''UPDATE {PSF_SOURCE_SIMBAD_TABLE}
                        SET simbad_name = ?,
                            match_source = ?,
                            match_sep_arcsec = ?,
                            updated_at = ?
                        WHERE obsid = ? AND name = ?''',
                    (
                        simbad_row['simbad_name'],
                        simbad_row['match_source'],
                        simbad_row['match_sep_arcsec'],
                        simbad_row['updated_at'],
                        obsid,
                        name,
                    ),
                )
                counts['simbad_refreshed'] += 1
        self.con.commit()
        return counts

    def rebuild_psf_review_tables_from_current_data(self) -> dict[str, int]:
        """Recreate review tables from AllFits and the current fits.

        Discards existing review edits — observation rows reset to unflagged and
        source rows to unclassified (flag 5). For full reproduction from scratch;
        normal fitinspector use updates rows in place.
        """
        self.ensure_psf_review_tables()
        self.con.execute(f'DELETE FROM {PSF_SOURCE_SIMBAD_TABLE}')
        self.con.execute(f'DELETE FROM {PSF_SOURCE_CLASSIFICATION_TABLE}')
        obs_count = self.seed_psf_observation_review(replace=True)
        source_obsids = sorted({
            int(row['obsid'])
            for row in self._current_psf_sources(table=PSF_RESULTS_TABLE)
        })
        inserted = 0
        for obsid in source_obsids:
            inserted += self.sync_review_sources_for_obsid(
                obsid, remove_stale=True)
        return {'observation_rows': obs_count, 'source_rows': inserted}

    def get_psf_observation_review(self, obsid: int | str) -> dict | None:
        self.ensure_psf_review_tables()
        obsid = int(obsid)
        rows = self._fetchdf(
            f'SELECT * FROM {PSF_OBSERVATION_REVIEW_TABLE} WHERE obsid = ?',
            (obsid,),
        )
        if rows.empty:
            self.seed_psf_observation_review(replace=False)
            rows = self._fetchdf(
                f'SELECT * FROM {PSF_OBSERVATION_REVIEW_TABLE} WHERE obsid = ?',
                (obsid,),
            )
        if rows.empty:
            return None
        return self._row_dict(rows.iloc[0])

    def get_psf_source_review(self,
                              obsid: int | str,
                              name: str,
                              table: str = PSF_RESULTS_TABLE) -> dict | None:
        self.ensure_psf_review_tables()
        obsid = int(obsid)
        name = str(name)
        rows = self._fetchdf(
            f'''SELECT c.*, s.simbad_name, s.match_source, s.match_sep_arcsec
                FROM {PSF_SOURCE_CLASSIFICATION_TABLE} AS c
                LEFT JOIN {PSF_SOURCE_SIMBAD_TABLE} AS s
                  ON s.obsid = c.obsid AND s.name = c.name
                WHERE c.obsid = ? AND c.name = ?
                LIMIT 1''',
            (obsid, name),
        )
        if rows.empty:
            self.sync_review_sources_for_obsid(obsid, table=table, remove_stale=True)
            rows = self._fetchdf(
                f'''SELECT c.*, s.simbad_name, s.match_source, s.match_sep_arcsec
                    FROM {PSF_SOURCE_CLASSIFICATION_TABLE} AS c
                    LEFT JOIN {PSF_SOURCE_SIMBAD_TABLE} AS s
                      ON s.obsid = c.obsid AND s.name = c.name
                    WHERE c.obsid = ? AND c.name = ?
                    LIMIT 1''',
                (obsid, name),
            )
        if rows.empty:
            return None
        return self._row_dict(rows.iloc[0])

    def update_psf_observation_review(self,
                                      obsid: int | str,
                                      values: dict,
                                      proposal: str | None = None,
                                      name: str | None = None) -> None:
        self.ensure_psf_review_tables()
        obsid = int(obsid)
        allowed = {k: values[k] for k in values if k in OBSERVATION_REVIEW_COLUMNS}
        for col in LEVEL_FLAG_COLUMNS:
            if col in allowed:
                allowed[col] = _flag_level(allowed[col])
        if 'large_offset_flag' in allowed:
            allowed['large_offset_flag'] = _flag_level(allowed['large_offset_flag'])
        if proposal is not None:
            allowed['proposal'] = proposal
        if name is not None:
            allowed['name'] = name
        if not allowed:
            return
        cols = ['obsid', *allowed]
        placeholders = ','.join('?' for _ in cols)
        assignments = ', '.join(
            f'{col}=excluded.{col}' for col in cols if col != 'obsid')
        self.con.execute(
            f'''INSERT INTO {PSF_OBSERVATION_REVIEW_TABLE}
                ({", ".join(cols)}) VALUES ({placeholders})
                ON CONFLICT(obsid) DO UPDATE SET {assignments}''',
            (obsid, *[allowed[col] for col in allowed]),
        )
        self.con.commit()

    def update_psf_source_classification(self,
                                         obsid: int | str,
                                         name: str,
                                         values: dict) -> None:
        self.ensure_psf_review_tables()
        obsid = int(obsid)
        name = str(name)
        allowed = {
            k: values[k] for k in values if k in SOURCE_CLASSIFICATION_COLUMNS
        }
        if not allowed:
            return
        cols = ['obsid', 'name', *allowed]
        placeholders = ','.join('?' for _ in cols)
        assignments = ', '.join(
            f'{col}=excluded.{col}' for col in cols if col not in {'obsid', 'name'})
        self.con.execute(
            f'''INSERT INTO {PSF_SOURCE_CLASSIFICATION_TABLE}
                ({", ".join(cols)}) VALUES ({placeholders})
                ON CONFLICT(obsid, name) DO UPDATE SET {assignments}''',
            (obsid, name, *[allowed[col] for col in allowed]),
        )
        self.con.commit()

    # ------------------------------------------------------------------
    # Read: per-observation PSF fitting config
    # ------------------------------------------------------------------

    def get_psf_offset(self, obsid: int | str) -> dict | None:
        """Return psf_offset row for obsid, or None if not present."""
        obsid = int(obsid)
        rows = self._fetchdf(
            'SELECT xoff, yoff, dbltie FROM psf_offset WHERE ObsId = ?',
            (obsid,),
        )
        if rows.empty:
            return None
        r = rows.iloc[0]
        dbltie_text = '' if r['dbltie'] is None else str(r['dbltie']).strip()
        return {
            'xoff': float(r['xoff']) if r['xoff'] is not None else 0.0,
            'yoff': float(r['yoff']) if r['yoff'] is not None else 0.0,
            'dbltie': dbltie_text not in {
                '', '0', 'None', 'NULL', 'null', 'nan', 'False', 'false',
            },
        }

    def ensure_psf_offset_table(self) -> None:
        """Create psf_offset if a freshly imported DB lacks it."""
        self.con.execute(
            '''CREATE TABLE IF NOT EXISTS psf_offset (
                   ObsId INTEGER PRIMARY KEY,
                   xoff REAL,
                   yoff REAL,
                   dbltie TEXT DEFAULT NULL
               )'''
        )
        self.con.commit()

    def write_psf_offset(self, obsid: int | str, xoff: float, yoff: float,
                         dbltie: bool | str | None = None) -> None:
        """Upsert a psf_offset row for an ObsID.

        xoff/yoff are arcsec offsets from the catalog or AllFits nominal start
        to the desired fit starting position, with the historical IDL sign
        convention used by run_psf_pipeline.build_sources().
        """
        obsid = int(obsid)
        self.ensure_psf_offset_table()
        if isinstance(dbltie, str):
            dbltie_value = dbltie.strip() or None
        elif dbltie:
            dbltie_value = '1'
        else:
            dbltie_value = None
        self.con.execute(
            '''INSERT INTO psf_offset (ObsId, xoff, yoff, dbltie)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(ObsId) DO UPDATE SET
                   xoff = excluded.xoff,
                   yoff = excluded.yoff,
                   dbltie = excluded.dbltie''',
            (obsid, float(xoff), float(yoff), dbltie_value),
        )
        self.con.commit()

    def delete_psf_offset(self, obsid: int | str) -> None:
        """Remove an ObsID's psf_offset row entirely.

        A missing row means zero positional correction, so deleting is the
        canonical way to express "no offset" without leaving a redundant
        zero-valued row in the table.
        """
        obsid = int(obsid)
        self.ensure_psf_offset_table()
        self.con.execute('DELETE FROM psf_offset WHERE ObsId = ?', (obsid,))
        self.con.commit()

    def clear_psf_offset(self, obsid: int | str,
                         preserve_dbltie: bool = True) -> None:
        """Clear an ObsID's stored positional psf_offset.

        A row is only retained when it carries dbltie metadata, which is fit
        tying information rather than a positional offset.  Otherwise the row
        is deleted, because a missing row already means zero correction and a
        zero-valued non-dbltie row is redundant.
        """
        obsid = int(obsid)
        self.ensure_psf_offset_table()
        old_offset = self.get_psf_offset(obsid)
        dbltie = bool(old_offset.get('dbltie')) if old_offset else False
        if preserve_dbltie and dbltie:
            self.write_psf_offset(obsid, 0.0, 0.0, dbltie=True)
        else:
            self.delete_psf_offset(obsid)

    def get_psf_extra(self, obsid: int | str) -> list[dict]:
        """Return extra source offsets from the fitted primary position."""
        obsid = int(obsid)
        rows = self._fetchdf(
            'SELECT name, xoff, yoff FROM psf_extra WHERE ObsId = ?',
            (obsid,),
        )
        result = []
        for _, r in rows.iterrows():
            result.append({
                'name': str(r['name']),
                'xoff': float(r['xoff']) if r['xoff'] is not None else 0.0,
                'yoff': float(r['yoff']) if r['yoff'] is not None else 0.0,
            })
        return result

    def ensure_psf_extra_table(self) -> None:
        """Create psf_extra if a freshly imported DB lacks it."""
        self.con.execute(
            '''CREATE TABLE IF NOT EXISTS psf_extra (
                   ObsId INTEGER NOT NULL,
                   name TEXT NOT NULL DEFAULT '',
                   xoff REAL NOT NULL,
                   yoff REAL DEFAULT NULL,
                   PRIMARY KEY (ObsId, name)
               )'''
        )
        self.con.commit()

    def write_psf_extra(self, obsid: int | str, extras: list[dict]) -> None:
        """Replace psf_extra rows for an ObsID.

        xoff/yoff are arcsec offsets from the fitted primary source position,
        in the same sign convention as fit_psf_multi/source x0/y0.
        """
        obsid = int(obsid)
        self.ensure_psf_extra_table()
        self.con.execute('DELETE FROM psf_extra WHERE ObsId = ?', (obsid,))
        for ex in extras:
            name = str(ex.get('name') or '').strip()
            if not name:
                continue
            self.con.execute(
                '''INSERT INTO psf_extra (ObsId, name, xoff, yoff)
                   VALUES (?, ?, ?, ?)''',
                (
                    obsid,
                    name,
                    float(ex.get('xoff', 0.0)),
                    float(ex.get('yoff', 0.0)),
                ),
            )
        self.con.commit()

    def get_psf_ap(self, obsid: int | str) -> dict[int, float]:
        """Return {wavelength: aperture_radius_arcsec} from psf_ap, or {} if absent."""
        obsid = int(obsid)
        rows = self._fetchdf(
            'SELECT wav, aperture FROM psf_ap WHERE ObsId = ?',
            (obsid,),
        )
        return {int(r['wav']): float(r['aperture']) for _, r in rows.iterrows()}

    def ensure_psf_ap_table(self) -> None:
        """Create psf_ap if a freshly imported DB lacks it."""
        self.con.execute(
            '''CREATE TABLE IF NOT EXISTS psf_ap (
                   ObsId INTEGER NOT NULL,
                   wav REAL NOT NULL DEFAULT 0,
                   aperture REAL NOT NULL,
                   PRIMARY KEY (ObsId, wav)
               )'''
        )
        self.con.commit()

    def write_psf_ap(self, obsid: int | str, apertures: dict[int, float]) -> None:
        """Replace explicit aperture-radius overrides for an ObsID."""
        obsid = int(obsid)
        self.ensure_psf_ap_table()
        self.con.execute('DELETE FROM psf_ap WHERE ObsId = ?', (obsid,))
        for wav, aperture in sorted(apertures.items()):
            if aperture is None:
                continue
            self.con.execute(
                '''INSERT INTO psf_ap (ObsId, wav, aperture)
                   VALUES (?, ?, ?)''',
                (obsid, float(wav), float(aperture)),
            )
        self.con.commit()

    def get_psf_config(self, obsid: int | str) -> dict:
        """Aggregate all PSF fitting config for an obsid.

        Returns a dict with keys:
            offset  : {xoff, yoff, dbltie} or None
            extra   : list of extra-source dicts
            ap      : {wav: aperture_radius}
        """
        return {
            'offset': self.get_psf_offset(obsid),
            'extra':  self.get_psf_extra(obsid),
            'ap':     self.get_psf_ap(obsid),
        }

    # ------------------------------------------------------------------
    # Read: target properties
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Read: existing IDL results (for validation)
    # ------------------------------------------------------------------

    def table_exists(self, table: str) -> bool:
        rows = self._fetchdf(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table', 'view') AND name=?",
            (table,),
        )
        return not rows.empty

    def get_psf_reference_table(self) -> str:
        """Return the IDL PSF table name available in this database."""
        if self.table_exists(PSF_REFERENCE_TABLE):
            return PSF_REFERENCE_TABLE
        return FALLBACK_PSF_REFERENCE_TABLE

    def get_idl_result(self, obsid: int | str,
                       wav: float | None = None) -> pd.DataFrame:
        """Return PSF result rows for obsid, optionally filtered by wavelength."""
        obsid = int(obsid)
        table = self.get_psf_reference_table()
        if wav is not None:
            return self._fetchdf(
                f'''SELECT ObsId, name, coverage, wav, ra, de,
                      flux_uncorrected, e_flux, chisq_dof, filename,
                      xoff, yoff, apflux_corrected, aprad,
                      rand_e_psf, rand_e_aper
                   FROM {table} WHERE ObsId = ? AND wav = ?''',
                (obsid, float(wav)),
            )
        return self._fetchdf(
            f'''SELECT ObsId, name, coverage, wav, ra, de,
                      flux_uncorrected, e_flux, chisq_dof, filename,
                      xoff, yoff, apflux_corrected, aprad,
                      rand_e_psf, rand_e_aper
               FROM {table} WHERE ObsId = ?''',
            (obsid,),
        )

    def get_all_idl_results(self) -> pd.DataFrame:
        """Return the full PSF results archive table as a DataFrame."""
        return self._fetchdf(f'SELECT * FROM {self.get_psf_reference_table()}')

    # ------------------------------------------------------------------
    # Write: PSF fitting results
    # ------------------------------------------------------------------

    def drop_legacy_psf_results_table(self) -> None:
        """Remove the old Python-only psffitting table if it exists."""
        self.con.execute(f'DROP TABLE IF EXISTS {LEGACY_PSF_RESULTS_TABLE}')
        self.con.commit()

    def clear_psf_results(self, obsid: int | str,
                          table: str = PSF_RESULTS_TABLE) -> None:
        """Delete all archive rows for an obsid before a fresh write."""
        self.ensure_psf_results_table(table=table)
        qtable = _quote_identifier(table)
        self.con.execute(
            f'DELETE FROM {qtable} WHERE ObsId = ?',
            (int(obsid),),
        )
        self.con.commit()

    def ensure_psf_results_table(self, table: str = PSF_RESULTS_TABLE) -> None:
        """Create the Python PSF result table if the DB was freshly reloaded."""
        qtable = _quote_identifier(table)
        self.con.execute(
            f'''CREATE TABLE IF NOT EXISTS {qtable} (
                   ObsId INTEGER NOT NULL,
                   name TEXT NOT NULL DEFAULT '',
                   coverage REAL DEFAULT NULL,
                   wav REAL NOT NULL,
                   ra REAL NOT NULL,
                   de REAL NOT NULL,
                   flux_uncorrected REAL DEFAULT NULL,
                   e_flux REAL DEFAULT NULL,
                   chisq_dof REAL DEFAULT NULL,
                   chisq_model REAL DEFAULT NULL,
                   resid_model_corr REAL DEFAULT NULL,
                   filename TEXT DEFAULT NULL,
                   xoff_arcsec REAL DEFAULT NULL,
                   yoff_arcsec REAL DEFAULT NULL,
                   fit_x_arcsec REAL DEFAULT NULL,
                   fit_y_arcsec REAL DEFAULT NULL,
                   apflux_corrected REAL DEFAULT NULL,
                   aprad REAL DEFAULT NULL,
                   rand_e_aper REAL DEFAULT NULL,
                   bg_var_flag INTEGER DEFAULT NULL,
                   PRIMARY KEY (ObsId, name, wav)
               )'''
        )
        # Add columns to tables that predate them: bg_var_flag (decision 2) and the
        # fit-quality / position diagnostics.
        self._ensure_columns(table, {
            'bg_var_flag': 'INTEGER DEFAULT NULL',
            'chisq_model': 'REAL DEFAULT NULL',
            'resid_model_corr': 'REAL DEFAULT NULL',
            'fit_x_arcsec': 'REAL DEFAULT NULL',
            'fit_y_arcsec': 'REAL DEFAULT NULL',
        })
        self.con.commit()

    def write_psf_result(self, result: dict,
                         table: str = PSF_RESULTS_TABLE) -> None:
        """Insert a single row into a Python PSF result table.

        Expected keys (matching psffitting_python columns):
            ObsId, name, coverage, wav, ra, de, flux_uncorrected, e_flux,
            chisq_dof, filename, xoff_arcsec, yoff_arcsec, fit_x_arcsec,
            fit_y_arcsec, apflux_corrected, aprad, rand_e_aper, bg_var_flag

        xoff_arcsec/yoff_arcsec are the offset from the supposed position at the
        observation epoch (catalogue/PM-propagated, before any manual psf_offset
        nudge) to the fitted location, in arcsec (positive x = west, positive y =
        north).  They are the real source displacement, not the residual wander
        from the psf_offset-nudged fit-start (= xoff_arcsec - psf_offset.xoff).

        fit_x_arcsec/fit_y_arcsec are the fitted source position in the
        crop-centred Cartesian frame (arcsec), as used by the diagnostic figures;
        the absolute sky position is in ra/de.
        """
        self.ensure_psf_results_table(table=table)
        qtable = _quote_identifier(table)
        cols = ['ObsId', 'name', 'coverage', 'wav', 'ra', 'de',
                'flux_uncorrected', 'e_flux', 'chisq_dof', 'chisq_model',
                'resid_model_corr', 'filename',
                'xoff_arcsec', 'yoff_arcsec', 'fit_x_arcsec', 'fit_y_arcsec',
                'apflux_corrected', 'aprad',
                'rand_e_aper', 'bg_var_flag']
        vals = tuple(result.get(c) for c in cols)
        placeholders = ', '.join('?' * len(cols))
        sql = (f'INSERT INTO {qtable} ({", ".join(cols)}) '
               f'VALUES ({placeholders})')
        self.con.execute(sql, vals)
        self.con.commit()

    def write_psf_results(self, results: list[dict],
                          table: str = PSF_RESULTS_TABLE) -> None:
        """Delete existing rows for the obsid, then batch-insert new results."""
        if not results:
            return
        self.drop_legacy_psf_results_table()
        self.clear_psf_results(results[0]['ObsId'], table=table)
        for r in results:
            self.write_psf_result(r, table=table)
        if table in {PSF_RESULTS_TABLE, PSF_ADOPTED_RESULTS_TABLE}:
            self.sync_psf_source_simbad(
                table=table, obsids=[results[0]['ObsId']],
                refresh_blank=True, remove_stale=True)
