"""Catalog-derived starting positions for the Herschel PSF pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger('herschel_psf.catalog')


MATCH_EPOCH = 2000.0
SIMBAD_MAX_SEP_ARCSEC = 6.0


def decimal_year(value: Any, fallback: float = 2011.5) -> float:
    """Convert an ISO-like observation date to decimal year."""
    ts = pd.to_datetime(value, utc=True, errors='coerce')
    if pd.isna(ts):
        return float(fallback)
    start = pd.Timestamp(year=ts.year, month=1, day=1, tz='UTC')
    end = pd.Timestamp(year=ts.year + 1, month=1, day=1, tz='UTC')
    return float(ts.year + (ts - start) / (end - start))


def parse_dbltie(value: Any) -> bool:
    """Interpret the historical psf_offset.dbltie text field as a bool."""
    if value is None:
        return False
    text = str(value).strip()
    return text not in {'', '0', 'None', 'NULL', 'null', 'nan', 'False', 'false'}


def radec_to_offsets_arcsec(ra: float, dec: float,
                            ref_ra: float, ref_dec: float) -> tuple[float, float]:
    """Return fitter x/y arcsec offsets from a reference sky position.

    Sign convention follows the pipeline/IDL diagnostic convention:
    x > 0 is west of the reference coordinate; y > 0 is north.
    """
    cos_dec = np.cos(np.radians(ref_dec))
    if cos_dec == 0:
        cos_dec = 1e-10
    x = -(float(ra) - float(ref_ra)) * cos_dec * 3600.0
    y = (float(dec) - float(ref_dec)) * 3600.0
    return float(x), float(y)


def offsets_to_radec(xoff_arcsec: float, yoff_arcsec: float,
                     ref_ra: float, ref_dec: float) -> tuple[float, float]:
    """Inverse of :func:`radec_to_offsets_arcsec` (x>0 west, y>0 north)."""
    cos_dec = np.cos(np.radians(ref_dec))
    if cos_dec == 0:
        cos_dec = 1e-10
    ra = float(ref_ra) - float(xoff_arcsec) / cos_dec / 3600.0
    dec = float(ref_dec) + float(yoff_arcsec) / 3600.0
    return float(ra), float(dec)


def angular_sep_arcsec(ra1, dec1, ra2, dec2) -> np.ndarray:
    """Small-angle sky separation in arcsec, safe across RA=0."""
    dra = (np.asarray(ra2, dtype=float) - float(ra1) + 180.0) % 360.0 - 180.0
    ddec = np.asarray(dec2, dtype=float) - float(dec1)
    dx = dra * np.cos(np.radians(float(dec1))) * 3600.0
    dy = ddec * 3600.0
    return np.hypot(dx, dy)


def apply_pm_to_epoch(ra: float,
                      dec: float,
                      pmra_masyr: float | None,
                      pmdec_masyr: float | None,
                      from_epoch: float,
                      to_epoch: float = MATCH_EPOCH
                      ) -> tuple[float, float]:
    """Propagate an ICRS coordinate using catalog PM convention.

    pmra is expected to include the cos(dec) factor, as in Simbad and Tycho2.
    """
    if pmra_masyr is None or pmdec_masyr is None:
        return float(ra), float(dec)
    try:
        pmra = float(pmra_masyr)
        pmdec = float(pmdec_masyr)
        from_epoch = float(from_epoch)
    except Exception:
        return float(ra), float(dec)
    if not np.isfinite(pmra) or not np.isfinite(pmdec) or not np.isfinite(from_epoch):
        return float(ra), float(dec)
    dt = float(to_epoch) - from_epoch
    cos_dec = np.cos(np.radians(float(dec)))
    if cos_dec == 0:
        cos_dec = 1e-10
    return (
        (float(ra) + (pmra / 1000.0 / 3600.0) * dt / cos_dec) % 360.0,
        float(dec) + (pmdec / 1000.0 / 3600.0) * dt,
    )


def allfits_nominal_to_epoch(ra_nom: float,
                             dec_nom: float,
                             pmra_arcsecyr: float | None,
                             pmdec_arcsecyr: float | None,
                             target_epoch: float | None,
                             from_epoch: float = MATCH_EPOCH
                             ) -> tuple[float, float]:
    """Propagate an AllFits nominal position to the requested epoch.

    AllFits stores pmra/pmdec in arcsec/yr, while `apply_pm_to_epoch` uses
    mas/yr to match the catalog tables.
    """
    if target_epoch is None:
        return float(ra_nom), float(dec_nom)
    try:
        pmra_masyr = None if pd.isna(pmra_arcsecyr) else float(pmra_arcsecyr) * 1000.0
    except Exception:
        pmra_masyr = None
    try:
        pmdec_masyr = None if pd.isna(pmdec_arcsecyr) else float(pmdec_arcsecyr) * 1000.0
    except Exception:
        pmdec_masyr = None
    return apply_pm_to_epoch(
        ra_nom, dec_nom, pmra_masyr, pmdec_masyr,
        from_epoch, float(target_epoch),
    )


def apply_idl_offset(ra: float, dec: float,
                     xoff_arcsec: float, yoff_arcsec: float,
                     cos_dec_ref: float | None = None) -> tuple[float, float]:
    """Apply an IDL psf_offset row to a sky coordinate."""
    if cos_dec_ref is None:
        cos_dec_ref = np.cos(np.radians(dec))
    if cos_dec_ref == 0:
        cos_dec_ref = 1e-10
    return (
        float(ra) - float(xoff_arcsec) / cos_dec_ref / 3600.0,
        float(dec) + float(yoff_arcsec) / 3600.0,
    )


def offset_from_catalog_to_fit(ra_catalog: float, dec_catalog: float,
                               ra_fit: float, dec_fit: float) -> tuple[float, float]:
    """Return psf_offset x/y needed to move catalog position to fitted position."""
    return radec_to_offsets_arcsec(ra_fit, dec_fit, ra_catalog, dec_catalog)


class CatalogMatchStore:
    """Lookup catalog-derived starting coordinates for PSF fitting.

    Source identity is matched against AllFits ra_nom/dec_nom at epoch 2000.0
    using the SQLite ``simbad_sources`` cache; the matched position is then
    propagated to the requested fit epoch.  Targets with no Simbad match within
    ``simbad_max_sep_arcsec`` have no match here and the caller falls back to
    AllFits ra_nom+pm.  (Simbad covers ~97% of the sample; the former
    Tycho2/2MASS CSV fallback was an IDL hangover that matched nothing and was
    removed 2026-06-13.)
    """

    def __init__(self,
                 db_path: str | Path | None = None,
                 simbad_max_sep_arcsec: float = SIMBAD_MAX_SEP_ARCSEC):
        self.db_path = Path(db_path) if db_path is not None else None
        self.simbad_max_sep_arcsec = float(simbad_max_sep_arcsec)
        self._simbad_sources: pd.DataFrame | None = None
        # Cache-health status, surfaced into per-target fit logs.
        self.n_simbad_sources: int = 0
        self.simbad_load_error: str | None = None
        self._load_simbad_sources()

    def _load_simbad_sources(self) -> None:
        if self.db_path is None or not self.db_path.exists():
            self.simbad_load_error = 'no db_path' if self.db_path is None \
                else f'db not found: {self.db_path}'
            log.warning('Simbad cache unavailable (%s); catalogue starts will '
                        'fall back to AllFits ra_nom+pm.', self.simbad_load_error)
            return
        try:
            con = sqlite3.connect(
                f'file:{self.db_path}?mode=ro&immutable=1',
                uri=True,
            )
            try:
                df = pd.read_sql_query(
                    '''SELECT main_id, ra, dec, pmra, pmdec, coord_epoch
                       FROM simbad_sources
                       WHERE ra IS NOT NULL AND dec IS NOT NULL''',
                    con,
                )
            finally:
                con.close()
        except Exception as exc:
            self.simbad_load_error = repr(exc)
            log.warning('Failed to read simbad_sources from %s (%s); catalogue '
                        'starts will fall back to AllFits ra_nom+pm.',
                        self.db_path, exc)
            return
        if df.empty:
            self.simbad_load_error = 'simbad_sources empty'
            log.warning('simbad_sources cache is empty in %s; catalogue starts '
                        'will fall back to AllFits ra_nom+pm.', self.db_path)
            return
        coords = df.apply(
            lambda r: apply_pm_to_epoch(
                r['ra'], r['dec'], r.get('pmra'), r.get('pmdec'),
                r.get('coord_epoch') if pd.notna(r.get('coord_epoch')) else MATCH_EPOCH,
                MATCH_EPOCH,
            ),
            axis=1,
            result_type='expand',
        )
        df['ra_epoch2000'] = coords[0].astype(float)
        df['dec_epoch2000'] = coords[1].astype(float)
        self._simbad_sources = df
        self.n_simbad_sources = int(len(df))

    def _allfits_match_row_from_db(self, allfits_no: int) -> dict[str, Any] | None:
        """Build the AllFits ra_nom/dec_nom query row for Simbad matching."""
        if self.db_path is None or not self.db_path.exists():
            return None
        try:
            con = sqlite3.connect(
                f'file:{self.db_path}?mode=ro&immutable=1',
                uri=True,
            )
            try:
                row = con.execute(
                    '''SELECT no, ra_nom, dec_nom
                       FROM AllFits
                       WHERE no = ?
                       LIMIT 1''',
                    (int(allfits_no),),
                ).fetchone()
            finally:
                con.close()
        except Exception as exc:
            log.warning('Could not read AllFits row no=%s for catalogue match '
                        '(%s).', allfits_no, exc)
            return None
        if row is None:
            return None
        no, ra_nom, dec_nom = row
        if ra_nom is None or dec_nom is None:
            return None
        return {
            'allfits_no': int(no),
            'query_ra_deg': float(ra_nom),
            'query_dec_deg': float(dec_nom),
        }

    def _with_position_epoch(self,
                             match: dict[str, Any],
                             target_epoch: float | None) -> dict[str, Any]:
        """Return a copy of a match with `ra`/`de` at the requested epoch."""
        out = dict(match)
        out['ra_match_epoch'] = float(match['ra_epoch2000'])
        out['de_match_epoch'] = float(match['de_epoch2000'])
        out['match_epoch'] = MATCH_EPOCH
        out['position_epoch'] = MATCH_EPOCH
        out['ra'] = float(match['ra_epoch2000'])
        out['de'] = float(match['de_epoch2000'])
        if target_epoch is None:
            return out
        try:
            target_epoch = float(target_epoch)
        except Exception:
            return out
        if not np.isfinite(target_epoch):
            return out
        out['position_epoch'] = target_epoch
        out['ra'], out['de'] = apply_pm_to_epoch(
            out['ra_match_epoch'], out['de_match_epoch'],
            match.get('pmra_masyr'), match.get('pmdec_masyr'),
            MATCH_EPOCH, target_epoch,
        )
        return out

    def _simbad_match(self, row: dict[str, Any]) -> dict[str, Any] | None:
        if self._simbad_sources is None or self._simbad_sources.empty:
            return None
        if pd.isna(row.get('query_ra_deg')) or pd.isna(row.get('query_dec_deg')):
            return None
        qra = float(row['query_ra_deg'])
        qdec = float(row['query_dec_deg'])
        sep = angular_sep_arcsec(
            qra, qdec,
            self._simbad_sources['ra_epoch2000'].to_numpy(float),
            self._simbad_sources['dec_epoch2000'].to_numpy(float),
        )
        if not np.isfinite(sep).any():
            return None
        i = int(np.nanargmin(sep))
        if float(sep[i]) > self.simbad_max_sep_arcsec:
            return None
        src = self._simbad_sources.iloc[i]
        return {
            'catalog': 'Simbad',
            'source_id': str(src['main_id']),
            'ra_epoch2000': float(src['ra_epoch2000']),
            'de_epoch2000': float(src['dec_epoch2000']),
            'pmra_masyr': src.get('pmra'),
            'pmdec_masyr': src.get('pmdec'),
            'sep_arcsec': float(sep[i]),
            'allfits_no': int(row['allfits_no']),
        }

    def get_for_allfits_no(self,
                           allfits_no: int | str,
                           target_epoch: float | None = None,
                           ) -> dict[str, Any] | None:
        """Return catalog match for an AllFits.no primary key, if present.

        The source identity is matched against the AllFits ra_nom/dec_nom
        position at epoch 2000.0.  If `target_epoch` is supplied, the returned
        `ra`/`de` position is propagated to that epoch using catalog proper
        motion where available.
        """
        row = self._allfits_match_row_from_db(int(allfits_no))
        if row is None:
            return None
        match = self._simbad_match(row)
        if match is not None:
            return self._with_position_epoch(match, target_epoch)
        return None

    def __len__(self) -> int:
        return self.n_simbad_sources
