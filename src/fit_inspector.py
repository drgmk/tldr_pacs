"""Interactive PSF fit inspector widget for Jupyter notebooks.

Loads pre-computed fitstate pickles (saved by run_psf_pipeline.py) and
provides a matplotlib + ipywidgets UI for inspecting and adjusting fits.

Interaction modes
-----------------
View only  : click does nothing; just inspect the diagnostic figure
Move primary : click on data panel → moves primary source starting position
Add source   : click on data panel → adds an extra source at that position

Buttons
-------
Re-fit   : re-run fit_psf_multi with the current sources list
Accept   : write current results to the SQLite DB, advance to next ObsID
Skip     : advance without writing
Remove extra : remove the last extra source (not primary)
Zero offset : set this ObsID's psf_offset to zero in the database

Usage
-----
    %matplotlib widget
    from config import DB_PATH, PSF_OUTPUT_DIR
    from fit_inspector import FitInspector
    fi = FitInspector(
        obsids    = [1342214157, 1342265664, ...],
        state_dir = PSF_OUTPUT_DIR,
        db_path   = DB_PATH,
    )
    fi.display()

    # Or build a review queue from the database:
    fi = FitInspector.from_db(
        db_path   = DB_PATH,
        state_dir = PSF_OUTPUT_DIR,
        classification_flags=(1, 3),
        unchecked_only=True,
        order_by='chisq',
    )
    fi.display()
"""

import gzip
import pickle
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display as ipy_display
from astropy.wcs import WCS

from catalog_positions import (
    MATCH_EPOCH,
    CatalogMatchStore,
    apply_pm_to_epoch,
    decimal_year,
    offsets_to_radec,
    radec_to_offsets_arcsec,
)
from diagnostics import make_diagnostic_figure
from psf_photometry import (
    fit_psf_multi,
    build_source_model_components,
    model_weighted_chisq,
    measure_aperture_flux,
    random_aperture_error,
    pixel_offset_to_radec,
    DEFAULT_APRAD,
)
from db_access import HerschelDB, PSF_HPF_TABLE
from config import POS_LIMIT_ARCSEC


FITSTATE_SUFFIX = '-fitstate.pkl.gz'
MODE_NONE = 'View only'
MODE_MOVE = 'Move primary'
MODE_ADD  = 'Add source'
WAVES_REVIEW = (70, 100, 160)
REVIEW_FLAG_LEVELS = (1, 2)
# Minimum |offset| (arcsec) worth persisting in psf_offset.  Below this the
# value is float-noise from the desired-minus-base subtraction on an unmoved
# start (1 mas is far below any real astrometric nudge on a 1.6"/px map), so no
# row is written unless dbltie tying metadata must be preserved.
PSF_OFFSET_MIN_ARCSEC = 1e-3
CLASSIFICATION_OPTIONS = [
    ('None', None),
    ('0', 0),
    ('1', 1),
    ('2', 2),
    ('3', 3),
    ('4', 4),
    ('5', 5),
]


def _model_weighted_diagnostics(fit: dict, n_wav: int) -> tuple[list, list]:
    """Return per-band fit diagnostics, backfilling legacy fit dictionaries."""
    chisq = fit.get('chisq_model_by_wav')
    corr = fit.get('resid_model_corr_by_wav')
    if chisq is not None and corr is not None:
        if len(chisq) == n_wav and len(corr) == n_wav:
            return chisq, corr

    models = fit.get('models', [])
    residuals = fit.get('residuals', [])
    if len(models) != n_wav or len(residuals) != n_wav:
        raise ValueError(
            'Fit lacks per-wavelength diagnostics and cannot rebuild them: '
            f'expected {n_wav} model/residual pairs, got '
            f'{len(models)}/{len(residuals)}')

    diagnostics = [
        model_weighted_chisq(model, residual)
        for model, residual in zip(models, residuals)
    ]
    chisq = [value[0] for value in diagnostics]
    corr = [value[1] for value in diagnostics]
    # Upgrade the in-memory legacy fit so later Accept/save operations reuse the
    # same values and persist a fit dictionary in the current format.
    fit['chisq_model_by_wav'] = chisq
    fit['resid_model_corr_by_wav'] = corr
    return chisq, corr


def _source_name_text(value: object) -> str:
    return '' if value is None else str(value).strip()


def _extra_suffix_number(name: object, base_name: str | None = None) -> int | None:
    """Return trailing X-number for an extra-source name, if present."""
    text = _source_name_text(name)
    if not text:
        return None
    if base_name:
        base = _source_name_text(base_name)
        if base and text.startswith(base):
            suffix = text[len(base):]
            match = re.fullmatch(r'X(\d+)', suffix)
            if match:
                return int(match.group(1))

    # Existing names are conventionally targetX1, targetX2, etc.  The fallback
    # also catches older manual names where the target prefix is not exact.
    match = re.search(r'X(\d+)$', text)
    if match:
        return int(match.group(1))
    return None


def _unapply_idl_offset(ra: float, dec: float,
                        xoff_arcsec: float,
                        yoff_arcsec: float) -> tuple[float, float]:
    base_dec = float(dec) - float(yoff_arcsec) / 3600.0
    cos_dec = np.cos(np.radians(base_dec))
    if cos_dec == 0:
        cos_dec = 1e-10
    base_ra = float(ra) + float(xoff_arcsec) / cos_dec / 3600.0
    return float(base_ra), float(base_dec)


def _infer_anchor_radec(state: dict) -> tuple[float, float] | None:
    if state.get('anchor_radec') is not None:
        return tuple(float(v) for v in state['anchor_radec'])
    sources = state.get('sources') or []
    if not sources:
        return None
    src0 = sources[0]
    if 'ra_start' not in src0 or 'de_start' not in src0:
        return None
    de_start = float(src0['de_start'])
    cos_dec = np.cos(np.radians(de_start))
    if cos_dec == 0:
        cos_dec = 1e-10
    anchor_ra = float(src0['ra_start']) + float(src0.get('x0', 0.0)) / cos_dec / 3600.0
    anchor_dec = de_start - float(src0.get('y0', 0.0)) / 3600.0
    return float(anchor_ra), float(anchor_dec)


def _ensure_crop_center_offsets(state: dict) -> None:
    wav_list = state.get('wav_list', [])
    offsets = state.get('image_center_offsets_arcsec')
    if offsets is not None and len(offsets) == len(wav_list):
        state['image_center_offsets_arcsec'] = [tuple(float(v) for v in off) for off in offsets]
        return

    anchor = _infer_anchor_radec(state)
    if anchor is None:
        state['image_center_offsets_arcsec'] = [(0.0, 0.0)] * len(wav_list)
        return

    state['anchor_radec'] = anchor
    computed = []
    for img, hdr in zip(state['images'], state['wcs_headers']):
        wcs = WCS(hdr)
        ny, nx = img.shape
        cx = (nx - 1) / 2.0
        cy = (ny - 1) / 2.0
        center_ra, center_dec = wcs.wcs_pix2world([[cx, cy]], 0)[0]
        computed.append(radec_to_offsets_arcsec(center_ra, center_dec, anchor[0], anchor[1]))
    state['image_center_offsets_arcsec'] = computed


def _refresh_display_offsets(state: dict) -> None:
    """Make diagnostic marker offsets crop-relative for each wavelength."""
    _ensure_crop_center_offsets(state)
    offsets = state.get('image_center_offsets_arcsec', [])
    fit_sources = state.get('fit', {}).get('sources', [])
    sources = state.get('sources', [])
    for w_idx, wav in enumerate(state.get('wav_list', [])):
        if w_idx >= len(offsets):
            continue
        cxoff, cyoff = offsets[w_idx]
        rows = state.get('results_by_wav', {}).get(int(wav), [])
        for s_idx, row in enumerate(rows):
            if s_idx < len(sources):
                row['x0_arcsec'] = float(sources[s_idx].get('x0', 0.0)) - cxoff
                row['y0_arcsec'] = float(sources[s_idx].get('y0', 0.0)) - cyoff
            if s_idx < len(fit_sources):
                row['fit_x_arcsec'] = float(fit_sources[s_idx]['xs_arcsec']) - cxoff
                row['fit_y_arcsec'] = float(fit_sources[s_idx]['ys_arcsec']) - cyoff


def _valid_radec(ra: object, dec: object) -> bool:
    try:
        return bool(np.isfinite(float(ra)) and np.isfinite(float(dec)))
    except Exception:
        return False


def load_fitstate(obsid: int, state_dir: Path) -> dict:
    """Load a gzip'd fitstate pickle saved by run_psf_pipeline."""
    obsid = int(obsid)
    p = state_dir / str(obsid) / f'{obsid}{FITSTATE_SUFFIX}'
    if not p.exists():
        matches = sorted(state_dir.glob(f'**/{obsid}{FITSTATE_SUFFIX}'))
        if matches:
            p = matches[0]
    if not p.exists():
        raise FileNotFoundError(f'No fitstate for ObsID {obsid}: {p}')
    with gzip.open(p, 'rb') as fh:
        state = pickle.load(fh)
    state['_fitstate_path'] = p
    return state


def save_fitstate(state: dict, path: Path | str | None = None) -> Path:
    """Save an inspector fitstate pickle, omitting transient path metadata."""
    if path is None:
        path = state.get('_fitstate_path')
    if path is None:
        raise ValueError('No fitstate path is known for this state')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(state)
    payload.pop('_fitstate_path', None)
    payload.pop('_fits_header_radec_loaded', None)
    with gzip.open(path, 'wb') as fh:
        pickle.dump(payload, fh, protocol=4)
    state['_fitstate_path'] = path
    return path


class FitInspector:
    """Interactive PSF fit inspector widget.

    Parameters
    ----------
    obsids    : sequence of ObsIDs (int) to navigate through
    state_dir : root output directory containing either old {obsid}/ fitstates
                or new programme/target-obsid/ fitstates
    db_path   : SQLite DB path for Accept writes; None = read-only mode
    pos_limit : position search radius passed to re-fit (arcsec)
    """

    def __init__(self,
                 obsids: list[int],
                 state_dir: Path | str,
                 db_path: Path | str | None = None,
                 pos_limit: float = POS_LIMIT_ARCSEC,
                 results_table: str = PSF_HPF_TABLE):
        self.obsids    = [int(o) for o in obsids]
        self.state_dir = Path(state_dir)
        self.db_path   = Path(db_path) if db_path is not None else None
        self.pos_limit = pos_limit
        # Accept writes re-fit rows to this concrete table. Defaults to the HPF
        # base table (PSF_HPF_TABLE = tldr_pacs_hpf_annulus_nodc); set it to a
        # tldr_pacs_jsmap_* table (e.g. the adopted jsmap-annulus-dc) when
        # reviewing those states. Never the psffitting_python view.
        self.results_table = results_table

        self._idx     = 0
        self._state   = None   # current fitstate dict
        self._sources = []     # editable copy of sources list
        self._mode    = MODE_NONE
        self._fig     = None
        self._cid     = None   # matplotlib click event connection id
        self._review_name = ''
        self._review_dirty = False
        self._loading_review = False
        self._loading_source_names = False
        self._loading_source_classes = False
        self._loading_apertures = False
        self._loading_dbltie = False
        self._loading_flag_levels = False
        self._aperture_overrides: dict[int, float] = {}
        self._fit_input_dirty = False
        self._catalog_match_store = None

        # ---- Widgets ----
        self._out_fig    = widgets.Output()
        self._lbl_title  = widgets.HTML()
        self._lbl_status = widgets.HTML()
        self._lbl_review = widgets.HTML(layout=widgets.Layout(width='760px'))

        def _btn(label, style='', width='130px'):
            return widgets.Button(
                description=label, button_style=style,
                layout=widgets.Layout(width=width, height='32px'))

        self._btn_prev   = _btn('◄ Prev')
        self._btn_next   = _btn('► Next')
        self._btn_refit  = _btn('Re-fit', 'info')
        self._btn_accept = _btn('Accept ✓', 'success')
        self._btn_skip   = _btn('Skip', '')
        self._btn_rm_src = _btn('Remove extra', 'warning', width='140px')
        self._btn_clear_offset = _btn('Zero offset', 'warning', width='125px')
        self._btn_save_review = _btn('Save review', 'primary', width='135px')
        self._btn_catalog_sources = widgets.ToggleButton(
            value=False,
            description='Catalog: off',
            tooltip='Show cached Tycho-2/Simbad sources on the lowest-wavelength model panel',
            layout=widgets.Layout(width='130px', height='32px'))

        self._dd_mode = widgets.Dropdown(
            options=[MODE_NONE, MODE_MOVE, MODE_ADD],
            value=MODE_NONE,
            layout=widgets.Layout(width='155px'))
        self._dd_class_flag = widgets.Dropdown(
            options=CLASSIFICATION_OPTIONS,
            value=None,
            description='Class',
            layout=widgets.Layout(width='150px'))
        self._txt_source_classes = widgets.Text(
            value='',
            description='Classes',
            placeholder='primary, extras e.g. 1,5',
            continuous_update=False,
            layout=widgets.Layout(width='245px'))
        self._txt_notes = widgets.Textarea(
            value='',
            description='Notes',
            layout=widgets.Layout(width='760px', height='88px'))
        self._txt_extra_names = widgets.Textarea(
            value='',
            description='Extra names',
            placeholder='One extra-source name per line, e.g. TargetX1',
            layout=widgets.Layout(width='520px', height='70px'))
        self._chk_dbltie = widgets.Checkbox(
            value=False,
            description='',
            indent=False,
            layout=widgets.Layout(width='24px'))
        self._dbltie_box = widgets.HBox([
            self._chk_dbltie,
            widgets.HTML('Fix rel<br>source x/y'),
        ], layout=widgets.Layout(width='130px', align_items='flex-start'))
        self._aperture_fields = {
            wav: widgets.Text(
                value='',
                description=f'{wav}',
                placeholder=str(DEFAULT_APRAD.get(wav, '')),
                continuous_update=False,
                style={'description_width': '34px'},
                layout=widgets.Layout(width='132px'))
            for wav in WAVES_REVIEW
        }
        self._aperture_box = widgets.HBox([])
        self._cirrus_flags = {
            wav: {
                level: widgets.Checkbox(
                    value=False, description='', indent=False,
                    layout=widgets.Layout(width='34px'))
                for level in REVIEW_FLAG_LEVELS
            }
            for wav in WAVES_REVIEW
        }
        self._confusion_flags = {
            wav: {
                level: widgets.Checkbox(
                    value=False, description='', indent=False,
                    layout=widgets.Layout(width='34px'))
                for level in REVIEW_FLAG_LEVELS
            }
            for wav in WAVES_REVIEW
        }
        self._lbl_large_offset = widgets.HTML()

        self._btn_prev.on_click(lambda b: self._navigate(self._idx - 1))
        self._btn_next.on_click(lambda b: self._navigate(self._idx + 1))
        self._btn_skip.on_click(lambda b: self._navigate(self._idx + 1))
        self._btn_rm_src.on_click(self._cb_rm_src)
        self._btn_clear_offset.on_click(self._cb_clear_psf_offset)
        self._btn_refit.on_click(self._cb_refit)
        self._btn_accept.on_click(self._cb_accept)
        self._btn_save_review.on_click(self._cb_save_review)
        self._btn_catalog_sources.observe(self._cb_catalog_sources, names='value')
        self._dd_mode.observe(self._cb_mode, names='value')
        self._dd_class_flag.observe(self._cb_primary_class_changed, names='value')
        self._txt_source_classes.observe(self._cb_source_classes_changed, names='value')
        self._txt_notes.observe(self._mark_review_dirty, names='value')
        self._txt_extra_names.observe(self._cb_extra_names_changed, names='value')
        self._chk_dbltie.observe(self._cb_dbltie_changed, names='value')
        for field in self._aperture_fields.values():
            field.observe(self._cb_apertures_changed, names='value')
        for group in (self._cirrus_flags, self._confusion_flags):
            for by_level in group.values():
                for level, cb in by_level.items():
                    cb.observe(
                        lambda change, by_level=by_level, level=level:
                            self._cb_review_level_flag(change, by_level, level),
                        names='value')

        readonly = self.db_path is None
        self._btn_clear_offset.disabled = readonly
        self._btn_save_review.disabled = readonly
        self._dd_class_flag.disabled = readonly
        self._txt_source_classes.disabled = readonly
        self._txt_notes.disabled = readonly
        self._chk_dbltie.disabled = readonly
        for cb in self._iter_review_level_checkboxes():
            cb.disabled = readonly

    @classmethod
    def from_db(cls,
                db_path: Path | str,
                state_dir: Path | str,
                query: str | None = None,
                params=(),
                obsid_column: str | None = None,
                classification_flags: tuple[int, ...] | list[int] | None = (1, 3),
                unchecked_only: bool = False,
                order_by: str = 'chisq',
                descending: bool = True,
                limit: int | None = None,
                **kwargs):
        """Build an inspector queue from the database.

        With no query, the default queue is the main classification_flag=1,3
        sample from psffitting_python joined to psf_source_classification, ordered by
        decreasing chi^2.  Set unchecked_only=True to resume the first review
        pass by skipping rows whose psf_observation_review.last_checked is set.

        A custom SELECT/WITH query can be supplied for more specific review
        passes.  It should return one ObsID/obsid column, or put ObsIDs in the
        first column.  Query order is preserved.

        Examples
        --------
        Resume unchecked main-sample review::

            fi = FitInspector.from_db(db_path, state_dir, unchecked_only=True)

        Review anything with a specified aperture::

            query = '''
            SELECT p.ObsId
            FROM psffitting_python AS p
            JOIN psf_source_classification AS c
              ON p.ObsId = c.obsid AND p.name = c.name
            JOIN psf_ap AS a
              ON a.ObsId = p.ObsId
            WHERE c.classification_flag IN (1, 3)
            GROUP BY p.ObsId
            ORDER BY MAX(COALESCE(p.chisq_dof, -1.0)) DESC
            '''
            fi = FitInspector.from_db(db_path, state_dir, query=query)

        Review non-zero cirrus/confusion flags::

            query = '''
            SELECT p.ObsId
            FROM psffitting_python AS p
            JOIN psf_source_classification AS c
              ON p.ObsId = c.obsid AND p.name = c.name
            JOIN psf_observation_review AS o
              ON o.obsid = p.ObsId
            WHERE c.classification_flag IN (1, 3)
              AND (
                COALESCE(o.cirrus_70_flag, 0) != 0 OR
                COALESCE(o.cirrus_100_flag, 0) != 0 OR
                COALESCE(o.cirrus_160_flag, 0) != 0 OR
                COALESCE(o.confusion_70_flag, 0) != 0 OR
                COALESCE(o.confusion_100_flag, 0) != 0 OR
                COALESCE(o.confusion_160_flag, 0) != 0
              )
            GROUP BY p.ObsId
            ORDER BY MAX(COALESCE(p.chisq_dof, -1.0)) DESC
            '''
            fi = FitInspector.from_db(db_path, state_dir, query=query)
        """
        with HerschelDB(db_path) as db:
            if query is not None:
                obsids = db.get_obsids_from_query(
                    query, params=params, obsid_column=obsid_column)
                if limit is not None:
                    obsids = obsids[:max(int(limit), 0)]
            else:
                obsids = db.get_review_obsids(
                    classification_flags=classification_flags,
                    unchecked_only=unchecked_only,
                    order_by=order_by,
                    descending=descending,
                    limit=limit,
                )
        return cls(obsids=obsids, state_dir=state_dir, db_path=db_path, **kwargs)

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def display(self):
        """Render the inspector widget in the current Jupyter cell."""
        nav_row = widgets.HBox([
            self._btn_prev, self._btn_next,
            widgets.Label('  Mode:', layout=widgets.Layout(width='50px')),
            self._dd_mode, self._btn_rm_src, self._btn_catalog_sources])
        act_row = widgets.HBox([
            self._btn_refit, self._btn_accept,
            self._btn_clear_offset, self._btn_skip])
        review_row1 = widgets.HBox([
            self._dd_class_flag,
            self._txt_source_classes,
            self._btn_save_review,
            self._lbl_large_offset,
        ])
        review_main = widgets.VBox([
            self._lbl_review,
            review_row1,
            self._txt_notes,
        ])
        review_box = widgets.HBox(
            [review_main, self._review_flag_panel()],
            layout=widgets.Layout(
                border='1px solid #ddd',
                padding='6px',
                align_items='flex-start',
            ))
        aperture_box = widgets.VBox([
            widgets.Label('Apertures'),
            self._aperture_box,
        ])
        source_box = widgets.HBox(
            [self._txt_extra_names, self._dbltie_box, aperture_box],
            layout=widgets.Layout(border='1px solid #ddd', padding='6px'))
        ui = widgets.VBox([
            self._lbl_title, nav_row, act_row, source_box, review_box,
            self._out_fig, self._lbl_status])
        ipy_display(ui)
        self._load_current()

    # ------------------------------------------------------------------ #
    # Navigation / loading                                                 #
    # ------------------------------------------------------------------ #

    def _navigate(self, new_idx: int):
        if new_idx != self._idx and not self._save_review_if_dirty():
            return
        self._idx = max(0, min(len(self.obsids) - 1, new_idx))
        self._load_current()

    def _load_current(self):
        if not self.obsids:
            self._set_status('No ObsIDs loaded.', 'red')
            return
        obsid = self.obsids[self._idx]
        n = len(self.obsids)
        self._set_title(f'ObsID {obsid}   ({self._idx + 1} / {n})')
        try:
            self._state = load_fitstate(obsid, self.state_dir)
        except FileNotFoundError as exc:
            self._set_status(str(exc), 'red')
            self._state = None
            with self._out_fig:
                self._out_fig.clear_output(wait=True)
            return
        self._load_fits_header_radec(self._state)
        _ensure_crop_center_offsets(self._state)
        _refresh_display_offsets(self._state)
        self._sources = [dict(s) for s in self._state['sources']]
        self._fit_input_dirty = False
        self._refresh_extra_name_editor()
        self._refresh_dbltie_widget()
        self._refresh_source_class_editor()
        self._load_aperture_widgets()
        self._load_review_widgets()
        self._draw()

    # ------------------------------------------------------------------ #
    # Drawing                                                              #
    # ------------------------------------------------------------------ #

    def _load_fits_header_radec(self, state: dict) -> None:
        """Cache primary-header RA/DEC positions from AllFits by wavelength."""
        if self.db_path is None:
            return
        if state.get('_fits_header_radec_loaded'):
            return
        state['_fits_header_radec_loaded'] = True
        try:
            with HerschelDB(self.db_path) as db:
                rows = db.get_fits_for_obsid(state['obsid'])
        except Exception as exc:
            self._set_status(f'Could not load FITS RA/DEC positions: {exc}', 'orange')
            return
        if rows.empty:
            return
        by_wav: dict[int, tuple[float, float]] = {}
        rows = rows.sort_values(['wavelnth']).drop_duplicates('wavelnth')
        for _, row in rows.iterrows():
            ra = row.get('ra')
            dec = row.get('dec')
            if not _valid_radec(ra, dec):
                continue
            by_wav[int(row['wavelnth'])] = (float(ra), float(dec))
        if by_wav:
            state['fits_header_radec_by_wav'] = by_wav

    def _display_results_by_wav(self, state: dict) -> dict:
        """Return diagnostic rows with crop-relative start and fit markers."""
        _ensure_crop_center_offsets(state)
        results_by_wav = {
            int(wav): [dict(row) for row in rows]
            for wav, rows in state.get('results_by_wav', {}).items()
        }

        pm_start_radec = self._primary_pm_base_radec()
        offsets = state.get('image_center_offsets_arcsec', [])
        fit_sources = state.get('fit', {}).get('sources', [])
        sources = self._sources or state.get('sources', [])
        for w_idx, wav in enumerate(state.get('wav_list', [])):
            if w_idx >= len(offsets):
                continue
            cxoff, cyoff = offsets[w_idx]
            rows = results_by_wav.get(int(wav), [])
            for s_idx, row in enumerate(rows):
                if s_idx < len(sources):
                    row['x0_arcsec'] = float(sources[s_idx].get('x0', 0.0)) - cxoff
                    row['y0_arcsec'] = float(sources[s_idx].get('y0', 0.0)) - cyoff
                if s_idx < len(fit_sources):
                    row['fit_x_arcsec'] = float(fit_sources[s_idx]['xs_arcsec']) - cxoff
                    row['fit_y_arcsec'] = float(fit_sources[s_idx]['ys_arcsec']) - cyoff
            if rows and pm_start_radec is not None:
                try:
                    wcs = WCS(state['wcs_headers'][w_idx])
                    img = state['images'][w_idx]
                    aspp = float(state['aspp_list'][w_idx])
                    ny, nx = img.shape
                    cx = (nx - 1) / 2.0
                    cy = (ny - 1) / 2.0
                    xpix, ypix = wcs.wcs_world2pix(
                        [[pm_start_radec[0], pm_start_radec[1]]], 0)[0]
                    rows[0]['pm_x0_arcsec'] = (float(xpix) - cx) * aspp
                    rows[0]['pm_y0_arcsec'] = (float(ypix) - cy) * aspp
                except Exception:
                    pass
        return results_by_wav

    def _catalog_sources_for_state(self, state: dict) -> list[dict]:
        if self.db_path is None:
            return []
        if not state.get('wav_list'):
            return []
        try:
            row = min(range(len(state['wav_list'])), key=lambda i: int(state['wav_list'][i]))
            img = state['images'][row]
            aspp = float(state['aspp_list'][row])
            wcs = WCS(state['wcs_headers'][row])
            ny, nx = img.shape
            cx = (nx - 1) / 2.0
            cy = (ny - 1) / 2.0
            ra, dec = wcs.wcs_pix2world([[cx, cy]], 0)[0]
            radius = 0.5 * float(np.hypot(nx, ny)) * aspp + 5.0
            with HerschelDB(self.db_path) as db:
                observation_epoch = state.get('observation_epoch')
                if observation_epoch is None:
                    fits_rows = db.get_fits_for_obsid(state['obsid'])
                    if not fits_rows.empty:
                        observation_epoch = decimal_year(
                            fits_rows.iloc[0].get('date-obs'), fallback=2011.5)
                    else:
                        observation_epoch = 2011.5
                    state['observation_epoch'] = float(observation_epoch)
                return db.get_external_catalog_sources_near(
                    ra, dec, radius, observation_epoch=float(observation_epoch))
        except Exception as exc:
            self._set_status(f'Catalog overlay failed: {exc}', 'orange')
            return []

    def _draw(self):
        state = self._state
        if state is None:
            return
        self._load_fits_header_radec(state)
        display_results_by_wav = self._display_results_by_wav(state)

        # Disconnect old click handler and close old figure
        if self._fig is not None:
            if self._cid is not None:
                try:
                    self._fig.canvas.mpl_disconnect(self._cid)
                except Exception:
                    pass
            plt.close(self._fig)
            self._fig = None

        with self._out_fig:
            self._out_fig.clear_output(wait=True)
            self._fig = make_diagnostic_figure(
                state['obsid'],
                state['wav_list'],
                state['images'],
                state['models'],
                state['residuals'],
                state['wcs_headers'],
                state['aspp_list'],
                display_results_by_wav,
                primary_name=state['primary_name'],
                catalog_sources=(
                    self._catalog_sources_for_state(state)
                    if self._btn_catalog_sources.value else None),
            )
            if hasattr(self._fig.canvas, 'header_visible'):
                self._fig.canvas.header_visible = False
            self._cid = self._fig.canvas.mpl_connect(
                'button_press_event', self._on_click)
            plt.show()

        fit = state['fit']
        src0 = fit['sources'][0]
        self._update_large_offset_display(display_results_by_wav)
        self._set_status(
            f'χ²/dof={fit["chisq_dof"]:.3f}  |  '
            f'{len(self._sources)} source(s)  |  '
            f'xs={src0["xs_arcsec"]:.2f}"  ys={src0["ys_arcsec"]:.2f}"  |  '
            f'Mode: {self._mode}')

    # ------------------------------------------------------------------ #
    # Click handler                                                        #
    # ------------------------------------------------------------------ #

    def _on_click(self, event):
        """Translate a mouse click in a data panel to a source position edit."""
        if event.inaxes is None or self._mode == MODE_NONE:
            return
        if event.xdata is None or event.ydata is None:
            return

        # Data panels are every 3rd axis (col 0 per row)
        state  = self._state
        n_wav  = len(state['wav_list'])
        all_ax = self._fig.axes
        data_axes = [all_ax[r * 3] for r in range(n_wav) if r * 3 < len(all_ax)]

        if event.inaxes not in data_axes:
            self._set_status(
                'Click on the data (left column) panel to reposition.', '#888')
            return

        row  = data_axes.index(event.inaxes)
        aspp = state['aspp_list'][row]
        img  = state['images'][row]
        cxoff_as, cyoff_as = state.get('image_center_offsets_arcsec', [(0.0, 0.0)] * n_wav)[row]
        cy   = (img.shape[0] - 1) / 2.0
        cx   = (img.shape[1] - 1) / 2.0

        # WCSAxes keeps data coords in pixel space; event gives (col, row)
        xs_as = (event.xdata - cx) * aspp + cxoff_as
        ys_as = (event.ydata - cy) * aspp + cyoff_as

        if self._mode == MODE_MOVE:
            self._sources[0]['x0'] = xs_as
            self._sources[0]['y0'] = ys_as
            self._fit_input_dirty = True
            pm_offsets = self._primary_pm_base_offsets_arcsec()
            if pm_offsets is not None:
                dx_pm = xs_as - pm_offsets[0]
                dy_pm = ys_as - pm_offsets[1]
                self._set_status(
                    f'Primary moved to ({xs_as:.1f}", {ys_as:.1f}")  |  '
                    f'offset from PM start: dx={dx_pm:+.1f}", dy={dy_pm:+.1f}"  —  '
                    'click Re-fit to apply')
            else:
                self._set_status(
                    f'Primary moved to ({xs_as:.1f}", {ys_as:.1f}")  —  click Re-fit to apply')

        elif self._mode == MODE_ADD:
            name = self._next_extra_source_name()
            self._sources.append({
                'name':   name,
                'x0':     xs_as,
                'y0':     ys_as,
                'dbltie': bool(self._chk_dbltie.value),
            })
            self._fit_input_dirty = True
            self._refresh_extra_name_editor()
            self._refresh_dbltie_widget()
            self._append_source_class_default()
            self._set_status(
                f'Added {name} at ({xs_as:.1f}", {ys_as:.1f}")  —  click Re-fit to apply')

    # ------------------------------------------------------------------ #
    # Button callbacks                                                     #
    # ------------------------------------------------------------------ #

    def _cb_rm_src(self, b):
        if len(self._sources) <= 1:
            self._set_status('Cannot remove the primary source.', 'orange')
            return
        removed = self._sources.pop()
        self._fit_input_dirty = True
        self._refresh_extra_name_editor()
        self._refresh_dbltie_widget()
        self._trim_source_class_editor()
        self._set_status(f'Removed "{removed["name"]}"  —  click Re-fit to apply')

    def _cb_mode(self, change):
        self._mode = change['new']
        state = self._state
        if state is not None:
            fit = state['fit']
            src0 = fit['sources'][0]
            self._set_status(
                f'χ²/dof={fit["chisq_dof"]:.3f}  |  '
                f'{len(self._sources)} source(s)  |  '
                f'xs={src0["xs_arcsec"]:.2f}"  ys={src0["ys_arcsec"]:.2f}"  |  '
                f'Mode: {self._mode}')

    def _cb_save_review(self, b):
        self._save_review(force=True)

    def _cb_clear_psf_offset(self, b):
        if self.db_path is None:
            self._set_status('No DB path configured — cannot clear psf_offset.', 'red')
            return
        state = self._state
        if state is None:
            return

        pm_offsets = self._primary_pm_base_offsets_arcsec()
        try:
            with HerschelDB(self.db_path) as db:
                old_offset = db.get_psf_offset(state['obsid'])
                db.clear_psf_offset(state['obsid'], preserve_dbltie=True)
        except Exception as exc:
            self._set_status(f'Could not clear psf_offset: {exc}', 'red')
            return

        moved = False
        if pm_offsets is not None and self._sources:
            old_x = float(self._sources[0].get('x0', 0.0))
            old_y = float(self._sources[0].get('y0', 0.0))
            self._sources[0]['x0'] = float(pm_offsets[0])
            self._sources[0]['y0'] = float(pm_offsets[1])
            moved = (
                abs(old_x - float(pm_offsets[0])) > 1e-6
                or abs(old_y - float(pm_offsets[1])) > 1e-6
            )
            self._update_source_start_metadata()
            state['sources'] = [dict(s) for s in self._sources]
            if moved:
                self._fit_input_dirty = True

        self._draw()
        if old_offset is None:
            offset_text = 'no stored psf_offset was present'
        else:
            offset_text = (
                f'previous dx={old_offset["xoff"]:+.2f}", '
                f'dy={old_offset["yoff"]:+.2f}"')
        if moved:
            self._set_status(
                f'psf_offset set to zero ({offset_text}); primary start reset '
                'to PM start — click Re-fit to apply.',
                '#080')
        else:
            self._set_status(
                f'psf_offset set to zero ({offset_text}).',
                '#080')

    def _cb_catalog_sources(self, change=None):
        self._btn_catalog_sources.description = (
            'Catalog: on' if self._btn_catalog_sources.value else 'Catalog: off')
        if self._state is not None:
            self._draw()

    def _cb_extra_names_changed(self, change=None):
        if self._loading_source_names:
            return
        self._apply_extra_name_edits(refresh_text=False)

    def _cb_dbltie_changed(self, change=None):
        if self._loading_dbltie:
            return
        value = bool(self._chk_dbltie.value)
        changed = False
        for src in self._sources[1:]:
            old = bool(src.get('dbltie'))
            src['dbltie'] = value
            changed = changed or (old != value)
        if self._state is not None:
            self._state['sources'] = [dict(s) for s in self._sources]
        if changed:
            self._fit_input_dirty = True
            self._set_status(
                'Relative source x/y setting changed; click Re-fit before accepting.',
                '#555')

    def _cb_apertures_changed(self, change=None):
        if self._loading_apertures:
            return
        try:
            self._apply_aperture_edits()
            self._set_status('Apertures updated; Re-fit or Accept to recompute photometry.', '#555')
        except ValueError as exc:
            self._set_status(str(exc), 'red')

    def _cb_refit(self, b):
        state = self._state
        if state is None:
            return
        self._apply_extra_name_edits(refresh_text=True)
        try:
            self._apply_aperture_edits(refresh_text=True)
        except ValueError as exc:
            self._set_status(str(exc), 'red')
            return
        self._set_status('Re-fitting…')
        try:
            fit = fit_psf_multi(
                images           = state['images'],
                errors           = state['errors'],
                psfs             = state['psfs'],
                aspp_list        = state['aspp_list'],
                sources          = self._sources,
                pos_limit_arcsec = self.pos_limit,
                wav_list         = state['wav_list'],
                image_center_offsets_arcsec = state.get(
                    'image_center_offsets_arcsec',
                    [(0.0, 0.0)] * len(state['wav_list'])),
                model_builder = state.get(
                    'model_builder',
                    state.get('fit', {}).get('model_builder', 'default')),
            )
        except Exception as exc:
            self._set_status(f'Re-fit failed: {exc}', 'red')
            return

        results_by_wav = self._make_results_by_wav(fit, state)
        state['fit']            = fit
        state['models']         = fit['models']
        state['residuals']      = fit['residuals']
        state['results_by_wav'] = results_by_wav
        state['sources']        = [dict(s) for s in self._sources]
        self._fit_input_dirty = False
        self._sync_result_names()

        self._draw()
        src0 = fit['sources'][0]
        self._set_status(
            f'Re-fit  χ²/dof={fit["chisq_dof"]:.3f}  |  '
            f'xs={src0["xs_arcsec"]:.2f}"  ys={src0["ys_arcsec"]:.2f}"')

    def _cb_accept(self, b):
        if self.db_path is None:
            self._set_status('No DB path configured — cannot write results.', 'red')
            return
        state = self._state
        if state is None:
            return
        self._apply_extra_name_edits(refresh_text=True)
        self._sync_result_names()
        try:
            self._apply_aperture_edits(refresh_text=True)
        except ValueError as exc:
            self._set_status(str(exc), 'red')
            return
        if self._fit_input_dirty:
            self._set_status(
                'Source positions changed; click Re-fit before accepting.', 'orange')
            return
        if not self._fit_matches_editable_sources():
            self._set_status(
                'Source list changed; click Re-fit before accepting.', 'orange')
            return
        state['results_by_wav'] = self._make_results_by_wav(state['fit'], state)
        self._sync_result_names()
        if not self._save_review(force=True, silent=True):
            return
        all_rows = [r for rows in state['results_by_wav'].values() for r in rows]
        if not all_rows:
            self._set_status('No results to write.', 'orange')
            return
        try:
            with HerschelDB(self.db_path) as db:
                psf_offset = self._psf_offset_from_primary_start(db)
                db.write_psf_results(all_rows, table=self.results_table)
                db.write_psf_extra(
                    state['obsid'],
                    self._psf_extra_rows_from_fit(state),
                )
                db.write_psf_ap(state['obsid'], self._aperture_overrides)
                if psf_offset is not None:
                    xoff, yoff, dbltie = psf_offset
                    meaningful = (
                        bool(dbltie)
                        or abs(xoff) >= PSF_OFFSET_MIN_ARCSEC
                        or abs(yoff) >= PSF_OFFSET_MIN_ARCSEC
                    )
                    if meaningful:
                        db.write_psf_offset(
                            state['obsid'], xoff, yoff, dbltie=dbltie)
                    else:
                        # Unmoved start: drop any stale row so a missing row
                        # consistently means zero positional correction.
                        db.delete_psf_offset(state['obsid'])
            self._update_source_start_metadata()
            fitstate_path = self._save_current_fitstate()
            self._set_status(
                f'Accepted  •  {len(all_rows)} row(s) written  |  '
                f'fitstate saved: {fitstate_path.name}  |  '
                f'χ²/dof={state["fit"]["chisq_dof"]:.3f}', '#080')
        except Exception as exc:
            self._set_status(f'DB write failed: {exc}', 'red')
            return
        self._navigate(self._idx + 1)

    # ------------------------------------------------------------------ #
    # Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _primary_source_name(self) -> str:
        if self._sources:
            name = _source_name_text(self._sources[0].get('name'))
            if name:
                return name
        state = self._state or {}
        return _source_name_text(state.get('primary_name')) or self._review_name or 'source'

    def _extra_name_base(self) -> str:
        for src in self._sources[1:]:
            name = _source_name_text(src.get('name'))
            match = re.search(r'X\d+$', name)
            if match and match.start() > 0:
                return name[:match.start()]
        base = self._primary_source_name()
        if not base:
            return 'source'
        return base

    def _next_extra_source_name(self,
                                reserved: set[str] | None = None,
                                include_existing: bool = True) -> str:
        base = self._extra_name_base()
        used = set()
        if include_existing:
            used = {_source_name_text(s.get('name')) for s in self._sources}
            used = {u for u in used if u}
        if reserved:
            used |= {u for u in reserved if u}

        nums = []
        for name in used:
            n = _extra_suffix_number(name, base)
            if n is not None:
                nums.append(n)
        n = max(nums, default=0) + 1
        candidate = f'{base}X{n}'
        while candidate in used:
            n += 1
            candidate = f'{base}X{n}'
        return candidate

    def _refresh_extra_name_editor(self):
        self._loading_source_names = True
        try:
            self._txt_extra_names.value = '\n'.join(
                _source_name_text(s.get('name')) for s in self._sources[1:])
        finally:
            self._loading_source_names = False

    def _refresh_dbltie_widget(self):
        self._loading_dbltie = True
        try:
            self._chk_dbltie.disabled = len(self._sources) <= 1
            self._chk_dbltie.value = any(
                bool(s.get('dbltie')) for s in self._sources[1:])
        finally:
            self._loading_dbltie = False

    def _current_source_names(self) -> list[str]:
        names = []
        for i, src in enumerate(self._sources):
            name = _source_name_text(src.get('name'))
            if not name:
                name = self._review_name if i == 0 else f'sourceX{i}'
            names.append(name)
        return names

    def _result_source_names(self) -> list[str]:
        state = self._state
        if state is None:
            return []
        for wav in state.get('wav_list', []):
            rows = state.get('results_by_wav', {}).get(int(wav), [])
            if rows:
                return [
                    _source_name_text(row.get('name')) or f'source{i}'
                    for i, row in enumerate(rows)
                ]
        return []

    @staticmethod
    def _format_class_value(value) -> str:
        if value is None:
            return 'None'
        try:
            if np.isnan(value):
                return 'None'
        except TypeError:
            pass
        return str(int(value))

    @staticmethod
    def _parse_class_value(text: str):
        stripped = str(text).strip()
        if stripped.lower() in {'', '-', 'none', 'null', 'nan'}:
            return None
        try:
            value = int(float(stripped))
        except Exception as exc:
            raise ValueError(f'Invalid class flag {text!r}') from exc
        if value < 0 or value > 5:
            raise ValueError(f'Class flag must be 0-5 or None: {text!r}')
        return value

    def _parse_source_class_editor(self,
                                   source_count: int | None = None,
                                   pad_missing: bool = True) -> list[int | None]:
        if source_count is None:
            source_count = len(self._current_source_names())
        values = self._raw_source_class_editor_values()
        if len(values) > source_count:
            raise ValueError(
                f'Got {len(values)} class flags for {source_count} source(s)')
        if pad_missing:
            while len(values) < source_count:
                values.append(None if len(values) == 0 else 5)
        return values

    def _raw_source_class_editor_values(self) -> list[int | None]:
        text = self._txt_source_classes.value.strip()
        parts = [] if not text else [part.strip() for part in text.split(',')]
        return [self._parse_class_value(part) for part in parts]

    def _set_source_class_editor(self, values: list[int | None]) -> None:
        self._loading_source_classes = True
        try:
            self._txt_source_classes.value = ','.join(
                self._format_class_value(v) for v in values)
            first = values[0] if values else None
            if first not in {v for _, v in CLASSIFICATION_OPTIONS}:
                first = None
            self._dd_class_flag.value = first
        finally:
            self._loading_source_classes = False

    def _refresh_source_class_editor(self, values: list[int | None] | None = None) -> None:
        if values is None:
            values = [None if i == 0 else 5 for i in range(len(self._sources))]
        self._set_source_class_editor(values)

    def _append_source_class_default(self) -> None:
        old_count = max(len(self._sources) - 1, 0)
        try:
            values = self._raw_source_class_editor_values()[:old_count]
        except ValueError:
            first = self._dd_class_flag.value
            values = [first if i == 0 else 5 for i in range(old_count)]
        while len(values) < old_count:
            values.append(None if len(values) == 0 else 5)
        values.append(5)
        self._set_source_class_editor(values)
        self._set_review_dirty(True)

    def _trim_source_class_editor(self) -> None:
        new_count = len(self._sources)
        try:
            values = self._raw_source_class_editor_values()[:new_count]
        except ValueError:
            first = self._dd_class_flag.value
            values = [first if i == 0 else 5 for i in range(new_count)]
        while len(values) < new_count:
            values.append(None if len(values) == 0 else 5)
        self._set_source_class_editor(values)
        self._set_review_dirty(True)

    def _apply_extra_name_edits(self, refresh_text: bool = False):
        if len(self._sources) <= 1:
            if refresh_text:
                self._refresh_extra_name_editor()
            return

        lines = [line.strip() for line in self._txt_extra_names.value.splitlines()]
        reserved = {_source_name_text(self._sources[0].get('name'))}
        changed = False
        for i, src in enumerate(self._sources[1:], start=1):
            current = _source_name_text(src.get('name'))
            candidate = lines[i - 1] if i - 1 < len(lines) else current
            if not candidate:
                candidate = current or self._next_extra_source_name(
                    reserved, include_existing=False)
            if candidate in reserved:
                candidate = self._next_extra_source_name(
                    reserved, include_existing=False)
            reserved.add(candidate)
            if current != candidate:
                src['name'] = candidate
                changed = True

        if changed:
            state = self._state
            if state is not None:
                state['sources'] = [dict(s) for s in self._sources]
                if state.get('fit') is not None:
                    for i, src in enumerate(self._sources):
                        fit_sources = state['fit'].get('sources', [])
                        if i < len(fit_sources):
                            fit_sources[i]['name'] = _source_name_text(src.get('name'))
                self._sync_result_names()

        if refresh_text:
            self._refresh_extra_name_editor()

    def _sync_result_names(self):
        state = self._state
        if state is None:
            return
        names = [_source_name_text(s.get('name')) for s in self._sources]
        for rows in state.get('results_by_wav', {}).values():
            for i, row in enumerate(rows):
                if i < len(names) and names[i]:
                    row['name'] = names[i]

    def _load_aperture_widgets(self):
        state = self._state
        wavs = {int(w) for w in state.get('wav_list', [])}
        overrides = {}
        if isinstance(state.get('aperture_overrides_arcsec'), dict):
            overrides.update({
                int(w): float(v)
                for w, v in state['aperture_overrides_arcsec'].items()
                if v is not None and np.isfinite(float(v))
            })

        if self.db_path is not None:
            try:
                with HerschelDB(self.db_path) as db:
                    overrides.update(db.get_psf_ap(state['obsid']))
            except Exception as exc:
                self._set_status(f'Could not load psf_ap: {exc}', 'red')

        for wav, rows in state.get('results_by_wav', {}).items():
            iwav = int(wav)
            if iwav in overrides or not rows:
                continue
            aprad = rows[0].get('aprad')
            default = DEFAULT_APRAD.get(iwav, 5.0)
            try:
                aprad = float(aprad)
            except Exception:
                continue
            if np.isfinite(aprad) and not np.isclose(aprad, default):
                overrides[iwav] = aprad

        self._aperture_overrides = {
            int(w): float(v)
            for w, v in overrides.items()
            if int(w) in wavs and np.isfinite(float(v))
        }
        self._loading_apertures = True
        try:
            self._aperture_box.children = [
                self._aperture_fields[w] for w in WAVES_REVIEW if w in wavs
            ]
            for wav, field in self._aperture_fields.items():
                field.disabled = wav not in wavs
                field.value = (
                    f'{self._aperture_overrides[wav]:g}'
                    if wav in self._aperture_overrides else ''
                )
                field.placeholder = str(DEFAULT_APRAD.get(wav, ''))
        finally:
            self._loading_apertures = False

    def _apply_aperture_edits(self, refresh_text: bool = False):
        state = self._state
        wavs = {int(w) for w in state.get('wav_list', [])} if state is not None else set()
        overrides = {}
        for wav, field in self._aperture_fields.items():
            if wav not in wavs:
                continue
            text = field.value.strip()
            if not text:
                continue
            try:
                value = float(text)
            except ValueError as exc:
                raise ValueError(f'Invalid {wav}um aperture radius: {text!r}') from exc
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{wav}um aperture radius must be positive')
            overrides[wav] = value

        self._aperture_overrides = overrides
        if state is not None:
            state['aperture_overrides_arcsec'] = dict(overrides)
        if refresh_text:
            self._loading_apertures = True
            try:
                for wav, field in self._aperture_fields.items():
                    if wav in wavs:
                        field.value = f'{overrides[wav]:g}' if wav in overrides else ''
            finally:
                self._loading_apertures = False

    def _aperture_radius_for_wav(self, wav: int) -> float:
        iwav = int(wav)
        return float(self._aperture_overrides.get(
            iwav, DEFAULT_APRAD.get(iwav, 5.0)))

    def _fit_matches_editable_sources(self) -> bool:
        state = self._state
        if state is None:
            return False
        fit_sources = state.get('fit', {}).get('sources', [])
        if len(fit_sources) != len(self._sources):
            return False
        for rows in state.get('results_by_wav', {}).values():
            if len(rows) != len(self._sources):
                return False
        return True

    def _psf_extra_rows_from_fit(self, state: dict) -> list[dict]:
        fit_sources = state.get('fit', {}).get('sources', [])
        if len(fit_sources) <= 1:
            return []
        primary = fit_sources[0]
        x0 = float(primary.get('xs_arcsec', 0.0))
        y0 = float(primary.get('ys_arcsec', 0.0))
        rows = []
        for src in fit_sources[1:]:
            name = _source_name_text(src.get('name'))
            if not name:
                continue
            rows.append({
                'name': name,
                'xoff': float(src.get('xs_arcsec', 0.0)) - x0,
                'yoff': float(src.get('ys_arcsec', 0.0)) - y0,
            })
        return rows

    def _primary_start_radec_from_sources(self) -> tuple[float, float] | None:
        state = self._state
        if state is None or not self._sources:
            return None
        anchor = _infer_anchor_radec(state)
        if anchor is None:
            return None
        src0 = self._sources[0]
        return offsets_to_radec(
            float(src0.get('x0', 0.0)),
            float(src0.get('y0', 0.0)),
            anchor[0],
            anchor[1],
        )

    def _observation_epoch(self) -> float:
        state = self._state
        if state is not None and state.get('observation_epoch') is not None:
            try:
                return float(state['observation_epoch'])
            except Exception:
                pass
        if self.db_path is not None and state is not None:
            # Both PACS wavelengths are observed simultaneously, so the first
            # row with a usable date-obs gives the (single) observation epoch
            # for the whole ObsID; the per-wavelength choice does not matter.
            for row in self._allfits_rows_for_current_obsid():
                epoch = decimal_year(row.get('date-obs'), fallback=np.nan)
                if np.isfinite(epoch):
                    state['observation_epoch'] = float(epoch)
                    return float(epoch)
        return 2011.5

    def _allfits_rows_for_current_obsid(self) -> list[dict]:
        state = self._state
        if state is None or self.db_path is None:
            return []
        obsid = str(state['obsid'])
        try:
            con = sqlite3.connect(
                f'file:{Path(self.db_path)}?mode=ro&immutable=1',
                uri=True,
            )
            try:
                rows = con.execute(
                    '''SELECT no, wavelnth, "date-obs"
                       FROM AllFits
                       WHERE obsid LIKE ?
                       ORDER BY wavelnth''',
                    (f'%{obsid}%',),
                ).fetchall()
            finally:
                con.close()
        except Exception:
            return []
        return [
            {'no': int(no), 'wavelnth': int(wav), 'date-obs': date_obs}
            for no, wav, date_obs in rows
        ]

    def _get_catalog_match_store(self) -> CatalogMatchStore | None:
        if self.db_path is None:
            return None
        if self._catalog_match_store is None:
            self._catalog_match_store = CatalogMatchStore(db_path=self.db_path)
        return self._catalog_match_store

    def _primary_simbad_origin_radec(self) -> tuple[float, float] | None:
        state = self._state
        sources = state.get('sources') if state is not None else None
        if not sources or self.db_path is None:
            return None
        origin = _source_name_text(sources[0].get('origin'))
        if not origin.lower().startswith('simbad:'):
            return None
        source_id = origin.split(':', 1)[1].strip()
        if not source_id:
            return None
        try:
            con = sqlite3.connect(
                f'file:{Path(self.db_path)}?mode=ro&immutable=1',
                uri=True,
            )
            try:
                row = con.execute(
                    '''SELECT ra, dec, pmra, pmdec, coord_epoch
                       FROM simbad_sources
                       WHERE main_id = ?
                       LIMIT 1''',
                    (source_id,),
                ).fetchone()
            finally:
                con.close()
        except Exception:
            return None
        if row is None:
            return None
        ra, dec, pmra, pmdec, coord_epoch = row
        try:
            from_epoch = (
                float(coord_epoch)
                if coord_epoch is not None and np.isfinite(float(coord_epoch))
                else MATCH_EPOCH
            )
        except Exception:
            from_epoch = MATCH_EPOCH
        return apply_pm_to_epoch(
            float(ra),
            float(dec),
            pmra,
            pmdec,
            from_epoch,
            self._observation_epoch(),
        )

    def _primary_catalog_match_radec(self) -> tuple[float, float] | None:
        state = self._state
        if state is None:
            return None

        # Prefer the saved origin because it preserves the source identity even
        # after the editable start coordinates have been moved and re-saved.
        origin_radec = self._primary_simbad_origin_radec()
        if origin_radec is not None:
            return origin_radec

        store = self._get_catalog_match_store()
        if store is None:
            return None
        epoch = self._observation_epoch()
        for row in self._allfits_rows_for_current_obsid():
            match = store.get_for_allfits_no(row['no'], target_epoch=epoch)
            if match is not None:
                return float(match['ra']), float(match['de'])
        return None

    def _primary_pm_base_radec(self) -> tuple[float, float] | None:
        state = self._state
        if state is None:
            return None
        catalog_base = self._primary_catalog_match_radec()
        if catalog_base is not None:
            return catalog_base
        sources = state.get('sources') or []
        if not sources:
            return None
        src0 = sources[0]
        if 'ra_start' not in src0 or 'de_start' not in src0:
            return None
        start_ra = float(src0['ra_start'])
        start_dec = float(src0['de_start'])
        if self.db_path is None:
            return start_ra, start_dec
        try:
            with HerschelDB(self.db_path) as db:
                old_offset = db.get_psf_offset(state['obsid'])
        except Exception:
            old_offset = None
        if old_offset is None:
            return start_ra, start_dec
        return _unapply_idl_offset(
            start_ra,
            start_dec,
            old_offset['xoff'],
            old_offset['yoff'],
        )

    def _primary_pm_base_offsets_arcsec(self) -> tuple[float, float] | None:
        state = self._state
        if state is None:
            return None
        anchor = _infer_anchor_radec(state)
        base = self._primary_pm_base_radec()
        if anchor is None or base is None:
            return None
        return radec_to_offsets_arcsec(base[0], base[1], anchor[0], anchor[1])

    def _primary_base_radec_for_psf_offset(self, db: HerschelDB
                                           ) -> tuple[float, float] | None:
        state = self._state
        if state is None:
            return None
        catalog_base = self._primary_catalog_match_radec()
        if catalog_base is not None:
            return catalog_base
        sources = state.get('sources') or []
        if not sources:
            return None
        src0 = sources[0]
        if 'ra_start' not in src0 or 'de_start' not in src0:
            return None
        start_ra = float(src0['ra_start'])
        start_dec = float(src0['de_start'])
        old_offset = db.get_psf_offset(state['obsid'])
        if old_offset is None:
            return start_ra, start_dec
        return _unapply_idl_offset(
            start_ra,
            start_dec,
            old_offset['xoff'],
            old_offset['yoff'],
        )

    def _psf_offset_from_primary_start(self, db: HerschelDB
                                       ) -> tuple[float, float, bool] | None:
        state = self._state
        if state is None:
            return None
        desired = self._primary_start_radec_from_sources()
        base = self._primary_base_radec_for_psf_offset(db)
        if desired is None or base is None:
            return None
        xoff, yoff = radec_to_offsets_arcsec(
            desired[0], desired[1], base[0], base[1])
        old_offset = db.get_psf_offset(state['obsid'])
        if len(self._sources) > 1:
            dbltie = any(bool(s.get('dbltie')) for s in self._sources[1:])
        else:
            dbltie = bool(old_offset.get('dbltie')) if old_offset is not None else False
        return xoff, yoff, dbltie

    def _update_source_start_metadata(self) -> None:
        state = self._state
        if state is None:
            return
        anchor = _infer_anchor_radec(state)
        if anchor is None:
            return
        for src in self._sources:
            ra_start, de_start = offsets_to_radec(
                float(src.get('x0', 0.0)),
                float(src.get('y0', 0.0)),
                anchor[0],
                anchor[1],
            )
            src['ra_start'] = ra_start
            src['de_start'] = de_start

    def _save_current_fitstate(self) -> Path:
        state = self._state
        if state is None:
            raise ValueError('No current fitstate to save')
        self._apply_extra_name_edits(refresh_text=True)
        self._apply_aperture_edits(refresh_text=True)
        self._sync_result_names()
        self._update_source_start_metadata()
        state['sources'] = [dict(s) for s in self._sources]
        state['aperture_overrides_arcsec'] = dict(self._aperture_overrides)
        return save_fitstate(state)

    def _review_source_name(self, state: dict) -> str:
        for wav in state.get('wav_list', []):
            rows = state.get('results_by_wav', {}).get(int(wav), [])
            if rows:
                return str(rows[0].get('name') or state.get('primary_name') or '')
        return str(state.get('primary_name') or '')

    @staticmethod
    def _as_int_or_none(value):
        if value is None:
            return None
        try:
            if np.isnan(value):
                return None
        except TypeError:
            pass
        try:
            return int(value)
        except Exception:
            return None

    @staticmethod
    def _flag_level(value) -> int:
        if value is None:
            return 0
        try:
            if np.isnan(value):
                return 0
        except TypeError:
            pass
        try:
            return max(0, min(int(float(value)), 2))
        except Exception:
            return 0

    def _iter_review_level_checkboxes(self):
        for group in (self._cirrus_flags, self._confusion_flags):
            for by_level in group.values():
                yield from by_level.values()

    def _set_review_flag_level(self, group: dict, wav: int, value) -> None:
        level_value = self._flag_level(value)
        for level, cb in group[wav].items():
            cb.value = (level == level_value)

    def _get_review_flag_level(self, group: dict, wav: int) -> int:
        for level in REVIEW_FLAG_LEVELS:
            if group[wav][level].value:
                return int(level)
        return 0

    def _review_flag_panel(self):
        return widgets.VBox([
            widgets.HBox([
                self._review_flag_grid('Cirrus', self._cirrus_flags),
                self._review_flag_grid('Conf.', self._confusion_flags),
            ]),
        ], layout=widgets.Layout(margin='0 0 0 10px'))

    def _review_flag_grid(self, title: str, group: dict):
        children = [
            widgets.HTML(f'<b>{title}</b>'),
            widgets.Label('yes', layout=widgets.Layout(width='38px')),
            widgets.Label('YES', layout=widgets.Layout(width='38px')),
        ]
        for wav in WAVES_REVIEW:
            children.append(widgets.Label(str(wav), layout=widgets.Layout(width='42px')))
            children.extend(group[wav][level] for level in REVIEW_FLAG_LEVELS)
        return widgets.GridBox(
            children,
            layout=widgets.Layout(
                grid_template_columns='48px 38px 38px',
                grid_gap='1px 4px',
                margin='0 12px 0 0',
            ))

    def _load_review_widgets(self):
        state = self._state
        self._review_name = self._review_source_name(state)
        obs_row = None
        source_row = None
        source_rows: dict[str, dict | None] = {}
        source_names = self._current_source_names()
        if self.db_path is not None:
            try:
                with HerschelDB(self.db_path) as db:
                    obs_row = db.get_psf_observation_review(state['obsid'])
                    for name in source_names:
                        source_rows[name] = db.get_psf_source_review(
                            state['obsid'], name)
                    source_row = source_rows.get(self._review_name)
            except Exception as exc:
                self._set_status(f'Could not load review tables: {exc}', 'red')
        if obs_row is None:
            obs_row = {
                'obsid': state['obsid'],
                'name': self._review_name,
                'notes': None,
                'last_checked': None,
                'large_offset_flag': 0,
            }
        if source_row is None:
            source_row = {
                'obsid': state['obsid'],
                'name': self._review_name,
                'classification_flag': None,
                'simbad_name': None,
            }

        self._loading_review = True
        try:
            class_flag = self._as_int_or_none(source_row.get('classification_flag'))
            if class_flag not in {v for _, v in CLASSIFICATION_OPTIONS}:
                class_flag = None
            self._dd_class_flag.value = class_flag
            class_values = []
            for i, name in enumerate(source_names):
                row = source_rows.get(name) or {}
                value = self._as_int_or_none(row.get('classification_flag'))
                if value not in {v for _, v in CLASSIFICATION_OPTIONS}:
                    value = None if i == 0 else 5
                class_values.append(value)
            self._set_source_class_editor(class_values)
            self._txt_notes.value = (
                '' if obs_row.get('notes') is None else str(obs_row.get('notes')))
            for wav in WAVES_REVIEW:
                self._set_review_flag_level(
                    self._cirrus_flags, wav, obs_row.get(f'cirrus_{wav}_flag'))
                self._set_review_flag_level(
                    self._confusion_flags, wav, obs_row.get(f'confusion_{wav}_flag'))
        finally:
            self._loading_review = False

        simbad = source_row.get('simbad_name') or ''
        last_checked = obs_row.get('last_checked') or ''
        self._lbl_review.value = (
            '<b>Review:</b> '
            f'<span style="font-family:monospace">{self._review_name}</span>'
            f' &nbsp; SIMBAD: {simbad or "-"}'
            f' &nbsp; checked: {last_checked or "-"}'
        )
        self._set_review_dirty(False)
        self._update_large_offset_display()

    def _observation_review_values(self) -> dict:
        notes = self._txt_notes.value.strip()
        values = {
            'notes': notes or None,
            'last_checked': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        }
        for wav in WAVES_REVIEW:
            values[f'cirrus_{wav}_flag'] = self._get_review_flag_level(
                self._cirrus_flags, wav)
            values[f'confusion_{wav}_flag'] = self._get_review_flag_level(
                self._confusion_flags, wav)
        return values

    def _source_review_values(self) -> dict:
        return {
            'classification_flag': self._dd_class_flag.value,
        }

    def _source_classification_updates(self) -> list[tuple[str, int | None]]:
        values = self._parse_source_class_editor(pad_missing=True)
        names = self._current_source_names()
        result_names = self._result_source_names()
        if self._fit_input_dirty and result_names and len(result_names) < len(names):
            names = result_names
            values = values[:len(names)]
        if len(values) < len(names):
            while len(values) < len(names):
                values.append(None if len(values) == 0 else 5)
        return list(zip(names, values))

    def _cb_review_level_flag(self, change, by_level: dict, level: int):
        if self._loading_review or self._loading_flag_levels:
            return
        if change['new']:
            self._loading_flag_levels = True
            try:
                for other_level, cb in by_level.items():
                    if other_level != level:
                        cb.value = False
            finally:
                self._loading_flag_levels = False
        self._set_review_dirty(True)

    def _cb_primary_class_changed(self, change):
        if self._loading_review or self._loading_source_classes:
            return
        try:
            values = self._parse_source_class_editor(pad_missing=True)
        except ValueError:
            values = [None if i == 0 else 5 for i in range(len(self._sources))]
        if not values and self._sources:
            values = [None if i == 0 else 5 for i in range(len(self._sources))]
        if values:
            values[0] = change['new']
            self._set_source_class_editor(values)
        self._set_review_dirty(True)

    def _cb_source_classes_changed(self, change):
        if self._loading_review or self._loading_source_classes:
            return
        try:
            values = self._parse_source_class_editor(pad_missing=True)
        except ValueError as exc:
            self._set_status(str(exc), 'red')
            self._set_review_dirty(True)
            return
        first = values[0] if values else None
        if first not in {v for _, v in CLASSIFICATION_OPTIONS}:
            first = None
        self._loading_source_classes = True
        try:
            self._dd_class_flag.value = first
        finally:
            self._loading_source_classes = False
        self._set_review_dirty(True)

    def _mark_review_dirty(self, change=None):
        if self._loading_review:
            return
        self._set_review_dirty(True)

    def _set_review_dirty(self, dirty: bool):
        self._review_dirty = bool(dirty)
        self._btn_save_review.description = 'Save review *' if dirty else 'Save review'

    def _save_review_if_dirty(self) -> bool:
        if not self._review_dirty:
            return True
        return self._save_review(force=True, silent=True)

    def _save_review(self, force: bool = False, silent: bool = False) -> bool:
        if self.db_path is None:
            return True
        state = self._state
        if state is None:
            return True
        if not force and not self._review_dirty:
            return True
        try:
            with HerschelDB(self.db_path) as db:
                db.update_psf_observation_review(
                    state['obsid'],
                    self._observation_review_values(),
                    proposal=state.get('programme'),
                )
                for name, class_flag in self._source_classification_updates():
                    db.update_psf_source_classification(
                        state['obsid'],
                        name,
                        {'classification_flag': class_flag},
                    )
            self._set_review_dirty(False)
            if not silent:
                self._set_status('Review fields saved.', '#080')
            return True
        except Exception as exc:
            self._set_status(f'Review save failed: {exc}', 'red')
            return False

    def _max_start_fit_offset(self, display_results_by_wav: dict | None = None
                              ) -> tuple[float, float, float, float, int | None, str]:
        state = self._state
        if state is None:
            return np.nan, np.nan, np.nan, np.nan, None, 'n/a'
        ref_aspp = float(state.get('aspp_list', [np.nan])[0])

        if display_results_by_wav is not None:
            aspp_by_wav = {
                int(w): float(a)
                for w, a in zip(state.get('wav_list', []), state.get('aspp_list', []))
            }
            vals = []
            for wav, rows in display_results_by_wav.items():
                if not rows:
                    continue
                row = rows[0]
                try:
                    if 'pm_x0_arcsec' in row and 'pm_y0_arcsec' in row:
                        ref_x = float(row['pm_x0_arcsec'])
                        ref_y = float(row['pm_y0_arcsec'])
                    else:
                        ref_x = float(row['x0_arcsec'])
                        ref_y = float(row['y0_arcsec'])
                    dx_as = float(row['fit_x_arcsec']) - ref_x
                    dy_as = float(row['fit_y_arcsec']) - ref_y
                    arcsec = float(np.hypot(dx_as, dy_as))
                    aspp = aspp_by_wav.get(int(wav), ref_aspp)
                    vals.append((arcsec / aspp, arcsec, dx_as, dy_as, int(wav)))
                except Exception:
                    pass
            if vals:
                max_px, max_arcsec, dx_as, dy_as, wav = max(vals, key=lambda v: v[1])
                return max_px, max_arcsec, dx_as, dy_as, wav, 'offset'

        vals = []
        for rows in state.get('results_by_wav', {}).values():
            for row in rows:
                try:
                    arcsec = float(np.hypot(row.get('xoff_arcsec'),
                                            row.get('yoff_arcsec')))
                    vals.append((arcsec / ref_aspp, arcsec, np.nan, np.nan, None))
                except Exception:
                    pass
        if not vals:
            return np.nan, np.nan, np.nan, np.nan, None, 'offset'
        max_px, max_arcsec, dx_as, dy_as, wav = max(vals, key=lambda v: v[1])
        return max_px, max_arcsec, dx_as, dy_as, wav, 'offset'

    def _update_large_offset_display(self, display_results_by_wav: dict | None = None):
        max_px, max_arcsec, dx_as, dy_as, wav, label = self._max_start_fit_offset(
            display_results_by_wav)
        if np.isfinite(max_px) and np.isfinite(max_arcsec):
            xy_text = ''
            if np.isfinite(dx_as) and np.isfinite(dy_as):
                xy_text = f', dx={dx_as:+.2f}", dy={dy_as:+.2f}"'
            text = f'max {label}: {max_arcsec:.2f}" ({max_px:.2f} px{xy_text})'
        else:
            text = f'max {label}: n/a'
        self._lbl_large_offset.value = (
            f'<span style="font-family:monospace">{text}</span>')

    @staticmethod
    def _image_with_sources_subtracted(image: np.ndarray,
                                       source_components: list[np.ndarray],
                                       subtract_indices: list[int]) -> np.ndarray:
        if not subtract_indices:
            return image
        cleaned = np.array(image, copy=True)
        for idx in subtract_indices:
            cleaned -= source_components[idx]
        return cleaned

    def _make_results_by_wav(self, fit: dict, state: dict) -> dict:
        """Rebuild results_by_wav from a fresh fit result."""
        results_by_wav: dict = {}
        wav_list    = state['wav_list']
        chisq_model_by_wav, resid_model_corr_by_wav = (
            _model_weighted_diagnostics(fit, len(wav_list)))
        aspp_list   = state['aspp_list']
        ref_aspp    = aspp_list[0]
        images      = state['images']
        coverages   = state['coverages']
        wcs_list    = [WCS(h) for h in state['wcs_headers']]
        src_px_list = state.get('source_pix_list', [None] * len(wav_list))
        center_offsets = state.get(
            'image_center_offsets_arcsec',
            [(0.0, 0.0)] * len(wav_list))
        source_components_by_wav = build_source_model_components(
            fit,
            state['psfs'],
            [img.shape for img in images],
            aspp_list,
            wav_list=wav_list,
            image_center_offsets_arcsec=center_offsets,
            model_builder=state.get(
                'model_builder',
                fit.get('model_builder', 'default')),
        )
        # Subtract every other fitted source from the image before measuring a
        # source's aperture (matches run_psf_pipeline): all non-measured sources
        # are removed, not just manually added Xn background extras.
        n_sources = len(fit.get('sources', []))

        for w, (wav, aspp, img, cov, wcs, src_px, center_offset) in enumerate(
                zip(wav_list, aspp_list, images, coverages, wcs_list, src_px_list,
                    center_offsets)):
            cxoff_as, cyoff_as = center_offset
            cov_val = (float(np.nanmean(cov[cov > 0]))
                       if np.any(cov > 0) else 0.0)
            rows = []
            for s, src in enumerate(fit['sources']):
                xs_as = src['xs_arcsec']
                ys_as = src['ys_arcsec']
                xs_crop_as = xs_as - cxoff_as
                ys_crop_as = ys_as - cyoff_as
                xs_px = xs_crop_as / aspp
                ys_px = ys_crop_as / aspp
                ra_s, dec_s = pixel_offset_to_radec(wcs, img.shape, xs_px, ys_px)
                aprad = self._aperture_radius_for_wav(int(wav))
                ap_img = self._image_with_sources_subtracted(
                    img,
                    source_components_by_wav[w],
                    [idx for idx in range(n_sources) if idx != s],
                )
                ap_s  = measure_aperture_flux(ap_img, wcs, ra_s, dec_s, aprad, wav, aspp)
                rand_e = (random_aperture_error(ap_img, cov, aspp, aprad, src_px, wav)
                          if src_px is not None else np.nan)
                # Initial position from the edited sources list (what was clicked)
                x0_anchor_as = (
                    float(self._sources[s].get('x0', 0.0))
                    if s < len(self._sources) else 0.0)
                y0_anchor_as = (
                    float(self._sources[s].get('y0', 0.0))
                    if s < len(self._sources) else 0.0)
                x0_as = x0_anchor_as - cxoff_as
                y0_as = y0_anchor_as - cyoff_as
                # Supposed position at the observation epoch (before any manual
                # psf_offset nudge): xoff/yoff are measured from here, so they
                # record the real displacement of the source, not the residual
                # wander from the nudged fit-start.  Falls back to the fit-start.
                x0_epoch_as = (
                    float(self._sources[s].get('x0_epoch', x0_anchor_as))
                    if s < len(self._sources) else x0_anchor_as)
                y0_epoch_as = (
                    float(self._sources[s].get('y0_epoch', y0_anchor_as))
                    if s < len(self._sources) else y0_anchor_as)
                rows.append({
                    'ObsId':            state['obsid'],
                    'name':             src['name'],
                    'coverage':         cov_val,
                    'wav':              float(wav),
                    'ra':               ra_s,
                    'de':               dec_s,
                    'flux_uncorrected': src['fluxes'][w],
                    'e_flux':           src['e_fluxes'][w],
                    'chisq_dof':        fit['chisq_dof'],
                    'chisq_model':      chisq_model_by_wav[w],
                    'resid_model_corr': resid_model_corr_by_wav[w],
                    'filename':         state.get('filename_by_wav', {}).get(wav, ''),
                    'xoff_arcsec':      xs_as - x0_epoch_as,
                    'yoff_arcsec':      ys_as - y0_epoch_as,
                    'x0_arcsec':        x0_as,
                    'y0_arcsec':        y0_as,
                    'fit_x_arcsec':     xs_crop_as,
                    'fit_y_arcsec':     ys_crop_as,
                    'apflux_corrected': ap_s,
                    'aprad':            aprad,
                    'rand_e_aper':      rand_e,
                })
            results_by_wav[wav] = rows
        return results_by_wav

    def _set_title(self, text: str):
        self._lbl_title.value = (
            f'<b style="font-size:14px;font-family:monospace">{text}</b>')

    def _set_status(self, text: str, color: str = '#333'):
        self._lbl_status.value = (
            f'<span style="font-family:monospace;color:{color}">{text}</span>')
