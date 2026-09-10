#!/usr/bin/env python
"""Stage 0 — programme selection and data acquisition from the Herschel Science Archive.

This is the first step of the pipeline: it turns a hand-curated list of Herschel
proposal IDs (``programs.txt``) into downloaded PACS scan maps plus a row of
per-map metadata.

For each programme it queries the HSA TAP server for the PacsPhoto scan-map
observation IDs, downloads the Level 2.5 (preferred) or Level 2 products from the
HSA AIO product server, unpacks them, and records the primary-header metadata
(plus the source-position coverage) into the ``AllFits`` table.

Note on the database: this populates the ``AllFits`` table directly in the
SQLite science database (``databases/herscheldb.sqlite``), the same file the rest
of the port reads. The historical MySQL backend (formerly dumped and converted
via ``convert_to_sqlite.py``) is no longer used for acquisition. The table is
created if it does not exist, and ``no`` (the INTEGER PRIMARY KEY) auto-assigns,
so repeated runs append incrementally. The acquisition itself is unchanged from
the original IDL-era workflow.
"""

import glob
import os
import tarfile
import time
import urllib.parse
import urllib.request
import warnings
import sqlite3
from pathlib import Path

from astropy.io import fits
from astropy.table import Table
from astropy import wcs

from config import DB_PATH, DATA_ROOT

warnings.filterwarnings('ignore', category=UserWarning, append=True)

HERE = Path(__file__).resolve().parent
PROGRAMS_FILE = HERE.parent / 'data' / 'programs.txt'
# Trailing separator: OUTPUT_DIR is string-concatenated with the obsid below.
OUTPUT_DIR = f'{DATA_ROOT}/'

# AllFits table layout (matches the SQLite science DB). Column names are the
# lowercased header keywords; ``no`` is the auto-assigning INTEGER PRIMARY KEY.
ALLFITS_SCHEMA = """
CREATE TABLE IF NOT EXISTS "AllFits" (
  "no" INTEGER NOT NULL,
  "file" TEXT DEFAULT NULL,
  "proposal" TEXT DEFAULT NULL,
  "level" REAL DEFAULT NULL,
  "obsid" TEXT DEFAULT NULL,
  "wavelnth" INTEGER DEFAULT NULL,
  "instmode" TEXT DEFAULT NULL,
  "obs_mode" TEXT DEFAULT NULL,
  "repnum" INTEGER DEFAULT NULL,
  "coverage" REAL DEFAULT NULL,
  "object" TEXT DEFAULT NULL,
  "date-obs" TEXT DEFAULT NULL,
  "odnumber" INTEGER DEFAULT NULL,
  "ra" REAL DEFAULT NULL,
  "dec" REAL DEFAULT NULL,
  "ra_nom" REAL DEFAULT NULL,
  "dec_nom" REAL DEFAULT NULL,
  "pmra" REAL DEFAULT NULL,
  "pmdec" REAL DEFAULT NULL,
  "posangle" REAL DEFAULT NULL,
  "path" TEXT DEFAULT NULL,
  "hcss____" TEXT DEFAULT NULL,
  "calvers" TEXT DEFAULT NULL,
  PRIMARY KEY ("no")
)
"""

# HSA TAP server (the AIO metadata endpoint is unreliable, so query TAP for the
# observation IDs of PacsPhoto scan maps belonging to a proposal).
METADATA_URL = ('http://archives.esac.esa.int/hsa/whsa-tap-server/tap/sync?'
                'REQUEST=doQuery&LANG=ADQL&FORMAT=votable&QUERY=')
METADATA_QUERY = (
    'SELECT observation_id from hsa.v_active_observation '
    'LEFT OUTER JOIN hsa.metadata_expert_panels ON '
    'hsa.v_active_observation.observation_oid=hsa.metadata_expert_panels.observation_oid '
    'WHERE hsa.v_active_observation.instrument_oid=1 '
    "AND naif_id='' "
    "AND metadata_expert_panels.obs_mode like '%Scan map%' "
    "AND (hsa.v_active_observation.status != 'FAILED' OR hsa.v_active_observation.status IS NULL ) "
    'AND proposal_id LIKE '
).replace('%', '%25').replace(' ', '+').replace("'", '%27').replace('(', '%28').replace(')', '%29')

# AIO product server, by processing level (try 2.5 first, then 2).
DATA_URL_LEVEL = [2.5, 2]
DATA_URL = (
    'http://archives.esac.esa.int/hsa/aio/jsp/product.jsp?'
    'PROTOCOL=HTTP&PRODUCT_LEVEL=Level2_5&OBSERVATION_ID=',
    'http://archives.esac.esa.int/hsa/aio/jsp/product.jsp?'
    'PROTOCOL=HTTP&PRODUCT_LEVEL=Level2&OBSERVATION_ID=',
)
PRODUCT_METADATA_URL = (
    'http://archives.esac.esa.int/hsa/aio/jsp/metadata.jsp?'
)
PRODUCT_METADATA_RETRIES = 5
PRODUCT_DOWNLOAD_RETRIES = 5

META_KW = ['PROPOSAL', 'INSTMODE', 'OBS_MODE', 'OBJECT', 'DATE-OBS', 'ODNUMBER',
           'WAVELNTH', 'RA', 'DEC', 'RA_NOM', 'DEC_NOM', 'PMRA', 'PMDEC',
           'POSANGLE', 'REPNUM', 'CALVERS', 'HCSS____']


def read_programs(path=PROGRAMS_FILE):
    """Return the list of proposal-ID patterns from programs.txt."""
    programs = []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.split('#', 1)[0].strip()
            if line:
                programs.append(line)
    return programs


def _obsid_text(raw_obsid):
    """Normalize HSA observation_id values returned as bytes or str."""
    if isinstance(raw_obsid, bytes):
        return raw_obsid.decode('utf-8').strip()
    return str(raw_obsid).strip()


def observation_ids(program):
    """Query the HSA TAP server for the observation IDs of one programme."""
    url = METADATA_URL + METADATA_QUERY + '%27' + program + '%27'
    return Table.read(url, format='votable')['observation_id']


def _map_file_pattern(base_dir):
    """Glob pattern for PACS HPDP/SPG map products beneath one extract root."""
    return os.path.join(base_dir, '**', 'HPP*MAP*', '*.fits.gz')


def _map_files(base_dir):
    """Return extracted map-product paths, including broken symlinks."""
    return glob.glob(_map_file_pattern(base_dir), recursive=True)


def _read_product_metadata(filename):
    """Return AIO product metadata for one exact HCSS filename."""
    params = {
        'RESOURCE_CLASS': 'PRODUCT',
        'HCSS_FILE_NAME': filename,
        'RETURN_TYPE': 'VOTABLE',
        'PAGE_SIZE': '10',
    }
    url = PRODUCT_METADATA_URL + urllib.parse.urlencode(params)
    return Table.read(url, format='votable')


def _download_product_by_reference(reference, destination):
    """Download one product Reference URL to destination and validate as FITS."""
    tmp = f'{destination}.download'
    if os.path.exists(tmp) or os.path.islink(tmp):
        os.unlink(tmp)

    with urllib.request.urlopen(reference, timeout=180) as response:
        data = response.read()
    if not data or data[:10] == b'No results':
        raise OSError(f'empty product response for {reference}')

    with open(tmp, 'wb') as fh:
        fh.write(data)
    try:
        with fits.open(tmp):
            pass
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise

    if os.path.lexists(destination):
        os.unlink(destination)
    os.replace(tmp, destination)


def _materialize_map_symlink(path):
    """Replace one broken HSA map symlink with the real FITS.gz product."""
    filename = os.path.basename(path)
    last_error = None
    for attempt in range(PRODUCT_METADATA_RETRIES):
        try:
            meta = _read_product_metadata(filename)
            if len(meta) != 1:
                raise RuntimeError(
                    f'expected one metadata row for {filename}, got {len(meta)}')
            reference = str(meta[0]['Reference'])
            break
        except Exception as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 20))
    else:
        raise RuntimeError(f'failed metadata lookup for {filename}') from last_error

    for attempt in range(PRODUCT_DOWNLOAD_RETRIES):
        try:
            _download_product_by_reference(reference, path)
            return
        except Exception as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f'failed product download for {filename}') from last_error


def _ensure_usable_map_files(base_dir):
    """Materialize broken HSA map symlinks and report whether maps are usable."""
    maps = _map_files(base_dir)
    for path in maps:
        if os.path.islink(path) and not os.path.exists(path):
            print(f'Resolving HSA symlink {os.path.basename(path)}', flush=True)
            _materialize_map_symlink(path)
    return [path for path in _map_files(base_dir) if os.path.isfile(path)]


def download_observation(obsid, output_dir=OUTPUT_DIR):
    """Download and unpack one observation; return (level, tar_base) or None."""
    for level, url in zip(DATA_URL_LEVEL, DATA_URL):
        req = f'{url}{obsid}'
        outfile = urllib.request.urlopen(req).read()
        if not outfile or outfile[:10] == b'No results':
            continue
        tmp = '/tmp/tmp.tar'
        with open(tmp, 'wb') as fh:
            fh.write(outfile)
        try:
            with tarfile.open(tmp) as tf:
                base = tf.getnames()[0].split('/')[0]
                tf.extractall(path=output_dir)
        except tarfile.TarError as exc:
            print(f'Failed to unpack level {level} data for ObsID {obsid}: {exc}')
            continue
        base_dir = os.path.join(output_dir, base)
        try:
            if _ensure_usable_map_files(base_dir):
                return level, base
        except Exception as exc:
            print(f'Failed to materialize level {level} maps for ObsID {obsid}: {exc}')
            continue
        print(f'No usable level {level} map FITS for ObsID {obsid}')
    return None


def map_metadata(file, level):
    """Build the AllFits metadata row for one downloaded HPP*MAP* FITS file."""
    head = fits.open(file)[0]
    kw_dict = {}
    for kw in META_KW:
        try:
            kw_dict[kw] = head.header[kw]
        except KeyError:
            kw_dict[kw] = 0

    # Level-specific ObsID handling: Level 2.5 maps combine two ObsIDs.
    if level == 2.5:
        kw_dict['OBSID'] = f"{head.header['OBSID001']},{head.header['OBSID002']}"
    elif level == 2:
        kw_dict['OBSID'] = f"{head.header['OBS_ID']}"
    else:
        raise ValueError(f'level not 2.5 or 2: {level}')

    # source-position coverage from the coverage extension
    covh = fits.getheader(file, extname='coverage')
    cov = fits.getdata(file, extname='coverage')
    w = wcs.WCS(covh)
    x, y = w.wcs_world2pix(kw_dict['RA'], kw_dict['DEC'], 1)
    kw_dict['COVERAGE'] = cov[int(y), int(x)]

    kw_dict['FILE'] = os.path.basename(file)
    kw_dict['PATH'] = os.path.dirname(file) + '/'
    kw_dict['LEVEL'] = level
    return kw_dict


def insert_allfits(con, kw_dict):
    """Insert one metadata row into AllFits (``no`` auto-assigns)."""
    cols = list(kw_dict.keys())
    quoted = ','.join(f'"{c}"' for c in cols)
    placeholders = ','.join('?' for _ in cols)
    con.execute(f'INSERT INTO "AllFits" ({quoted}) VALUES ({placeholders})',
                [kw_dict[c] for c in cols])
    con.commit()


def main():
    programs = read_programs()
    con = sqlite3.connect(DB_PATH)
    con.execute(ALLFITS_SCHEMA)
    con.commit()
    try:
        for program in programs:
            for raw_obsid in observation_ids(program):
                obsid = _obsid_text(raw_obsid)
                cur = con.execute(
                    'SELECT COUNT(*) FROM "AllFits" WHERE obsid LIKE ?',
                    (f'%{obsid}%',))
                if cur.fetchone()[0] > 0:
                    continue
                print(f'Getting {obsid}')

                result = download_observation(obsid)
                if result is None:
                    print(f'Failed {obsid}')
                    continue
                level, base = result
                print(f'Got level {level} data for ObsID {obsid}')

                base_dir = os.path.join(OUTPUT_DIR, base)
                for file in _ensure_usable_map_files(base_dir):
                    insert_allfits(con, map_metadata(file, level))
    finally:
        con.close()


if __name__ == '__main__':
    main()
