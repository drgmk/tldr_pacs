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

META_KW = ['PROPOSAL', 'INSTMODE', 'OBS_MODE', 'OBJECT', 'DATE-OBS', 'ODNUMBER',
           'WAVELNTH', 'RA', 'DEC', 'RA_NOM', 'DEC_NOM', 'PMRA', 'PMDEC',
           'POSANGLE', 'REPNUM', 'CALVERS', 'HCSS____']


def read_programs(path=PROGRAMS_FILE):
    """Return the list of proposal-ID patterns from programs.txt."""
    prog = Table.read(str(path), format='ascii.no_header')
    prog.rename_column('col1', 'prog')
    return list(prog['prog'])


def observation_ids(program):
    """Query the HSA TAP server for the observation IDs of one programme."""
    url = METADATA_URL + METADATA_QUERY + '%27' + program + '%27'
    return Table.read(url, format='votable')['observation_id']


def download_observation(obsid, output_dir=OUTPUT_DIR):
    """Download and unpack one observation; return (level, tar_base) or None."""
    for level, url in zip(DATA_URL_LEVEL, DATA_URL):
        req = f'{url}{obsid}'
        outfile = urllib.request.urlopen(req).read()
        if outfile[:10] == b'No results':
            continue
        tmp = '/tmp/tmp.tar'
        with open(tmp, 'wb') as fh:
            fh.write(outfile)
        tf = tarfile.open(tmp)
        base = tf.getnames()[0].split('/')[0]
        tf.extractall(path=output_dir)
        return level, base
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
                obsid = raw_obsid.decode()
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

                pattern = '{}{}/**/HPP*MAP*/*.fits.gz'.format(OUTPUT_DIR, base)
                for file in glob.glob(pattern, recursive=True):
                    insert_allfits(con, map_metadata(file, level))
    finally:
        con.close()


if __name__ == '__main__':
    main()
