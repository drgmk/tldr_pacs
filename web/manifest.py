"""Build the version-1 public catalogue/product manifest without database access."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit


SCHEMA_VERSION = 1
PRODUCT_PATTERN = re.compile(
    r"(?P<obsid>[0-9]+)-(?P<suffix>psffit\.(?:pdf|png)|"
    r"full-crop-coverage\.(?:pdf|png)|random-aperture-distribution\.(?:pdf|png)|"
    r"fitlog\.json|(?:70|100|160)um\.fits)\Z"
)
PRODUCT_ROLES = {
    "psffit.pdf": "psffit", "psffit.png": "psffit_preview",
    "full-crop-coverage.pdf": "coverage",
    "full-crop-coverage.png": "coverage_preview",
    "random-aperture-distribution.pdf": "noise",
    "random-aperture-distribution.png": "noise_preview", "fitlog.json": "fitlog",
    **{f"{w}um.fits": f"fits_{w}" for w in (70, 100, 160)},
}
TEXT_FIELDS = {
    "simbad_name", "name", "program", "last_checked", "final_flux_kind",
}
INT_FIELDS = {
    "classification_flag", "n_obs", "cirrus_flag", "confusion_flag",
    "large_offset_flag", "n_flagged", "bg_var_flag",
    *(f"{kind}_{w}_flag" for kind in ("cirrus", "confusion") for w in (70, 100, 160)),
}
FLOAT_FIELDS = {
    "wav", "ra", "de", "aprad", "final_flux", "final_flux_err", "coverage",
    "psf_flux", "e_flux", "apflux_corrected", "rand_e_aper", "psf_aper_factor",
    "chisq_dof", "chisq_model", "resid_model_corr", "xoff_arcsec", "yoff_arcsec",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def content_digest(value):
    payload = json.dumps(value, ensure_ascii=True, sort_keys=True,
                         separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalise_base_url(value):
    """A public URL prefix, never a filesystem path or executable URL scheme."""
    if not value:
        return ""
    parts = urlsplit(value)
    if (parts.query or parts.fragment or parts.username or parts.password
            or "\\" in value or any(ord(c) < 32 for c in value)):
        raise ValueError("base URL must not contain query, fragment or credentials")
    if parts.scheme:
        if parts.scheme not in {"https", "http"} or not parts.netloc:
            raise ValueError("base URL must use http or https")
    elif parts.netloc or not value.startswith("/"):
        raise ValueError("base URL must be an absolute http(s) URL or /path/")
    if any(p in {".", ".."} for p in parts.path.split("/")):
        raise ValueError("base URL must not contain relative path components")
    return value.rstrip("/") + "/"


def obsid_text(value):
    value = str(value).strip()
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"invalid OBSID: {value!r}")
    return str(int(value))


def source_key(simbad_name):
    return hashlib.sha256(simbad_name.encode("utf-8")).hexdigest()[:24]


def read_csv(path, required):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{Path(path).name}: missing columns {sorted(missing)}")
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f"{Path(path).name}: malformed CSV row")
    return rows


def typed_row(row):
    result = {}
    for key in TEXT_FIELDS | INT_FIELDS | FLOAT_FIELDS:
        if key not in row:
            continue
        value = row[key].strip() if row[key] is not None else ""
        if not value or value.upper() == "NULL":
            result[key] = None
        elif key in TEXT_FIELDS:
            result[key] = value
        else:
            number = float(value)
            if not math.isfinite(number):
                result[key] = None
            elif key in INT_FIELDS:
                if not number.is_integer():
                    raise ValueError(f"non-integral {key}: {value}")
                result[key] = int(number)
            else:
                result[key] = number
    wav = result.get("wav")
    if wav not in (70, 100, 160):
        raise ValueError(f"unsupported or missing PACS band: {wav}")
    result["wav"] = int(wav)
    return result


def confined_file(path, root):
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError(f"product escapes configured root: {path.name}")
    if not resolved.is_file():
        raise ValueError(f"product is not a regular file: {path.name}")
    return resolved


def index_products(product_root, observations):
    """Scan once; accept exact basenames only. Never unpickle or follow directories."""
    root = Path(product_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("product root must be a directory")
    paths = {}
    for directory, dirs, files in os.walk(root, followlinks=False):
        for dirname in dirs:
            path = Path(directory) / dirname
            if path.is_symlink() and not path.resolve().is_relative_to(root):
                raise ValueError(f"directory symlink escapes configured root: {dirname}")
        # Failed-run logs are not the diagnostic logs accompanying a successful fit.
        dirs[:] = sorted(d for d in dirs if d != "_fitlog_errors")
        for filename in sorted(files):
            match = PRODUCT_PATTERN.fullmatch(filename)
            if not match or match["obsid"] not in observations:
                continue
            obsid, suffix = match["obsid"], match["suffix"]
            if suffix.endswith("um.fits") and int(suffix[:-7]) not in observations[obsid]["bands"]:
                continue
            path = confined_file(Path(directory) / filename, root)
            role = PRODUCT_ROLES[suffix]
            key = (obsid, role)
            if key in paths:
                raise ValueError(f"ambiguous product for OBSID {obsid}: {suffix}")
            paths[key] = path
            observations[obsid]["files"][role] = {
                "url": f"products/{obsid}/{filename}",
                "sha256": sha256_file(path), "bytes": path.stat().st_size,
            }
    return paths


def build_manifest(catalogue, all_sources, aliases, product_root, *, base_url="",
                   obsids=None, generated_at=None):
    """Return (manifest, private file-copy map). No absolute input paths are published."""
    required = {"simbad_name", "name", "program", "wav", "ra", "de",
                "final_flux", "final_flux_err", "final_flux_kind", "classification_flag"}
    merged = read_csv(catalogue, required | {"obsids"})
    full = read_csv(all_sources, required | {"obsid"})
    alias_rows = read_csv(aliases, {"tldr_pacs_name", "simbad_main_id", "simbad_id"})
    observations, sources = {}, {}
    seen = {}
    for raw in full:
        obsid = obsid_text(raw["obsid"])
        row = typed_row(raw)
        if not row["name"]:
            raise ValueError(f"missing fitted-source name for OBSID {obsid}")
        key = (obsid, row["name"], row["wav"])
        if key in seen:
            if seen[key] != row:
                raise ValueError(f"conflicting repeated fit row: {key}")
            continue
        seen[key] = row
        observation = observations.setdefault(obsid, {
            "obsid": obsid, "url": f"observations/{obsid}.html", "programmes": [],
            "bands": [], "fitted_sources": {}, "files": {},
        })
        if row["program"] and row["program"] not in observation["programmes"]:
            observation["programmes"].append(row["program"])
        if row["wav"] not in observation["bands"]:
            observation["bands"].append(row["wav"])
        source = observation["fitted_sources"].setdefault(row["name"], {
            "name": row["name"], "simbad_name": row["simbad_name"], "measurements": [],
        })
        if source["simbad_name"] != row["simbad_name"]:
            raise ValueError(f"inconsistent source identifier: {obsid} {row['name']}")
        source["measurements"].append(row)

    for raw in merged:
        row = typed_row(raw)
        sid = row["simbad_name"]
        if not sid:
            raise ValueError("published catalogue row has no SIMBAD name")
        row["obsids"] = sorted({obsid_text(v) for v in raw["obsids"].split(",")})
        missing = set(row["obsids"]) - observations.keys()
        if missing:
            raise ValueError(f"{sid}: catalogue references absent observations {sorted(missing)}")
        source = sources.setdefault(sid, {
            "key": source_key(sid), "simbad_name": sid, "simbad_main_id": sid,
            "aliases": {sid}, "obsids": set(), "photometry": [],
            "url": f"sources/{source_key(sid)}.html",
        })
        if any(r["wav"] == row["wav"] for r in source["photometry"]):
            raise ValueError(f"repeated published source/band: {sid} {row['wav']}")
        source["obsids"].update(row["obsids"])
        source["aliases"].update((row.get("name") or "").split("|"))
        source["photometry"].append(row)

    main_ids = {}
    for raw in alias_rows:
        sid = raw["tldr_pacs_name"].strip()
        if sid not in sources:
            continue
        main_id = raw["simbad_main_id"].strip()
        if main_id:
            if sid in main_ids and main_ids[sid] != main_id:
                raise ValueError(f"conflicting SIMBAD main identifiers for {sid}")
            main_ids[sid] = main_id
            sources[sid]["simbad_main_id"] = main_id
            sources[sid]["aliases"].add(main_id)
        sources[sid]["aliases"].add(raw["simbad_id"].strip())

    for obsid, observation in observations.items():
        observation["bands"].sort()
        observation["programmes"].sort()
        observation["fitted_sources"] = sorted(observation["fitted_sources"].values(),
                                               key=lambda s: s["name"])
        for fitted in observation["fitted_sources"]:
            fitted["measurements"].sort(key=lambda r: r["wav"])
            source = sources.get(fitted["simbad_name"])
            fitted["source_key"] = source["key"] if source else None
            if source:
                source["obsids"].add(obsid)

    selected = {obsid_text(v) for v in obsids} if obsids is not None else set(observations)
    if selected - observations.keys():
        raise ValueError(f"unknown OBSIDs: {sorted(selected - observations.keys())}")
    observations = {k: observations[k] for k in sorted(selected)}
    public_sources = {}
    for sid, source in sorted(sources.items()):
        if not source["obsids"] & selected:
            continue
        source["all_obsids"] = sorted(source["obsids"])
        source["obsids"] = sorted(source["obsids"] & selected)
        source["aliases"] = sorted(source["aliases"] - {""})
        source["photometry"].sort(key=lambda r: r["wav"])
        if source["key"] in public_sources:
            raise ValueError("source key collision")
        public_sources[source["key"]] = source

    paths = index_products(product_root, observations)
    for observation in observations.values():
        observation["missing_products"] = [role for role in ("psffit", "coverage", "noise", "fitlog")
                                            if role not in observation["files"]]
        observation["missing_products"].extend(
            f"fits_{w}" for w in observation["bands"] if f"fits_{w}" not in observation["files"])
    inputs = {key: {"sha256": sha256_file(path), "bytes": Path(path).stat().st_size}
              for key, path in (("catalogue", catalogue), ("all_sources", all_sources),
                                ("aliases", aliases))}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "base_url": normalise_base_url(base_url), "inputs": inputs,
        "catalogue_digest": content_digest(inputs),
        "scope": "all" if obsids is None else "subset",
        "units": {"flux": "Jy", "position": "deg", "wavelength": "um", "aprad": "arcsec"},
        "photometry_contract": {
            "colour_corrected": False, "psf_aperture_corrected": True,
            "calibration_uncertainty_included": False,
            "uncertainty": "Per-fit estimator error; merged errors also include weighted repeat scatter. "
                           "PACS absolute calibration uncertainty must be supplied separately.",
        },
        "flag_definitions": {
            "classification_flag": {"1": "debris disk", "2": "protoplanetary/CTTS disk",
                                    "3": "photosphere", "4": "not debris-disk science",
                                    "5": "background/confusion", "6": "large-scale cross-match programme"},
            "cirrus_flag": "0 clean; 1 caution; 2 seriously affected. Merged rows retain the maximum level.",
            "confusion_flag": "0 clean; 1 caution; 2 seriously affected. Merged rows retain the maximum level.",
            "large_offset_flag": "Observation-level displacement warning; not an automatic rejection.",
            "n_flagged": "Count of contributing rows failing exporter consistency checks; not a rejection mask.",
        },
        "routes": {"observation": "observations/{obsid}.html",
                   "source": "sources/{source_key}.html", "collection": "collection.html?obsid={comma_separated_obsids}"},
        "sources": public_sources, "observations": observations,
    }
    update_content_digest(manifest)
    return manifest, paths


def update_content_digest(manifest):
    """Exclude build time/deployment address; include published file checksums and scope."""
    manifest["content_digest"] = content_digest({
        k: v for k, v in manifest.items() if k not in {"generated_at", "base_url", "content_digest"}
    })
