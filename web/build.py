#!/usr/bin/env python
"""Generate a portable static TLDR PACS catalogue browser; see README.md."""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import quote

from manifest import build_manifest, sha256_file, update_content_digest


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LABELS = {"psffit": "PSF fit", "coverage": "Full map and crop coverage",
          "noise": "Random-aperture noise", "fitlog": "Fit log"}


def esc(value):
    return html.escape(str(value), quote=True)


def link(url, label):
    return f'<a href="{esc(url)}">{esc(label)}</a>'


def page(title, body, *, depth=0, canonical=None, base_url="", script="", data=None):
    prefix = "../" * depth
    canonical_tag = (f'<link rel="canonical" href="{esc(base_url + canonical)}">'
                     if canonical and base_url else "")
    # JSON is data, never HTML: neutralise closing script tags and HTML parser tokens.
    payload = ""
    if data is not None:
        encoded = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c").replace("&", "\\u0026")
        payload = f'<script type="application/json" id="page-data">{encoded}</script>'
    scripts = f'<script src="{prefix}browser.js" defer></script>' if script else ""
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} | TLDR PACS</title><link rel="stylesheet" href="{prefix}style.css">{canonical_tag}
</head><body data-view="{esc(script)}"><header><a class="brand" href="{prefix}index.html">TLDR PACS</a>
<nav>{link('/', 'Home')}{link(prefix + 'index.html', 'Catalogue')}{link(prefix + 'collection.html', 'Observations')}{link(prefix + 'manifest.json', 'Manifest')}</nav></header>
<main><h1>{esc(title)}</h1>{body}</main>{payload}{scripts}</body></html>'''


def display(value, fmt=None):
    if value is None:
        return "--"
    return esc(format(value, fmt) if fmt else value)


def photometry_table(rows, *, adopted=False):
    headers = (["Band (um)", "Flux (Jy)", "Error (Jy)", "Method", "RA (deg)", "Dec (deg)",
                "Class", "Cirrus", "Conf.", "Large offset", "Checks", "Contributing OBSIDs"] if adopted else
               ["Band (um)", "Flux (Jy)", "Error (Jy)", "Method", "RA (deg)", "Dec (deg)",
                "Class", "Cirrus", "Conf.", "Large offset", "Background", "Aperture (arcsec)"])
    body = []
    for r in rows:
        w = r["wav"]
        values = [w, display(r.get("final_flux"), ".6g"), display(r.get("final_flux_err"), ".4g"),
                  esc(r.get("final_flux_kind") or "--"), display(r.get("ra"), ".7f"),
                  display(r.get("de"), ".7f"), display(r.get("classification_flag"))]
        values += [display(r.get("cirrus_flag" if adopted else f"cirrus_{w}_flag")),
                   display(r.get("confusion_flag" if adopted else f"confusion_{w}_flag")),
                   display(r.get("large_offset_flag"))]
        if adopted:
            values += [display(r.get("n_flagged")), esc(", ".join(r["obsids"]))]
        else:
            values += [display(r.get("bg_var_flag")), display(r.get("aprad"), ".1f")]
        body.append("<tr>" + "".join(f"<td>{v}</td>" for v in values) + "</tr>")
    return '<div class="table-scroll"><table><thead><tr>' + "".join(
        f'<th scope="col">{h}</th>' for h in headers) + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>"


def observation_body(observation, sources, *, prefix="../"):
    obsid = observation["obsid"]
    body = (f'<p class="metadata">{esc(" | ".join(observation["programmes"]))} &middot; '
            f'{esc(", ".join(str(w) for w in observation["bands"]))} um</p>')
    body += '<p>' + link("https://archives.esac.esa.int/hsa/whsa/?obsid=" + quote(obsid, safe=""),
                        "Herschel Science Archive") + "</p><h2>Fitted sources</h2>"
    for fitted in observation["fitted_sources"]:
        source = sources.get(fitted["source_key"])
        label = esc(fitted["name"])
        if source:
            label += " &middot; " + link(prefix + source["url"], source["simbad_main_id"])
        elif fitted["simbad_name"]:
            label += " &middot; " + esc(fitted["simbad_name"])
        body += f'<section><h3>{label}</h3>{photometry_table(fitted["measurements"])}</section>'
    body += '<h2>Diagnostics</h2>'
    files = observation["files"]
    for role in ("psffit", "coverage", "noise"):
        body += f'<section class="diagnostic"><h3>{LABELS[role]}</h3>'
        preview = files.get(role + "_preview")
        pdf = files.get(role)
        if not pdf and not preview:
            body += '<p class="unavailable">Not available</p></section>'
            continue
        if pdf:
            url = prefix + pdf["url"]
            body += f'<p><a href="{esc(url)}" download>Download PDF</a></p>'
        if preview:
            image = prefix + preview["url"]
            label = f'{LABELS[role]} for OBSID {obsid}'
            body += f'<a href="{esc(image)}"><img src="{esc(image)}" alt="{esc(label)}" loading="lazy"></a>'
        body += '</section>'
    downloads = [(role, info) for role, info in files.items() if role == "fitlog" or role.startswith("fits_")]
    body += '<h2>Data products</h2><ul>' + "".join(
        '<li>' + link(prefix + info["url"], LABELS.get(role, role.replace("fits_", "FITS ") + " um")) + '</li>'
        for role, info in downloads) + '</ul>'
    if not downloads:
        body += '<p class="unavailable">Not available</p>'
    return body


def render_site(output, manifest):
    sources, observations = manifest["sources"], manifest["observations"]
    for directory in ("observations", "sources"):
        (output / directory).mkdir()
    for observation in observations.values():
        (output / observation["url"]).write_text(page(
            "OBSID " + observation["obsid"], observation_body(observation, sources), depth=1,
            canonical=observation["url"], base_url=manifest["base_url"]), encoding="utf-8")
    for source in sources.values():
        body = f'<p class="metadata">{esc(source["simbad_main_id"])}</p><h2>Adopted photometry</h2>'
        body += photometry_table(source["photometry"], adopted=True)
        body += '<h2>Observations</h2><ul>' + "".join(
            '<li>' + link('../' + observations[o]["url"], o) +
            ' &middot; ' + esc(', '.join(str(w) for w in observations[o]["bands"])) + ' um</li>'
            for o in source["obsids"]) + '</ul>'
        body += '<p>' + link('../collection.html?obsid=' + ','.join(source["obsids"]), 'All observation diagnostics') + '</p>'
        if source["obsids"] != source["all_obsids"]:
            body += '<p class="unavailable">This preview contains only a subset of the source observations.</p>'
        body += '<details><summary>Identifiers (' + str(len(source["aliases"])) + ')</summary><ul class="aliases">'
        body += ''.join('<li>' + esc(alias) + '</li>' for alias in source["aliases"]) + '</ul></details>'
        (output / source["url"]).write_text(page(
            source["simbad_name"], body, depth=1, canonical=source["url"], base_url=manifest["base_url"]), encoding="utf-8")

    search_data = {
        "sources": [{k: s[k] for k in ("simbad_name", "simbad_main_id", "aliases", "url", "obsids")}
                    for s in sources.values()],
        "observations": [{"obsid": o["obsid"], "url": o["url"], "programmes": o["programmes"],
                          "names": [s["name"] for s in o["fitted_sources"]]} for o in observations.values()],
    }
    body = (f'<p class="metadata">{len(sources):,} published sources &middot; {len(observations):,} observations</p>'
            '<form id="search-form" role="search"><label for="search">Source identifier or OBSID</label>'
            '<div class="search-row"><input id="search" name="q" type="search" autocomplete="off">'
            '<button type="submit">Search</button></div></form>'
            '<p id="result-count" role="status" aria-live="polite"></p><div id="search-results"></div>'
            '<noscript><p>Search requires JavaScript. Observation and source pages remain available directly.</p></noscript>'
            '<footer>Catalogue release <code>' + manifest["catalogue_digest"][:16] + '</code> &middot; '
            + link('manifest.json', 'Manifest') + '</footer>')
    (output / 'index.html').write_text(page('Catalogue', body, canonical="index.html",
                                          base_url=manifest["base_url"], script="search", data=search_data), encoding="utf-8")
    body = ('<form id="collection-form"><label for="obsids">OBSIDs</label><div class="search-row">'
            '<input id="obsids" name="obsid" inputmode="numeric"><button type="submit">View</button></div></form>'
            '<p id="collection-status" role="status" aria-live="polite"></p><div id="collection-results"></div>'
            '<noscript><p>Collection selection requires JavaScript. Use the canonical observation links.</p></noscript>')
    # Only the collection view needs HTML fragments; no file:// fetch or server is needed.
    fragments = {o: observation_body(v, sources, prefix="") for o, v in observations.items()}
    (output / 'collection.html').write_text(page('Observations', body, script="collection", data=fragments), encoding="utf-8")
    for name in ("style.css", "browser.js"):
        shutil.copyfile(HERE / name, output / name)


def make_previews(
    output, manifest, mode, *, dpi=300, regenerate=False, timeout=120,
):
    renderer = shutil.which("pdftoppm") or shutil.which("gs")
    if mode in {"none", "pdf"}:
        return
    for observation in manifest["observations"].values():
        files = observation["files"]
        for role in ("psffit", "coverage", "noise"):
            preview_role = role + "_preview"
            if role not in files or (preview_role in files and not regenerate):
                continue
            if not renderer:
                raise RuntimeError("High-resolution PNG previews need pdftoppm (Poppler) or gs (Ghostscript); use --previews none for download links only")
            pdf = output / files[role]["url"]
            png = pdf.with_suffix(".png")
            if Path(renderer).name == "gs":
                command = [renderer, "-dSAFER", "-dBATCH", "-dNOPAUSE", "-dFirstPage=1",
                           "-dLastPage=1", "-sDEVICE=png16m", f"-r{dpi}",
                           "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4",
                           f"-sOutputFile={png}", str(pdf)]
            else:
                command = [renderer, "-f", "1", "-singlefile", "-r", str(dpi), "-png", str(pdf), str(png.with_suffix(""))]
            try:
                subprocess.run(
                    command, check=True, capture_output=True, timeout=timeout
                )
            except subprocess.SubprocessError as error:
                png.unlink(missing_ok=True)
                observation.setdefault("preview_errors", []).append({
                    "role": preview_role,
                    "reason": (
                        "renderer timeout" if isinstance(
                            error, subprocess.TimeoutExpired
                        ) else "renderer failed"
                    ),
                })
                observation["missing_products"].append(preview_role)
                continue
            if not png.is_file():
                observation.setdefault("preview_errors", []).append({
                    "role": preview_role,
                    "reason": "renderer produced no PNG",
                })
                observation["missing_products"].append(preview_role)
                continue
            files[preview_role] = {"url": png.relative_to(output).as_posix(),
                                   "sha256": sha256_file(png), "bytes": png.stat().st_size,
                                   "derived_from": files[role]["sha256"], "dpi": dpi,
                                   "renderer": Path(renderer).name}


def build_site(catalogue, all_sources, aliases, product_root, output, *, base_url="",
               previews="auto", obsids=None, preview_dpi=300,
               regenerate_previews=False, preview_timeout=120):
    """Build atomically into a NEW directory; never reuse an old publication tree."""
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("output already exists; choose a new release directory")
    if previews not in {"auto", "none", "pdf"}:
        raise ValueError("previews must be auto or none (pdf is a legacy alias for none)")
    if isinstance(preview_dpi, bool) or not isinstance(preview_dpi, int) or not 72 <= preview_dpi <= 600:
        raise ValueError("preview DPI must be an integer between 72 and 600")
    if (isinstance(preview_timeout, bool) or
            not isinstance(preview_timeout, int) or
            not 1 <= preview_timeout <= 600):
        raise ValueError("preview timeout must be an integer from 1 to 600 seconds")
    root = Path(product_root).resolve(strict=True)
    resolved_output = output.resolve()
    if resolved_output.is_relative_to(root) or root.is_relative_to(resolved_output):
        raise ValueError("output must be separate from the pipeline-product root")
    manifest, paths = build_manifest(catalogue, all_sources, aliases, root,
                                     base_url=base_url, obsids=obsids)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tldr-pacs-", dir=output.parent) as temporary:
        staging = Path(temporary) / "site"
        staging.mkdir()
        for (obsid, role), source_path in paths.items():
            record = manifest["observations"][obsid]["files"][role]
            destination = staging / record["url"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, destination)
            if sha256_file(destination) != record["sha256"]:
                raise RuntimeError(f"product changed during publication: {obsid} {role}")
        make_previews(
            staging, manifest, previews, dpi=preview_dpi,
            regenerate=regenerate_previews, timeout=preview_timeout,
        )
        update_content_digest(manifest)
        render_site(staging, manifest)
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=True,
                                                        sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        os.rename(staging, output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, default=ROOT / "products/tldr_pacs.csv")
    parser.add_argument("--all-sources", type=Path, default=ROOT / "products/tldr_pacs_all_sources.csv")
    parser.add_argument("--aliases", type=Path, default=ROOT / "products/tldr_pacs_simbad_ids.csv")
    parser.add_argument("--product-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new publication directory (must not already exist)")
    parser.add_argument("--base-url", default="", help="public URL or mount path, e.g. https://host/herschel/ or /herschel/")
    parser.add_argument("--previews", choices=("auto", "none", "pdf"), default="auto",
                        help="convert diagnostic PDFs to PNG, or show download links only (none; legacy alias pdf)")
    parser.add_argument("--preview-dpi", type=int, default=300,
                        help="PDF rasterisation resolution, 72-600 dpi (default: 300)")
    parser.add_argument("--regenerate-previews", action="store_true",
                        help="render again from PDFs even when PNGs already exist")
    parser.add_argument(
        "--preview-timeout", type=int, default=120,
        help="maximum seconds to render one preview before retaining PDF only",
    )
    parser.add_argument("--obsids", help="comma-separated OBSIDs for a partial preview publication")
    args = parser.parse_args()
    try:
        manifest = build_site(args.catalogue, args.all_sources, args.aliases, args.product_root,
                              args.output, base_url=args.base_url, previews=args.previews,
                              obsids=args.obsids.split(",") if args.obsids is not None else None,
                              preview_dpi=args.preview_dpi,
                              regenerate_previews=args.regenerate_previews,
                              preview_timeout=args.preview_timeout)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Publication failed: {exc}\n")
    missing = sum(bool(o["missing_products"]) for o in manifest["observations"].values())
    print(f"Published {len(manifest['sources'])} sources / {len(manifest['observations'])} observations to {args.output}")
    print(f"Content SHA-256: {manifest['content_digest']}")
    print(f"Observations missing optional products: {missing}")


if __name__ == "__main__":
    main()
