"""Offline tests for the public manifest, security boundary, and static pages."""

import csv
import json
from pathlib import Path

import pytest

from build import build_site
from manifest import build_manifest, normalise_base_url, source_key


def write_csv(path, rows):
    columns = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


@pytest.fixture
def inputs(tmp_path):
    common = {"simbad_name": "HD 218396", "name": "HR8799-1", "program": "OT1_test",
              "wav": 70, "ra": 346.87, "de": 21.134, "final_flux": 0.54,
              "final_flux_err": 0.02, "final_flux_kind": "aperture", "classification_flag": 1,
              "cirrus_70_flag": 0, "confusion_70_flag": 1, "cirrus_flag": 0,
              "confusion_flag": 1, "large_offset_flag": 0, "n_flagged": 0}
    catalogue = write_csv(tmp_path / "catalogue.csv", [
        {**common, "obsids": "1342223848,1342223850,1342223848"},
        {**common, "wav": 160, "obsids": "1342223848,1342223850"}])
    fit = {**common, "obsid": "1342223848", "filename": "/private/raw/input.fits"}
    all_sources = write_csv(tmp_path / "all_sources.csv", [
        fit, fit, {**fit, "wav": 160}, {**fit, "obsid": "1342223850", "wav": 100},
        {**fit, "name": "HR8799-1X1", "simbad_name": "", "classification_flag": 5,
         "final_flux": -0.001}])
    aliases = write_csv(tmp_path / "aliases.csv", [
        {"tldr_pacs_name": "HD 218396", "simbad_main_id": "HD 218396", "simbad_id": alias}
        for alias in ("HR 8799", "HR 8799", 'A < B & "quoted" / α')])
    root = tmp_path / "pipeline"
    directory = root / "OT1_test" / "HR8799-1-1342223848"
    directory.mkdir(parents=True)
    (directory / "1342223848-psffit.pdf").write_bytes(b"%PDF-test")
    (directory / "1342223848-70um.fits").write_bytes(b"FITS-test")
    (directory / "1342223848-fitstate.pkl.gz").write_bytes(b"NEVER PUBLISH")
    (directory / "private.txt").write_text("NEVER PUBLISH")
    return catalogue, all_sources, aliases, root


def test_manifest_aliases_multisource_and_duplicates(inputs):
    manifest, paths = build_manifest(*inputs)
    assert manifest["schema_version"] == 1
    assert len(manifest["sources"]) == 1
    source = manifest["sources"][source_key("HD 218396")]
    assert source["obsids"] == ["1342223848", "1342223850"]
    assert source["photometry"][0]["obsids"] == ["1342223848", "1342223850"]
    assert source["aliases"].count("HR 8799") == 1
    assert "HR8799-1" in source["aliases"]
    fitted = manifest["observations"]["1342223848"]["fitted_sources"]
    assert len(fitted) == 2
    assert len(fitted[0]["measurements"]) == 2
    assert fitted[1]["measurements"][0]["final_flux"] == -0.001
    assert len(paths) == 2
    assert manifest["photometry_contract"]["calibration_uncertainty_included"] is False
    payload = json.dumps(manifest)
    assert str(inputs[3]) not in payload
    assert "/private/raw" not in payload
    assert "pkl" not in payload


def test_optional_files_and_build(inputs, tmp_path):
    output = tmp_path / "published"
    manifest = build_site(*inputs, output, previews="none", base_url="/herschel/")
    assert (output / "observations/1342223848.html").is_file()
    assert (output / "sources" / (source_key("HD 218396") + ".html")).is_file()
    assert "Not available" in (output / "observations/1342223850.html").read_text()
    assert manifest["observations"]["1342223850"]["missing_products"]
    assert json.loads((output / "manifest.json").read_text()) == manifest
    assert sorted(p.name for p in (output / "products/1342223848").iterdir()) == [
        "1342223848-70um.fits", "1342223848-psffit.pdf"]
    assert b"NEVER PUBLISH" not in (output / "collection.html").read_bytes()
    assert '<a href="/">Home</a>' in (output / "index.html").read_text()
    with pytest.raises(ValueError, match="already exists"):
        build_site(*inputs, output, previews="none")


def test_escaping_in_html_urls_and_embedded_json(inputs, tmp_path):
    alias = '</script><img src=x onerror="alert(1)"> / α'
    aliases = write_csv(inputs[2], [{"tldr_pacs_name": "HD 218396", "simbad_main_id": "HD 218396",
                                    "simbad_id": alias}])
    output = tmp_path / "published"
    manifest = build_site(inputs[0], inputs[1], aliases, inputs[3], output,
                          previews="none", base_url="https://host.example/herschel/")
    index = (output / "index.html").read_text()
    assert '<img src=x' not in index
    assert '\\u003c/script>' in index
    source = next(iter(manifest["sources"].values()))
    assert "/" not in source["key"]
    source_html = (output / source["url"]).read_text()
    assert "&lt;/script&gt;" in source_html
    assert '<link rel="canonical" href="https://host.example/herschel/sources/' in source_html
    assert "../observations/1342223848.html" in source_html


def test_external_file_symlink_rejected(inputs, tmp_path):
    outside = tmp_path / "private.pdf"
    outside.write_bytes(b"secret")
    (inputs[3] / "1342223848-fitlog.json").symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        build_manifest(*inputs)


def test_external_directory_symlink_rejected(inputs, tmp_path):
    outside = tmp_path / "private"
    outside.mkdir()
    (inputs[3] / "escape").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="escapes"):
        build_manifest(*inputs)


def test_duplicate_products_are_not_chosen_arbitrarily(inputs):
    (inputs[3] / "1342223848-psffit.pdf").write_bytes(b"different PDF")
    with pytest.raises(ValueError, match="ambiguous product"):
        build_manifest(*inputs)


def test_failed_run_logs_are_not_published(inputs):
    errors = inputs[3] / "_fitlog_errors"
    errors.mkdir()
    (errors / "1342223848-fitlog.json").write_text('{"error":"failed older run"}')
    manifest, _ = build_manifest(*inputs)
    assert "fitlog" not in manifest["observations"]["1342223848"]["files"]


def test_checksum_and_release_identity(inputs):
    one, _ = build_manifest(*inputs, generated_at="one")
    two, _ = build_manifest(*inputs, generated_at="two", base_url="/elsewhere/")
    assert one["content_digest"] == two["content_digest"]
    (inputs[3] / "1342223848-fitlog.json").write_text("{}")
    three, _ = build_manifest(*inputs)
    assert one["content_digest"] != three["content_digest"]
    assert one["catalogue_digest"] == three["catalogue_digest"]


def test_existing_png_and_generated_preview(inputs, tmp_path, monkeypatch):
    import build

    # Mock conversion, not the PDF renderer: this checks publication bookkeeping.
    monkeypatch.setattr(build.shutil, "which", lambda name: "/test/pdftoppm")
    (inputs[3] / "1342223848-full-crop-coverage.pdf").write_bytes(b"coverage PDF")
    (inputs[3] / "1342223848-random-aperture-distribution.pdf").write_bytes(b"noise PDF")
    commands = []

    def render(command, **kwargs):
        commands.append(command)
        Path(command[-1] + ".png").write_bytes(b"generated PNG")

    monkeypatch.setattr(build.subprocess, "run", render)
    output = tmp_path / "published"
    manifest = build_site(*inputs, output)
    files = manifest["observations"]["1342223848"]["files"]
    for role in ("psffit", "coverage", "noise"):
        assert files[role + "_preview"]["derived_from"] == files[role]["sha256"]
        assert (output / files[role + "_preview"]["url"]).read_bytes() == b"generated PNG"
    assert len(commands) == 3
    assert all(command[command.index("-r") + 1] == "300" for command in commands)
    assert all("-scale-to" not in command for command in commands)
    assert files["psffit_preview"]["dpi"] == 300
    page = (output / "observations/1342223848.html").read_text()
    assert page.count('<img src="../products/') == 3
    assert 'download>Download PDF</a>' in page
    collection = (output / "collection.html").read_text()
    for html in (page, collection):
        for viewer in ("<object", "<embed", "<iframe", 'type="application/pdf"'):
            assert viewer not in html
    (inputs[3] / "1342223848-psffit.png").write_bytes(b"existing PNG")
    manifest, _ = build_manifest(*inputs)
    assert manifest["observations"]["1342223848"]["files"]["psffit_preview"]["bytes"] == 12


@pytest.mark.parametrize("mode", ["none", "pdf"])
def test_download_only_mode_never_embeds_pdf_viewers(inputs, tmp_path, mode):
    output = tmp_path / "published"
    build_site(*inputs, output, previews=mode)
    page = (output / "observations/1342223848.html").read_text()
    assert 'download>Download PDF</a>' in page
    assert "<object" not in page
    assert "<embed" not in page
    assert "<iframe" not in page
    assert "<img" not in page


def test_existing_diagnostic_pngs_are_reused_without_renderer(inputs, tmp_path, monkeypatch):
    import build

    monkeypatch.setattr(build.shutil, "which", lambda name: None)
    for suffix in ("psffit", "full-crop-coverage", "random-aperture-distribution"):
        (inputs[3] / f"1342223848-{suffix}.png").write_bytes(b"existing PNG")
    output = tmp_path / "published"
    manifest = build_site(*inputs, output)
    files = manifest["observations"]["1342223848"]["files"]
    for role in ("psffit_preview", "coverage_preview", "noise_preview"):
        assert (output / files[role]["url"]).read_bytes() == b"existing PNG"
    assert (output / "observations/1342223848.html").read_text().count("<img") == 3


def test_missing_renderer_is_actionable_and_atomic(inputs, tmp_path, monkeypatch):
    import build

    monkeypatch.setattr(build.shutil, "which", lambda name: None)
    output = tmp_path / "published"
    with pytest.raises(RuntimeError, match="--previews none"):
        build_site(*inputs, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".tldr-pacs-*"))


def test_ghostscript_resolution_and_forced_regeneration(inputs, tmp_path, monkeypatch):
    import build

    monkeypatch.setattr(build.shutil, "which", lambda name: "/test/gs" if name == "gs" else None)
    (inputs[3] / "1342223848-psffit.png").write_bytes(b"old low resolution PNG")
    commands = []

    def render(command, **kwargs):
        commands.append(command)
        output = next(arg.split("=", 1)[1] for arg in command if arg.startswith("-sOutputFile="))
        Path(output).write_bytes(b"high resolution PNG")

    monkeypatch.setattr(build.subprocess, "run", render)
    output = tmp_path / "published"
    manifest = build_site(*inputs, output, preview_dpi=240, regenerate_previews=True)
    assert len(commands) == 1
    assert "-r240" in commands[0]
    assert "-dSAFER" in commands[0]
    record = manifest["observations"]["1342223848"]["files"]["psffit_preview"]
    assert record["dpi"] == 240
    assert record["renderer"] == "gs"
    assert (output / record["url"]).read_bytes() == b"high resolution PNG"


def test_one_failed_preview_does_not_block_publication(inputs, tmp_path, monkeypatch):
    import build

    monkeypatch.setattr(
        build.shutil, "which", lambda name: "/test/pdftoppm"
    )
    attempts = []

    def render(command, **kwargs):
        attempts.append(command)
        raise build.subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(build.subprocess, "run", render)
    output = tmp_path / "published"
    manifest = build_site(*inputs, output)
    observation = manifest["observations"]["1342223848"]

    assert output.is_dir()
    assert observation["preview_errors"] == [{
        "role": "psffit_preview", "reason": "renderer timeout",
    }]
    assert "psffit_preview" in observation["missing_products"]
    assert "psffit_preview" not in observation["files"]
    assert len(attempts) == 1


@pytest.mark.parametrize("dpi", [0, 71, 601, 300.5, True])
def test_invalid_preview_resolution(inputs, tmp_path, dpi):
    with pytest.raises(ValueError, match="preview DPI"):
        build_site(*inputs, tmp_path / "published", preview_dpi=dpi)


@pytest.mark.parametrize("seconds", [0, 601, 3.5, True])
def test_invalid_preview_timeout(inputs, tmp_path, seconds):
    with pytest.raises(ValueError, match="preview timeout"):
        build_site(
            *inputs, tmp_path / "published", preview_timeout=seconds
        )


def test_subset_retains_full_adopted_provenance(inputs):
    manifest, _ = build_manifest(*inputs, obsids=["1342223848", "1342223848"])
    assert list(manifest["observations"]) == ["1342223848"]
    source = next(iter(manifest["sources"].values()))
    assert source["obsids"] == ["1342223848"]
    assert source["all_obsids"] == ["1342223848", "1342223850"]
    assert source["photometry"][0]["obsids"] == source["all_obsids"]
    with pytest.raises(ValueError, match="unknown OBSIDs"):
        build_manifest(*inputs, obsids=["1"])


def test_unsafe_output_location_rejected(inputs):
    with pytest.raises(ValueError, match="separate"):
        build_site(*inputs, inputs[3] / "publication", previews="none")


def test_conflicting_fit_rows_rejected(inputs):
    with inputs[1].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[1]["final_flux"] = 999
    write_csv(inputs[1], rows)
    with pytest.raises(ValueError, match="conflicting repeated fit"):
        build_manifest(*inputs)


@pytest.mark.parametrize("url", ["javascript:alert(1)", "//other.example/", "../private/", "/x/../y/",
                                  "https://user:pass@host/", "/herschel/?x=1"])
def test_unsafe_base_urls_rejected(url):
    with pytest.raises(ValueError):
        normalise_base_url(url)


def test_local_links_resolve(inputs, tmp_path):
    from html.parser import HTMLParser
    from urllib.parse import unquote, urlsplit

    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []

        def handle_starttag(self, tag, attrs):
            self.links.extend(value for key, value in attrs if key in {"href", "src", "data"})

    output = tmp_path / "published"
    build_site(*inputs, output, previews="none")
    for page in output.rglob("*.html"):
        parser = Links()
        parser.feed(page.read_text())
        for url in parser.links:
            parts = urlsplit(url)
            if not parts.scheme and parts.path and not parts.path.startswith("/"):
                assert (page.parent / unquote(parts.path)).is_file(), (page, url)


def test_real_catalogue_hr8799():
    root = Path(__file__).resolve().parent.parent
    products = root / "products"
    pipeline = Path("/Users/grant/astro/data/herschel/herschel-archive/tldr_pacs_jsmap_annulus_dc")
    if not products.is_dir() or not pipeline.is_dir():
        pytest.skip("local catalogue/archive acceptance test")
    manifest, _ = build_manifest(products / "tldr_pacs.csv", products / "tldr_pacs_all_sources.csv",
                                 products / "tldr_pacs_simbad_ids.csv", pipeline,
                                 obsids=["1342223848", "1342223850"])
    source = manifest["sources"][source_key("HD 218396")]
    assert source["obsids"] == ["1342223848", "1342223850"]
    assert {r["wav"] for r in source["photometry"]} == {70, 100, 160}
    assert "HR 8799" in source["aliases"]
    assert len(manifest["observations"]["1342223848"]["fitted_sources"]) == 2
