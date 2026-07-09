"""Unit tests for psf_photometry.py.

Tests are focused on pure functions (no FITS I/O required) so they run quickly.
Integration tests (load_herschel_image, fit on real data) are in the notebook.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from psf_photometry import (
    aperture_correction,
    estimate_background,
    coverage_to_sigma,
    congrid,
    _build_models_multi_idl,
    build_source_model_components,
    fit_psf_multi,
    is_xn_source_name,
)


# ---------------------------------------------------------------------------
# aperture_correction
# ---------------------------------------------------------------------------

class TestApertureCorrection:
    # PACS values interpolate the PICC-ME-TN-033 EEF curves (data/EEF_*_20.txt,
    # "normal" column). Tests assert behaviour (monotonicity, rising toward 1,
    # interpolation between nodes) rather than pinning specific EEF magnitudes,
    # so swapping the EEF curve set does not break them.
    def test_eef_rises_toward_one(self):
        # No 40" clamp any more: the EEF keeps rising and approaches 1.
        assert aperture_correction(100, 100.0) > aperture_correction(100, 40.0)
        assert 0.9 < aperture_correction(100, 300.0) <= 1.0

    def test_monotonic_increasing(self):
        for w in (70, 100, 160):
            r = np.linspace(2.0, 60.0, 40)
            v = np.array([aperture_correction(w, ri) for ri in r])
            assert np.all(np.diff(v) >= -1e-9)

    def test_interpolation_between_nodes(self):
        v = aperture_correction(100, 4.5)
        assert aperture_correction(100, 4.0) < v < aperture_correction(100, 5.0)

    def test_spire_250_standard_aperture(self):
        v = aperture_correction(250, 22.0)
        assert np.isclose(v, 1.0 / 1.28, rtol=1e-5)

    def test_spire_250_nonstandard_returns_1(self):
        assert aperture_correction(250, 30.0) == 1.0

    def test_unknown_wavelength_raises(self):
        with pytest.raises(ValueError):
            aperture_correction(42, 5.0)


# ---------------------------------------------------------------------------
# estimate_background
# ---------------------------------------------------------------------------

class TestEstimateBackground:
    def test_pure_noise(self):
        rng = np.random.default_rng(0)
        image = rng.normal(0, 1.0, (50, 50))
        rms, med = estimate_background(image)
        assert 0.8 < rms < 1.2
        assert abs(med) < 0.3

    def test_with_bright_source_masked(self):
        rng = np.random.default_rng(1)
        image = rng.normal(0, 1.0, (50, 50))
        image[20:30, 20:30] += 100.0   # bright source
        mask = np.ones((50, 50), dtype=bool)
        mask[18:32, 18:32] = False     # exclude source region
        rms, med = estimate_background(image, mask)
        assert rms < 2.0

    def test_mask_none_uses_all(self):
        image = np.zeros((10, 10))
        rms, med = estimate_background(image)
        assert rms == 0.0
        assert med == 0.0


# ---------------------------------------------------------------------------
# coverage_to_sigma
# ---------------------------------------------------------------------------

class TestCoverageToSigma:
    def test_uniform_coverage(self):
        ny, nx = 33, 33
        image = np.random.default_rng(2).normal(0, 0.01, (ny, nx))
        coverage = np.ones((ny, nx)) * 10.0
        source_pix = (16.0, 16.0)
        sigma = coverage_to_sigma(image, coverage, source_pix, aspp=1.6)
        assert sigma.shape == (ny, nx)
        # All sigmas should be equal (uniform coverage → uniform noise)
        interior = sigma[5:-5, 5:-5]
        assert np.ptp(interior) < 0.01 * np.mean(interior)

    def test_zero_coverage_excluded(self):
        ny, nx = 33, 33
        image = np.random.default_rng(3).normal(0, 0.01, (ny, nx))
        coverage = np.ones((ny, nx)) * 10.0
        coverage[:5, :] = 0.0
        sigma = coverage_to_sigma(image, coverage, (16.0, 16.0), aspp=1.6)
        # Low-coverage pixels should have large sigma (excluded from fit)
        assert np.all(sigma[:5, :] > 1e6)

    def test_higher_coverage_lower_sigma(self):
        ny, nx = 33, 33
        image = np.random.default_rng(4).normal(0, 0.01, (ny, nx))
        coverage = np.ones((ny, nx)) * 5.0
        coverage[10:20, 10:20] = 20.0  # higher coverage region
        sigma = coverage_to_sigma(image, coverage, (15.0, 15.0), aspp=1.6)
        # Higher coverage pixels should have lower sigma
        assert np.mean(sigma[10:20, 10:20]) < np.mean(sigma[0:5, 0:5])


# ---------------------------------------------------------------------------
# congrid
# ---------------------------------------------------------------------------

class TestCongrid:
    def test_upsample_shape(self):
        a = np.ones((5, 5))
        b = congrid(a, (10, 10))
        assert b.shape == (10, 10)

    def test_downsample_shape(self):
        a = np.ones((10, 10))
        b = congrid(a, (5, 5))
        assert b.shape == (5, 5)

    def test_identity(self):
        a = np.eye(5)
        b = congrid(a, (5, 5))
        assert np.allclose(a, b, atol=1e-10)

    def test_constant_preserved(self):
        a = np.full((4, 4), 3.0)
        b = congrid(a, (8, 8))
        assert np.allclose(b, 3.0, atol=1e-10)


# ---------------------------------------------------------------------------
# fit_psf_multi (single- and multi-source)
# ---------------------------------------------------------------------------

class TestFitPSF:
    def _gaussian_psf(self, size=33, sigma=2.5):
        """Create a normalised 2D Gaussian PSF for testing."""
        ny = nx = size
        y, x = np.mgrid[0:ny, 0:nx]
        cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
        g = np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))
        return g / g.sum()

    def test_build_models_multi_single_source(self):
        # Single-source, single-wavelength model: p = [flux, xs, ys].
        size = 33
        psf = self._gaussian_psf(size)
        model = _build_models_multi_idl(
            np.array([0.1, 0.0, 0.0]), [psf], [(size, size)], [1.0],
            n_wav=1, n_src=1,
            fixed_offsets_arcsec=[(0.0, 0.0)], dbltie=[False],
            image_center_offsets_arcsec=[(0.0, 0.0)],
        )[0]
        # Model flux should sum to approximately the input flux (0.1).
        assert 0.09 < model.sum() < 0.11

    def test_fit_multi_single_source_recovers_flux(self):
        # fit_psf_multi is used for every fit, including single sources, so the
        # single-source path is covered here (fit_psf was removed as unused).
        size = 33
        psf = self._gaussian_psf(size)
        true_flux = 0.05   # Jy
        true_xs, true_ys = 0.3, -0.2   # sub-pixel offset
        image = _build_models_multi_idl(
            np.array([true_flux, true_xs, true_ys]), [psf], [(size, size)], [1.0],
            n_wav=1, n_src=1,
            fixed_offsets_arcsec=[(0.0, 0.0)], dbltie=[False],
            image_center_offsets_arcsec=[(0.0, 0.0)],
        )[0]
        rng = np.random.default_rng(5)
        noise_level = true_flux * 0.01
        image += rng.normal(0, noise_level, image.shape)
        error = np.full(image.shape, noise_level)

        result = fit_psf_multi(
            images=[image], errors=[error], psfs=[psf], aspp_list=[1.0],
            sources=[{'name': 'star', 'x0': 0.0, 'y0': 0.0}],
            pos_limit_arcsec=3.0, wav_list=[100],
        )
        fitted = result['sources'][0]
        # A symmetric Gaussian PSF gives limited sub-pixel centroiding leverage;
        # real PACS PSF (with Airy rings) achieves better position accuracy.
        assert np.isclose(fitted['fluxes'][0], true_flux, rtol=0.1)
        assert np.isclose(fitted['ys_arcsec'], true_ys, atol=0.2)

    def test_fit_multi_chisq_near_one(self):
        size = 33
        psf = self._gaussian_psf(size)
        true_flux = 0.05
        image = _build_models_multi_idl(
            np.array([true_flux, 0.0, 0.0]), [psf], [(size, size)], [1.0],
            n_wav=1, n_src=1,
            fixed_offsets_arcsec=[(0.0, 0.0)], dbltie=[False],
            image_center_offsets_arcsec=[(0.0, 0.0)],
        )[0]
        rng = np.random.default_rng(6)
        sigma = true_flux * 0.02
        image += rng.normal(0, sigma, image.shape)
        error = np.full(image.shape, sigma)

        result = fit_psf_multi(
            images=[image], errors=[error], psfs=[psf], aspp_list=[1.0],
            sources=[{'name': 'star', 'x0': 0.0, 'y0': 0.0}],
            pos_limit_arcsec=2.0, wav_list=[100],
        )
        # chi-sq/dof should be close to 1 for well-specified noise
        assert 0.5 < result['chisq_dof'] < 3.0

    def test_fit_multi_two_sources_dbltie_nonzero_primary_start(self):
        size = 33
        psf = self._gaussian_psf(size)
        flux_0, flux_1 = 0.05, 0.02
        xs_0, ys_0 = 1.0, -2.0
        dx, dy = 5.0, 1.5
        crop_center_offset = (0.4, -0.3)

        image = _build_models_multi_idl(
            np.array([flux_0, flux_1, xs_0, ys_0], dtype=float),
            [psf], [(size, size)], [1.0],
            n_wav=1, n_src=2,
            fixed_offsets_arcsec=[(0.0, 0.0), (dx, dy)],
            dbltie=[False, True],
            image_center_offsets_arcsec=[crop_center_offset],
        )[0]
        error = np.full(image.shape, flux_0 * 0.01)

        result = fit_psf_multi(
            images=[image], errors=[error], psfs=[psf], aspp_list=[1.0],
            sources=[
                {'name': 'A', 'x0': xs_0, 'y0': ys_0, 'dbltie': False},
                {'name': 'B', 'x0': xs_0 + dx, 'y0': ys_0 + dy, 'dbltie': True},
            ],
            pos_limit_arcsec=2.0,
            wav_list=[100],
            image_center_offsets_arcsec=[crop_center_offset],
        )

        s = result['sources']
        assert np.isclose(s[0]['fluxes'][0], flux_0, rtol=0.05)
        assert np.isclose(s[1]['fluxes'][0], flux_1, rtol=0.1)
        assert np.isclose(s[1]['xs_arcsec'], s[0]['xs_arcsec'] + dx, atol=0.2)
        assert np.isclose(s[1]['ys_arcsec'], s[0]['ys_arcsec'] + dy, atol=0.2)


class TestSourceComponents:
    def _gaussian_psf(self, size=33, sigma=2.5):
        y, x = np.mgrid[0:size, 0:size]
        cy = cx = (size - 1) / 2.0
        g = np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))
        return g / g.sum()

    def test_xn_source_name_matching_is_strict(self):
        assert is_xn_source_name('HD10939X1')
        assert is_xn_source_name('STRINGX2')
        # Multi-digit suffixes (X10+) must be recognised, including when the
        # base name itself ends in a digit (HD numbers).
        assert is_xn_source_name('STRINGX12')
        assert is_xn_source_name('HD10939X10')
        assert not is_xn_source_name('HD10939')
        assert not is_xn_source_name('HD10939X')
        assert not is_xn_source_name('X1')          # bare suffix, no base name
        assert not is_xn_source_name('HD10939x1')   # lowercase x
        assert not is_xn_source_name('HD10939X1A')  # trailing non-digit

    @pytest.mark.parametrize('builder_name, builder_func', [
        ('default', _build_models_multi_idl),
    ])
    def test_source_components_sum_to_multi_model(self, builder_name, builder_func):
        size = 33
        psf = self._gaussian_psf(size)
        flux_0, flux_1 = 0.05, 0.02
        xs_0, ys_0 = 1.0, -2.0
        xs_1, ys_1 = 5.0, 1.5
        crop_center_offset = (0.4, -0.3)
        p = np.array([flux_0, flux_1, xs_0, ys_0, xs_1, ys_1], dtype=float)

        model = builder_func(
            p,
            [psf], [(size, size)], [1.0],
            n_wav=1, n_src=2,
            fixed_offsets_arcsec=[(0.0, 0.0), (xs_1 - xs_0, ys_1 - ys_0)],
            dbltie=[False, False],
            image_center_offsets_arcsec=[crop_center_offset],
        )[0]
        fit = {
            'model_builder': builder_name,
            'sources': [
                {'name': 'HD10939', 'fluxes': [flux_0], 'xs_arcsec': xs_0, 'ys_arcsec': ys_0},
                {'name': 'HD10939X1', 'fluxes': [flux_1], 'xs_arcsec': xs_1, 'ys_arcsec': ys_1},
            ],
        }

        components = build_source_model_components(
            fit,
            [psf],
            [(size, size)],
            [1.0],
            wav_list=[100],
            image_center_offsets_arcsec=[crop_center_offset],
            model_builder=builder_name,
        )
        assert len(components) == 1
        assert len(components[0]) == 2
        assert np.allclose(components[0][0] + components[0][1], model)
