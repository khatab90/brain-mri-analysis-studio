"""Brain-MRI tools and quality metrics on synthetic images with known answers."""
import numpy as np
import pytest

from core import brain as B
from core.quality import cnr, entropy, psnr, quality_info, ssim


def _head(n=200, lesion=True, shading=0.0, noise=0.0, seed=0):
    """Dark background, bright skull ring, grey brain, optional bright lesion on the left."""
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - n / 2, xx - n / 2)
    img = np.zeros((n, n), np.float64)
    img[r < 0.42 * n] = 230          # skull
    img[r < 0.37 * n] = 20           # dark CSF / bone gap
    img[r < 0.34 * n] = 110          # brain
    if lesion:
        img[np.hypot(yy - n / 2, xx - 0.35 * n) < 0.07 * n] = 190
    img *= 1.0 + shading * (xx / n - 0.5) * 2
    if noise:
        img += np.random.default_rng(seed).normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), r


def test_skull_strip_removes_ring_and_background():
    img, r = _head()
    res = B.skull_strip(img)
    m = res.extra["brain_mask"] > 0
    n = img.shape[0]
    assert m[r < 0.30 * n].mean() > 0.97          # brain kept
    assert m[(r > 0.385 * n) & (r < 0.42 * n)].mean() < 0.05   # skull removed
    assert not m[r > 0.45 * n].any()               # background removed
    assert res.image[~m].max() == 0


def test_bias_correction_reduces_shading():
    img, r = _head(lesion=False, shading=0.35)
    res = B.bias_correction(img, gamma_low=0.3)
    brain = r < 0.30 * img.shape[0]
    xs = np.mgrid[0:img.shape[0], 0:img.shape[1]][1]
    def slope(a):
        left, right = a[brain & (xs < 80)].mean(), a[brain & (xs > 120)].mean()
        return abs(right - left) / a[brain].mean()
    assert slope(res.image) < 0.5 * slope(img)


def test_window_level_manual():
    img = np.tile(np.arange(256, dtype=np.uint8), (4, 1))
    out = B.window_level(img, auto=False, level=100, width=50).image
    assert out[0, 74] == 0 and out[0, 126] == 255 and 100 < out[0, 100] < 155


def test_denoisers_reduce_noise_and_keep_edge():
    clean, _ = _head(lesion=False)
    noisy, _ = _head(lesion=False, noise=12)
    for fn in (lambda a: B.nl_means(a, 12.0), lambda a: B.anisotropic_diffusion(a, 15, 25.0)):
        out = fn(noisy).image
        assert psnr(clean, out) > psnr(clean, noisy) + 2
    assert B._noise_sigma(noisy) > 3 * B._noise_sigma(clean)


def test_region_growing_finds_lesion():
    img, _ = _head()
    n = img.shape[0]
    res = B.region_growing(img, int(0.35 * n), n // 2, 15)
    m = res.image > 0
    yy, xx = np.mgrid[0:n, 0:n]
    truth = np.hypot(yy - n / 2, xx - 0.35 * n) < 0.07 * n
    dice = 2 * (m & truth).sum() / (m.sum() + truth.sum())
    assert dice > 0.9 and "binary_mask" in res.extra


def test_kmeans_brightest_cluster_is_lesion():
    img, r = _head()
    res = B.kmeans_segmentation(img, 3, True, "Brightest cluster (mask)")
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    truth = np.hypot(yy - n / 2, xx - 0.35 * n) < 0.07 * n
    m = res.image > 0
    assert (m & truth).sum() / truth.sum() > 0.9
    assert B.kmeans_segmentation(img, 4).image.ndim == 3


def test_asymmetry_detects_one_sided_lesion():
    sym, _ = _head(lesion=False)
    asym, _ = _head(lesion=True)
    a0 = float(B.asymmetry_map(sym, output="Asymmetry map").info["Asymmetry index"].split()[0])
    a1 = float(B.asymmetry_map(asym, output="Asymmetry map").info["Asymmetry index"].split()[0])
    assert a1 > a0 + 1.0


@pytest.mark.parametrize("ftype", ["Ideal", "Butterworth", "Gaussian"])
def test_frequency_filter(ftype):
    img, _ = _head(noise=10)
    lp = B.frequency_filter(img, ftype, "Low-pass", 10.0)
    hp = B.frequency_filter(img, ftype, "High-pass", 10.0)
    e_lp = float(lp.info["Spectral energy kept"].split()[0])
    e_hp = float(hp.info["Spectral energy kept"].split()[0])
    assert e_lp > 85 and e_hp < 12 and e_lp + e_hp <= 100.5
    assert B.frequency_filter(img, ftype, show="Fourier spectrum").image.shape == img.shape


def test_masked_equalization_ignores_background():
    img, r = _head()
    out = B.masked_equalize(img, r < 0.34 * img.shape[0])
    assert out[r > 0.45 * img.shape[0]].max() == 0          # background untouched
    assert out.max() == 255


def test_quality_metrics():
    img, r = _head()
    assert psnr(img, img) == float("inf") and ssim(img, img) == pytest.approx(1.0)
    noisy, _ = _head(noise=15)
    assert ssim(img, noisy) < 0.9
    assert entropy(np.zeros((10, 10), np.uint8)) == 0.0
    n = img.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    roi = np.hypot(yy - n / 2, xx - 0.35 * n) < 0.07 * n
    brain = r < 0.34 * n
    assert cnr(noisy, roi, brain) > 2
    q = quality_info(noisy, B.nl_means(noisy, 12).image, roi)
    assert {"PSNR vs input", "SSIM vs input", "CNR (GT tumour)"} <= set(q)
    assert quality_info(img, np.zeros((5, 5), np.uint8)) == {}


def test_preset_runs_all_steps():
    img, _ = _head(noise=8)
    res = B.mri_enhancement_preset(img)
    assert [k for k in res.info] == ["Step 1", "Step 2", "Step 3", "Step 4"]
    assert res.image.shape == img.shape and res.image[0, 0] == 0
