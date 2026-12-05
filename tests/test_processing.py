"""Automated tests for the traditional DIP algorithms."""
import cv2
import numpy as np
import pytest

from core import (connected_components as cc, edge_detection as edge, enhancement as enh,
                  filtering as filt, morphology as morph, preprocessing as pre, thresholding as thr)
from core.operations import OPERATIONS, STAGES, coerce_params


# ---------- preprocessing ----------
def test_grayscale_preserves_gray(phantom):
    r = pre.grayscale(phantom)
    assert np.array_equal(r.image, phantom)
    assert r.notes


def test_grayscale_identical_channels_keeps_values(phantom_rgb, phantom):
    r = pre.grayscale(phantom_rgb)
    assert r.image.ndim == 2 and np.array_equal(r.image, phantom)


def test_grayscale_colour_matches_opencv():
    rng = np.random.default_rng(1)
    color = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
    r = pre.grayscale(color)
    assert np.array_equal(r.image, cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
    avg = pre.grayscale(color, method="Average (R+G+B)/3")
    assert np.allclose(avg.image, color.astype(float).mean(2), atol=0.51)


def test_normalize_range(phantom):
    low = (phantom // 4 + 50).astype(np.uint8)
    r = pre.normalize(low, 10, 200)
    assert r.image.min() == 10 and r.image.max() == 200
    # monotonic: order of intensities preserved
    order_in = np.argsort(low.ravel(), kind="stable")
    assert np.all(np.diff(r.image.ravel()[order_in].astype(int)) >= 0)


def test_normalize_constant_image():
    r = pre.normalize(np.full((10, 10), 7, np.uint8), 0, 255)
    assert np.all(r.image == 0)


def test_resize_keep_aspect(phantom):
    img = phantom[:, :128]  # 256 x 128 (h x w)
    r = pre.resize(img, 100, 100, keep_aspect=True)
    assert r.image.shape == (100, 50)
    r2 = pre.resize(img, 100, 60, keep_aspect=False)
    assert r2.image.shape == (60, 100)


# ---------- enhancement ----------
def test_hist_eq_matches_opencv(phantom):
    r = enh.histogram_equalization(phantom)
    assert np.array_equal(r.image, cv2.equalizeHist(phantom))


def test_clahe_matches_opencv_and_params_matter(phantom):
    r = enh.clahe(phantom, 3.0, 4)
    ref = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(phantom)
    assert np.array_equal(r.image, ref)
    assert not np.array_equal(enh.clahe(phantom, 1.0, 8).image, enh.clahe(phantom, 8.0, 8).image)


def test_enhancement_converts_colour(phantom_rgb):
    assert enh.clahe(phantom_rgb).image.ndim == 2


# ---------- filtering ----------
def test_gaussian_reduces_noise(phantom):
    r = filt.gaussian(phantom, 5, 1.5)
    assert np.array_equal(r.image, cv2.GaussianBlur(phantom, (5, 5), 1.5, sigmaY=1.5))
    assert cv2.Laplacian(r.image, cv2.CV_64F).var() < cv2.Laplacian(phantom, cv2.CV_64F).var()


def test_gaussian_even_kernel_rounded(phantom):
    r = filt.gaussian(phantom, 4, 1.0)
    assert any("odd" in n for n in r.notes)


def test_median_removes_salt_pepper():
    img = np.full((50, 50), 100, np.uint8)
    rng = np.random.default_rng(0)
    idx = rng.choice(img.size, 200, replace=False)
    noisy = img.copy().ravel()
    noisy[idx[:100]] = 0
    noisy[idx[100:]] = 255
    noisy = noisy.reshape(img.shape)
    r = filt.median(noisy, 3)
    assert np.mean(r.image == 100) > 0.97


def test_bilateral_matches_opencv(phantom):
    r = filt.bilateral(phantom, 7, 50, 50)
    assert np.array_equal(r.image, cv2.bilateralFilter(phantom, 7, 50, 50))


# ---------- edges ----------
def test_sobel_directions():
    img = np.zeros((40, 40), np.uint8)
    img[:, 20:] = 255  # vertical edge
    gx = edge.sobel(img, "Horizontal (Gx)").image
    gy = edge.sobel(img, "Vertical (Gy)").image
    assert gx.max() == 255 and gy.max() == 0
    mag = edge.sobel(img, "Combined (magnitude)").image
    assert mag[:, 19:21].min() > 0


def test_canny_matches_opencv_and_swaps(phantom):
    r = edge.canny(phantom, 40, 120)
    assert np.array_equal(r.image, cv2.Canny(phantom, 40, 120))
    assert set(np.unique(r.image)) <= {0, 255}
    swapped = edge.canny(phantom, 120, 40)
    assert np.array_equal(swapped.image, r.image) and swapped.notes


# ---------- thresholding ----------
def test_binary_threshold(phantom):
    r = thr.binary_threshold(phantom, 150)
    assert np.array_equal(r.image > 0, phantom > 150)
    inv = thr.binary_threshold(phantom, 150, invert=True)
    assert np.array_equal(inv.image > 0, phantom <= 150)


def test_otsu_matches_opencv(phantom):
    r = thr.otsu_threshold(phantom)
    t, ref = cv2.threshold(phantom, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    assert r.extra["threshold"] == int(t) and np.array_equal(r.image, ref)


# ---------- morphology ----------
def _square():
    img = np.zeros((60, 60), np.uint8)
    img[20:40, 20:40] = 255
    img[5, 5] = 255  # isolated speck
    return img


def test_erosion_dilation_area():
    img = _square()
    a = np.count_nonzero(img)
    assert np.count_nonzero(morph.erosion(img, "Rectangle", 3).image) < a
    assert np.count_nonzero(morph.dilation(img, "Rectangle", 3).image) > a


def test_opening_removes_speck_closing_fills_hole():
    img = _square()
    assert morph.opening(img, "Rectangle", 3).image[5, 5] == 0
    holed = _square()
    holed[30, 30] = 0
    assert morph.closing(holed, "Rectangle", 3).image[30, 30] == 255


def test_morphology_iterations_matter():
    img = _square()
    one = np.count_nonzero(morph.erosion(img, "Rectangle", 3, 1).image)
    three = np.count_nonzero(morph.erosion(img, "Rectangle", 3, 3).image)
    assert three < one


# ---------- connected components ----------
def test_connected_components_count_and_area():
    img = np.zeros((50, 50), np.uint8)
    img[5:10, 5:10] = 255      # 25 px
    img[20:30, 20:30] = 255    # 100 px
    img[40, 40] = 255          # 1 px (filtered)
    r = cc.connected_components(img, "8-connected", min_area=5)
    comps = r.extra["components"]
    assert len(comps) == 2
    assert sorted(c["area"] for c in comps) == [25, 100]
    assert r.info["Regions removed (< min area)"] == 1


def test_connectivity_4_vs_8():
    img = np.zeros((10, 10), np.uint8)
    img[2, 2] = img[3, 3] = 255  # diagonal neighbours
    assert len(cc.connected_components(img, "8-connected", 0).extra["components"]) == 1
    assert len(cc.connected_components(img, "4-connected", 0).extra["components"]) == 2


def test_components_never_claim_tumour(phantom):
    r = cc.connected_components(phantom)
    assert any("not tumour" in n for n in r.notes)


# ---------- registry ----------
def test_every_operation_runs_with_defaults(phantom, phantom_rgb):
    for op in OPERATIONS.values():
        for img in (phantom, phantom_rgb):
            res = op.run(img, coerce_params(op, op.defaults()))
            assert res.image is not None and res.image.size > 0, op.id
            assert res.image.dtype == np.uint8, op.id


def test_operations_never_modify_input(phantom):
    ref = phantom.copy()
    phantom.flags.writeable = False
    for op in OPERATIONS.values():
        op.run(phantom, coerce_params(op, op.defaults()))
    assert np.array_equal(phantom, ref)


def test_stage_registry_complete():
    assert [s.number for s in STAGES] == list(range(1, 11))
    for s in STAGES:
        for op_id in s.operations:
            assert OPERATIONS[op_id].stage == s.id


def test_every_operation_has_education():
    from core.education import EXPLANATIONS
    for op_id in list(OPERATIONS) + ["yolo"]:
        e = EXPLANATIONS[op_id]
        assert e.definition and e.formula and e.why and e.effect and e.expected and e.parameters
