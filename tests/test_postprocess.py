"""Postprocessing and plotting checks using a small synthetic field."""
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba

from iwave import Iwave


def test_postprocess():
    """Check independent selectors, depth masking and unchanged raw data."""
    iw = Iwave(resolution=.02)
    iw.vx = np.ones((5, 5))
    iw.vy = np.zeros((5, 5))
    iw.d = np.full((5, 5), .3)
    iw.quality = np.full((5, 5), .9)
    iw.vx[1, 1] = 3.
    iw.quality[3, 3] = .5
    original = [a.copy() for a in (iw.vx, iw.vy, iw.d, iw.quality)]
    iw.status = True  # Base provides no per-vector validity information.

    iw.postprocess(median_filter_velocity=False, median_filter_quality=True)
    assert np.isnan(iw.vx_filtered[3, 3])
    assert iw.vx_filtered[1, 1] == 3.
    iw.postprocess(median_filter_velocity=True, median_filter_quality=False)
    assert np.isnan(iw.vx_filtered[1, 1])
    assert iw.vx_filtered[3, 3] == 1.
    iw.postprocess(median_filter_velocity=True, median_filter_quality=True)
    expected = np.ones((5, 5), dtype=bool)
    expected[1, 1] = expected[3, 3] = False
    assert np.array_equal(iw.valid_filtered, expected)
    for array in (iw.vx_filtered, iw.vy_filtered, iw.depth_filtered, iw.quality_filtered):
        assert np.isnan(array[~expected]).all()
    assert np.all(iw.depth_filtered[expected] == .3)
    for raw, saved in zip((iw.vx, iw.vy, iw.d, iw.quality), original):
        assert np.array_equal(raw, saved)

    # Starting again applies explicit flags without keeping earlier rejections.
    valid = np.ones((5, 5), dtype=bool)
    valid[0, 0] = False
    iw.postprocess(median_filter_velocity=False, median_filter_quality=False, valid=valid)
    assert np.isnan(iw.depth_filtered[0, 0])
    assert iw.vx_filtered[1, 1] == 3.

    # Automatic cutoff separates two clear groups but does not force a split.
    rng = np.random.default_rng(4)
    iw.vx, iw.vy = np.ones((20, 20)), np.zeros((20, 20))
    iw.d = np.full((20, 20), .3)
    iw.quality = np.r_[rng.normal(.45, .03, 100), rng.normal(.9, .03, 300)].reshape(20, 20)
    iw.postprocess(median_filter_velocity=False, median_filter_quality=False, min_quality='auto')
    assert .6 < iw.q_threshold < .8
    assert not iw.valid_filtered[:5].any() and iw.valid_filtered[5:].all()
    assert np.isnan(iw.depth_filtered[:5]).all()
    cutoff = iw.q_threshold
    iw.postprocess(median_filter_velocity=False, median_filter_quality=False,
                   min_quality='auto', q_probability=.99)
    assert iw.q_threshold > cutoff
    iw.quality = rng.normal(.85, .03, (20, 20))
    with pytest.warns(UserWarning, match='Automatic quality threshold skipped'):
        iw.postprocess(median_filter_velocity=False, median_filter_quality=False, min_quality='auto')
    assert iw.q_threshold is None and iw.valid_filtered.all()


def test_plot_velocimetry():
    """Check raw, filtered and shared-scale overlays with different colours."""
    iw = Iwave(resolution=.02)
    iw.x = iw.y = np.arange(5)
    iw.vx = np.ones((5, 5))
    iw.vy = np.zeros((5, 5))
    iw.d = np.full((5, 5), .3)
    iw.vx[2, 2] = 4.
    iw.postprocess(median_filter_velocity=True, median_filter_quality=False)
    fig, axes = plt.subplots(1, 3)
    try:
        raw = iw.plot_velocimetry(ax=axes[0])
        filtered = iw.plot_velocimetry(ax=axes[1], mode='filtered')
        raw_both, filtered_both = iw.plot_velocimetry(ax=axes[2], mode='both')
        fig.canvas.draw()
        assert raw.U[12] == 4.
        assert filtered.Umask[12] and filtered_both.Umask[12]
        assert len(axes[0].collections) == len(axes[1].collections) == 1
        assert len(axes[2].collections) == 2
        assert np.allclose(raw_both.get_facecolors()[0], to_rgba('0.7'))
        assert np.allclose(filtered_both.get_facecolors()[0], to_rgba('C0'))
        assert raw_both.scale == filtered_both.scale
    finally:
        plt.close(fig)
