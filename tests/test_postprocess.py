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

    # Explicit tolerances are deviations from local medians, not field cutoffs.
    iw.postprocess(velocity_median_tolerance=3., quality_median_tolerance=.5)
    assert iw.valid_filtered.all()
    iw.postprocess(median_filter_velocity=False, median_filter_quality=True,
                   quality_median_tolerance=.05)
    assert np.isnan(iw.vx_filtered[3, 3])
    assert iw.vx_filtered[1, 1] == 3.
    iw.postprocess(median_filter_velocity=True, median_filter_quality=False,
                   velocity_median_tolerance=.6)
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


def test_plot_velocimetry(monkeypatch):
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
        assert not hasattr(raw, 'streamlines')  # Default plots are unchanged.
        assert filtered.Umask[12] and filtered_both.Umask[12]
        assert len(axes[0].collections) == len(axes[1].collections) == 1
        assert len(axes[2].collections) == 2
        assert np.allclose(raw_both.get_facecolors()[0], to_rgba('0.7'))
        assert np.allclose(filtered_both.get_facecolors()[0], to_rgba('C0'))
        assert raw_both.scale == filtered_both.scale
    finally:
        plt.close(fig)

    # Follow the attached animation's image convention: positive native vy points
    # up on screen, so streamplot needs -vy on an upper-origin background.
    iw.vy[:] = .5
    iw.vx[0, 0] = np.nan
    iw.postprocess(median_filter_quality=False)
    saved = [a.copy() for a in (iw.vx, iw.vy, iw.vx_filtered, iw.vy_filtered)]
    fig, axes = plt.subplots(1, 3)
    calls = []
    axes_type = type(axes[0])
    original_streamplot = axes_type.streamplot

    def record_streamplot(ax, x, y, u, v, **options):
        calls.append((np.asarray(x).copy(), np.asarray(y).copy(),
                      np.ma.asarray(u).copy(), np.ma.asarray(v).copy(), options))
        return original_streamplot(ax, x, y, u, v, **options)

    monkeypatch.setattr(axes_type, 'streamplot', record_streamplot)
    try:
        for ax, mode in zip(axes, ('raw', 'filtered', 'both')):
            ax.imshow(np.zeros((5, 5)), origin='upper')
            artists = iw.plot_velocimetry(
                ax=ax, mode=mode, streamlines=True, scale=10,
                streamline_options={'density': .5, 'color': 'speed', 'linewidth': .5},
            )
            artists = artists if isinstance(artists, tuple) else (artists,)
            for artist in artists:
                assert artist.streamlines.lines.axes is ax
        fig.canvas.draw()
        assert len(calls) == 4  # One per displayed velocity field.
        assert all(np.allclose(call[3].compressed(), -.5) for call in calls)
        assert all(np.ma.getmaskarray(call[2])[0, 0] for call in calls)
        assert not np.ma.getmaskarray(calls[0][2])[2, 2]  # Raw outlier retained.
        assert np.ma.getmaskarray(calls[1][2])[2, 2]      # Filtered outlier is a hole.
        assert calls[2][4]['color'] == '0.7'             # Raw comparison stays grey.
        assert np.allclose(calls[0][4]['color'].compressed(),
                           np.hypot(iw.vx, iw.vy)[np.isfinite(iw.vx)])
        # Explicit data-coordinate arrows and streamlines use identical signs.
        iw.plot_velocimetry(ax=axes[0], streamlines=True, angles='xy', scale=10)
        assert np.allclose(calls[-1][3].compressed(), .5)
        # Descending regular grids are reordered along with the vector samples.
        iw.x = iw.x[::-1]
        iw.plot_velocimetry(ax=axes[1], mode='filtered', streamlines=True, scale=10)
        assert np.all(np.diff(calls[-1][0]) > 0)
        assert np.allclose(calls[-1][2].filled(np.nan), iw.vx_filtered[:, ::-1], equal_nan=True)
        iw.x = np.array([0., 1., 2.3, 3., 4.])
        with pytest.raises(ValueError, match='evenly spaced'):
            iw.plot_velocimetry(ax=axes[2], streamlines=True, scale=10)
        for current, original in zip((iw.vx, iw.vy, iw.vx_filtered, iw.vy_filtered), saved):
            assert np.array_equal(current, original, equal_nan=True)
    finally:
        plt.close(fig)
