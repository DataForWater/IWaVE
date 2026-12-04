"""Postprocessing and streamline overlays, without optimiser diagnostics.

Median filters iteratively reject vectors; they never replace measurements by
medians. Filtering returns independent arrays and leaves its inputs unchanged.
Streamline overlays preserve gaps and never modify the plotted velocity fields.
"""
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Optional

import numpy as np
from scipy.ndimage import median_filter as _median_filter


@dataclass
class PostprocessResult:
    """Filtered arrays and the final retained-vector mask.

    depth and quality are None if not supplied. Rejected vectors, their depth
    and their quality are NaN. valid describes retained vectors, not uncertainty
    coverage or physical accuracy. All arrays keep the original grid shape.
    """
    vx: np.ndarray
    vy: np.ndarray
    depth: Optional[np.ndarray]
    quality: Optional[np.ndarray]
    valid: np.ndarray

    @property
    def rejected(self):
        """Return True where a vector was removed or was already missing."""
        return ~self.valid


def _field(value, name, shape=None):
    array = np.ma.asarray(value)
    if array.dtype.kind not in 'iuf':
        raise TypeError(name + ' must contain real numbers.')
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError(name + ' must be a nonempty two-dimensional field.')
    if shape is not None and array.shape != shape:
        raise ValueError(name + ' must have the same shape as vx.')
    # Convert integer inputs and masked entries without changing the caller's data.
    return np.ma.array(array, dtype=float, copy=True).filled(np.nan)


def _plot_streamlines(ax, x, y, vx, vy, *, quiver_angles='uv', **options):
    """Draw masked streamlines in the same direction as the quiver arrows.

    Coordinates must describe a regular rectangular grid. Missing vectors remain
    holes: no gap filling or extrapolation is performed. This helper works on
    copies, so displaying filtered results cannot change either velocity field.
    """
    u = _field(vx, 'vx')
    v = _field(vy, 'vy', u.shape)
    x = np.ma.asarray(x, dtype=float).filled(np.nan)
    y = np.ma.asarray(y, dtype=float).filled(np.nan)
    # Accept either the usual Iwave centre vectors or rectangular meshgrids.
    if x.ndim == 2 and x.shape == u.shape and np.allclose(x, x[0:1, :]):
        x = x[0]
    if y.ndim == 2 and y.shape == u.shape and np.allclose(y, y[:, 0:1]):
        y = y[:, 0]
    for coordinate, length, name in ((x, u.shape[1], 'x'), (y, u.shape[0], 'y')):
        if (coordinate.ndim != 1 or len(coordinate) != length or length < 2
                or not np.isfinite(coordinate).all()):
            raise ValueError('Streamlines require at least two finite '+name+' coordinates matching the field.')
        spacing = np.diff(coordinate)
        if not ((np.all(spacing > 0) or np.all(spacing < 0))
                and np.allclose(spacing, spacing[0])):
            raise ValueError('Streamlines require strictly monotone, evenly spaced '+name+' coordinates.')
    if ax.get_xscale() != 'linear' or ax.get_yscale() != 'linear':
        raise ValueError('Streamlines require linear coordinate axes.')
    if not isinstance(quiver_angles, str) or quiver_angles not in ('uv', 'xy'):
        raise ValueError("Streamlines support quiver angles='uv' or 'xy', not explicit angle arrays.")
    mask = ~np.isfinite(u) | ~np.isfinite(v)
    speed = np.ma.array(np.hypot(u, v), mask=mask)
    u, v = np.ma.array(u, mask=mask), np.ma.array(v, mask=mask)
    if quiver_angles == 'uv':
        # Default quiver directions are in display coordinates. An upper-origin
        # image reverses the y axis, so streamplot needs -vy to point the same
        # way. With angles='xy', both artists already use data directions.
        if ax.xaxis_inverted():
            u = -u
        if ax.yaxis_inverted():
            v = -v
    options = dict(options)
    if isinstance(options.get('color'), str) and options['color'] == 'speed':
        options['color'] = speed
    # Matplotlib needs increasing centre coordinates. Reverse the matching data
    # rows/columns as well; this changes sample order, not the velocity signs.
    reverse_x, reverse_y = x[0] > x[-1], y[0] > y[-1]
    rows = slice(None, None, -1) if reverse_y else slice(None)
    columns = slice(None, None, -1) if reverse_x else slice(None)
    for key in ('color', 'linewidth'):
        if key in options and np.ndim(options[key]) == 2:
            options[key] = np.ma.asarray(options[key])[rows, columns]
    if reverse_x:
        x = x[::-1]
    if reverse_y:
        y = y[::-1]
    # Iwave positions are image pixels, with the same length scale on both axes.
    # Equal aspect keeps streamline tangents and default quiver directions aligned.
    ax.set_aspect('equal', adjustable='box')
    return ax.streamplot(x, y, u[rows, columns], v[rows, columns], **options)


def _threshold(value, name, nonnegative=True):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(name + ' must be a finite number.')
    if nonnegative and value < 0:
        raise ValueError(name + ' must be nonnegative.')
    return float(value)


def _size(size):
    if isinstance(size, Integral) and not isinstance(size, (bool, np.bool_)):
        size = (size, size)
    try:
        values = tuple(size)
    except TypeError as exc:
        raise ValueError('size must be a positive integer or a pair of positive integers.') from exc
    if len(values) != 2 or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 1 for n in values):
        raise ValueError('size must be a positive integer or a pair of positive integers.')
    return tuple(int(n) for n in values)


def _valid_mask(valid, shape):
    array = np.ma.asarray(valid)
    if array.shape != shape:
        raise ValueError('valid must have the same two-dimensional shape as vx.')
    if array.dtype.kind not in 'biuf':
        raise TypeError('valid must contain Boolean flags or numeric 0/1 flags.')
    values = np.ma.array(array, dtype=float, copy=True).filled(np.nan)
    finite = np.isfinite(values)
    if np.any(finite & ~np.isin(values, (-1, 0, 1))):
        raise ValueError('valid flags must be 0/1, with -1 or nonfinite/masked values allowed for unknown.')
    return finite & (values == 1)


def _apply_mask(result):
    # Keep all filtered quantities aligned with the rejected velocity vectors.
    for array in (result.vx, result.vy, result.depth, result.quality):
        if array is not None:
            array[~result.valid] = np.nan
    return result


def _median_pass(metrics, keep, size, threshold, verbose):
    if not isinstance(verbose, (bool, np.bool_)):
        raise TypeError('verbose must be Boolean.')
    size = _size(size)
    threshold = _threshold(threshold, 'threshold')
    iteration = 0
    while np.any(keep):
        bad = np.zeros(keep.shape, dtype=bool)
        for metric in metrics:
            # Match the supplied script: fill gaps temporarily with the CURRENT
            # field mean. The temporary values are never returned as observations.
            filled = np.where(keep, metric, np.mean(metric[keep]))
            local = _median_filter(filled, size=size, mode='reflect')
            bad |= keep & (np.abs(metric - local) > threshold)
        count = int(np.count_nonzero(bad))
        iteration += 1
        if verbose:
            print(f'Median iteration {iteration}: removing {count} vectors')
        if not count:
            break
        keep[bad] = False


def estimate_q_threshold(quality, probability=0.95):
    """Suggest a lower quality cutoff from two separated Gaussian populations.

    Fit two Gaussians with a shared standard deviation. This makes the fitted
    probability of membership in the higher-mean group increase with quality,
    so a single lower cutoff is meaningful. probability is the desired model
    membership at the cutoff, NOT a probability that a velocity is correct.

    Return a dictionary with threshold (or None), reason and fit diagnostics.
    Require at least 30 finite values, at least five values and 5% expected mass
    per group, BIC improvement > 10 over one Gaussian, means at least three
    shared standard deviations apart, and a visible dip between the means in
    BOTH the fitted mixture and a smoothed empirical density (Gaussian KDE).
    These are conservative heuristic guards, not a formal bimodality test:
    spatial correlation and non-Gaussian quality populations limit interpretation.
    Two valid flow regimes can also give different quality populations.
    No cutoff is suggested if the selected crossing lies outside the two means.
    Fit this before median rejection, using only otherwise eligible vectors.
    """
    from scipy.special import logsumexp
    from scipy.stats import gaussian_kde

    probability = _threshold(probability, 'probability')
    if not .5 <= probability < 1:
        raise ValueError('probability must be at least 0.5 and less than 1.')
    values = np.ma.asarray(quality, dtype=float).filled(np.nan).ravel()
    values = values[np.isfinite(values)]
    n = len(values)
    info = dict(method='shared-variance Gaussian mixture', threshold=None,
                probability=probability, n=n, reason='too few finite quality values (need 30)')
    if n < 30:
        return info
    centre, scale = float(np.mean(values)), float(np.std(values))
    if np.ptp(values) == 0 or not np.isfinite(scale) or scale <= np.finfo(float).eps * max(1., abs(centre)):
        info['reason'] = 'quality values have no usable spread'
        return info
    y = (values - centre) / scale
    best = None
    for quantiles in ((.15, .85), (.3, .7), (.05, .95)):
        means = np.quantile(y, quantiles)
        weights, variance, previous = np.array([.5, .5]), 1., -np.inf
        converged = False
        for _ in range(300):
            log_groups = np.log(weights) - .5 * (np.log(2*np.pi*variance)
                         + (y[:, None] - means)**2 / variance)
            log_density = logsumexp(log_groups, axis=1)
            likelihood = float(np.sum(log_density))
            if np.isfinite(previous) and abs(likelihood - previous) < 1e-7 * (1 + abs(likelihood)):
                converged = True
                break
            previous = likelihood
            membership = np.exp(log_groups - log_density[:, None])
            counts = membership.sum(axis=0)
            if np.min(counts) < 1e-8:
                break
            weights = counts / n
            means = (membership * y[:, None]).sum(axis=0) / counts
            variance = max(float(np.sum(membership * (y[:, None] - means)**2) / n), 1e-6)
        if converged and (best is None or likelihood > best[0]):
            best = likelihood, means.copy(), weights.copy(), variance
    if best is None:
        info['reason'] = 'mixture fit did not converge'
        return info
    likelihood, means, weights, variance = best
    order = np.argsort(means)
    means, weights = means[order], weights[order]
    sigma = np.sqrt(variance)
    separation = float((means[1] - means[0]) / sigma)
    one_likelihood = -.5*n*(np.log(2*np.pi) + np.mean(y*y))
    # One Gaussian has two free parameters; the shared-variance mixture has four.
    bic_gain = float(2*(likelihood - one_likelihood) - 2*np.log(n))
    info.update(means=(centre + scale*means).tolist(), weights=weights.tolist(),
                standard_deviation=float(scale*sigma), separation=separation,
                bic_improvement=bic_gain)
    if np.min(weights) < .05 or np.min(weights*n) < 5:
        info['reason'] = 'one fitted group is too small'
        return info
    if bic_gain <= 10 or separation < 3:
        info['reason'] = 'no convincing separation into two quality populations'
        return info
    grid = np.linspace(means[0], means[1], 257)
    density = np.sum(weights * np.exp(-.5*(grid[:, None] - means)**2 / variance), axis=1)
    valley = int(np.argmin(density))
    if valley in (0, len(grid)-1) or density[valley] > .8*min(density[0], density[-1]):
        info['reason'] = 'fitted density has no clear valley between populations'
        return info
    # A mixture can invent a second group to approximate a single skewed peak.
    # Check the observed density too, rather than trusting that fitted split.
    sample = y if n <= 4096 else np.quantile(y, np.linspace(0, 1, 4096))
    try:
        observed = gaussian_kde(sample)(grid)
    except (ValueError, np.linalg.LinAlgError):
        info['reason'] = 'observed quality density could not be estimated reliably'
        return info
    observed_valley = int(np.argmin(observed))
    if (observed_valley in (0, len(grid)-1)
            or observed[observed_valley] > .8*min(observed[0], observed[-1])):
        info['reason'] = 'observed quality density has no clear valley between populations'
        return info
    info['observed_valley'] = float(centre + scale*grid[observed_valley])
    # Shared widths give a monotone posterior and an analytic likelihood crossing.
    crossing = .5*(means[0] + means[1]) + variance/(means[1] - means[0]) * (
        np.log(probability/(1-probability)) + np.log(weights[0]/weights[1]))
    if not means[0] < crossing < means[1]:
        info['reason'] = 'requested membership threshold lies outside the separation between groups'
        return info
    info.update(threshold=float(centre + scale*crossing), reason='selected')
    return info


def filter_velocities(vx, vy, quality=None, depth=None, *, valid=None,
                      remove_invalid=True, min_quality=None, max_speed=None):
    """Copy a field and apply optional validity, quality and speed cutoffs.

    All supplied fields must have the same two-dimensional shape. Nonfinite or
    masked velocity components always reject the complete vector. A valid mask
    is optional: True/1 retains a vector, False/0 rejects it; -1, nonfinite and
    masked flags are unknown and rejected. Missing validity information is
    skipped. remove_invalid=False ignores validity flags.

    min_quality retains quality >= the cutoff and requires finite quality.
    max_speed retains hypot(vx, vy) <= the cutoff, in m/s. Both default to None.
    Missing depth or quality alone does not reject a finite velocity vector.
    No median check is performed here: call the two median functions separately.
    """
    if not isinstance(remove_invalid, (bool, np.bool_)):
        raise TypeError('remove_invalid must be Boolean.')
    x = _field(vx, 'vx')
    y = _field(vy, 'vy', x.shape)
    q = None if quality is None else _field(quality, 'quality', x.shape)
    d = None if depth is None else _field(depth, 'depth', x.shape)
    keep = np.isfinite(x) & np.isfinite(y)
    if remove_invalid and valid is not None:
        keep &= _valid_mask(valid, x.shape)
    if min_quality is not None:
        cutoff = _threshold(min_quality, 'min_quality', nonnegative=False)
        if q is None:
            raise ValueError('min_quality requires a quality field.')
        keep &= np.isfinite(q) & (q >= cutoff)
    if max_speed is not None:
        keep &= np.hypot(x, y) <= _threshold(max_speed, 'max_speed')
    return _apply_mask(PostprocessResult(x, y, d, q, keep))


def median_filter_velocity(vx, vy, quality=None, depth=None, *, size=(3, 3),
                           threshold=0.6, verbose=False):
    """Reject vectors if either component differs too far from its local median.

    threshold is an absolute component difference in m/s, not a speed difference.
    Repeat rejection until stable. Match the supplied script's current-mean gap
    filling and reflected boundaries. Equality is retained; no values are replaced
    by medians. Previously rejected vectors stay rejected if filtered arrays are
    passed in. Return PostprocessResult; never modify the supplied arrays.
    """
    result = filter_velocities(vx, vy, quality, depth)
    _median_pass((result.vx, result.vy), result.valid, size, threshold, verbose)
    return _apply_mask(result)


def median_filter_quality(vx, vy, quality, depth=None, *, size=(3, 3),
                          threshold=0.05, verbose=False):
    """Reject vectors using iterative deviations from the local quality median.

    Requires quality; nonfinite quality also rejects its vector. threshold is in
    quality units and equality is retained. Uses the same temporary mean filling
    and reflected boundaries as median_filter_velocity. Depth is masked wherever
    a vector is rejected, but no independent depth-median check is performed.
    """
    if quality is None:
        raise ValueError('median_filter_quality requires a quality field.')
    result = filter_velocities(vx, vy, quality, depth)
    result.valid &= np.isfinite(result.quality)
    _median_pass((result.quality,), result.valid, size, threshold, verbose)
    return _apply_mask(result)
