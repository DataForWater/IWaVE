"""Joint local uncertainty for velocity, resolution, depth and profile alpha.

This is propagation of an assumed averaged-power noise model, not a guarantee
of physical accuracy or protection against another solution. In particular,
strongly interchangeable parameters must not receive invented narrow bounds.
"""
import numpy as np
from scipy.stats import norm

PHYSICAL_NAMES = ('vy', 'vx', 'depth', 'resolution', 'alpha')


class ParameterUncertainty:
    """Field-shaped interval endpoints, validity flags and detailed calculations."""
    def __init__(self, shape):
        for name in PHYSICAL_NAMES:
            setattr(self, name+'_bounds', np.full((*shape, 2), np.nan))
        self.parameter_valid = {name: np.zeros(shape, bool) for name in PHYSICAL_NAMES}
        self.valid = np.zeros(shape, bool)
        self.ambiguous_solution = np.full(shape, None, object)
        self.details = np.full(shape, None, object)

    def store(self, index, record):
        self.details[index] = record
        self.valid[index] = record['valid']
        for name, endpoints in record['accepted_intervals'].items():
            if endpoints is not None:
                getattr(self, name+'_bounds')[index] = endpoints
                self.parameter_valid[name][index] = True


def averaging_count(context, options):
    """Allow overlap between time segments to reduce the independent-average count."""
    supplied = options.get('n_effective', context.get('n_effective'))
    if supplied is not None:
        if not np.isfinite(supplied) or supplied <= 0:
            raise ValueError('n_effective must be positive.')
        return float(supplied)
    n = context['n_averages']
    length = context['time_size']
    hop = length-context['time_overlap']
    lag = np.arange(1, n, dtype=float)
    correlation = np.maximum(0., 1-lag*hop/length)**2
    return float(n/(1+2*np.sum((1-lag/n)*correlation)))


def local_uncertainty(problem, x, context, success, options, local_boundary=False):
    """Propagate full pre-threshold bin-power noise through the fitted joint loss.

    x contains image velocities, log-resolution/log-depth when free, and alpha.
    The entire covariance is transformed back to physical outputs, including
    velocity--resolution covariance. Frequency-slice normalisation derivatives
    include unselected bins. The data-selected fitting mask is held fixed.
    """
    record = dict(valid=False, accepted_intervals={n: None for n in PHYSICAL_NAMES},
                  reason=None, parameter_order=list(problem.names),
                  physical_order=list(PHYSICAL_NAMES))
    if not success or local_boundary:
        record['reason'] = 'fit did not converge or reached its refinement boundary'
        return record
    confidence = float(options.get('confidence', .95))
    step_factor = float(options.get('step', 1e-4))
    estimator = options.get('variance_estimator', 'plugin')
    if not 0 < confidence < 1 or not np.isfinite(step_factor) or step_factor <= 0:
        raise ValueError('Use 0 < confidence < 1 and a positive uncertainty step.')
    if estimator not in ('plugin', 'gamma_corrected'):
        raise ValueError("variance_estimator must be 'plugin' or 'gamma_corrected'.")
    k = averaging_count(context, options)
    x = np.asarray(x, float)
    steps = step_factor*np.maximum(1., np.abs(x))
    lower, upper = np.array(problem.bounds).T
    if np.any(x-steps <= lower) or np.any(x+steps >= upper):
        record['reason'] = 'estimate lies at or too close to a parameter bound'
        return record
    physical = problem.decode(x)
    if max(abs(physical['vx']), abs(physical['vy'])) >= problem.smax*(1-1e-5):
        record['reason'] = 'estimate lies at the physical velocity bound'
        return record
    p = len(x)
    hessian = np.empty((p, p))
    template = problem.template(x)
    derivatives = np.empty((p, *template.shape))
    centre = problem.loss(x, penalty=0.)
    for i in range(p):
        di = np.zeros(p); di[i] = steps[i]
        plus, minus = problem.template(x+di), problem.template(x-di)
        derivatives[i] = (plus-minus)/(2*steps[i])
        hessian[i, i] = (problem.loss(x+di, 0.)-2*centre+problem.loss(x-di, 0.))/steps[i]**2
        for j in range(i):
            dj = np.zeros(p); dj[j] = steps[j]
            value = (problem.loss(x+di+dj, 0.)-problem.loss(x+di-dj, 0.)
                     -problem.loss(x-di+dj, 0.)+problem.loss(x-di-dj, 0.))/(4*steps[i]*steps[j])
            hessian[i, j] = hessian[j, i] = value
    if not np.all(np.isfinite(hessian)) or np.any(np.diag(hessian) <= 0):
        record['reason'] = 'joint loss has non-positive or undefined curvature'
        return record
    scales = np.sqrt(np.diag(hessian))
    correlation_hessian = hessian/np.outer(scales, scales)
    eigenvalues = np.linalg.eigvalsh(correlation_hessian)
    record['scaled_curvature_eigenvalues'] = eigenvalues.tolist()
    if eigenvalues[0] <= 1e-8*eigenvalues[-1]:
        record['reason'] = 'joint parameters are locally unresolved or strongly interchangeable'
        return record
    full = np.asarray(context['normalized_spectrum'])
    mask = np.asarray(context['mask'], bool)
    data = problem.data
    overlap = np.sum(data*template)
    derivative_overlap = np.sum(derivatives*data, axis=(1, 2, 3))
    # Derivative of the parameter gradient with respect to a retained, normalised
    # power. The model-sum term does not depend on measured power and drops out.
    influence = mask*(template[None]*derivative_overlap[:, None, None, None]/overlap**2
                      -derivatives/overlap)
    # Normalising each frequency slice couples ALL spatial bins in that slice,
    # including bins removed later by the fixed fitting mask.
    influence -= np.mean(influence*full, axis=(-2, -1), keepdims=True)
    variance = full**2/(k if estimator == 'plugin' else k+1)
    score_covariance = (influence*variance).reshape(p, -1) @ influence.reshape(p, -1).T
    inverse = np.linalg.inv(hessian)
    covariance = inverse @ score_covariance @ inverse.T
    covariance = .5*(covariance+covariance.T)
    if not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) < 0):
        record['reason'] = 'propagated covariance is invalid'
        return record
    # Transform image velocity into m/s, retaining its dependence on resolution.
    jacobian = np.zeros((5, p))
    for row, name in enumerate(('vy', 'vx')):
        jacobian[row, problem.names.index('image_'+name)] = physical['resolution']*problem.fps
        if 'log_resolution' in problem.names:
            jacobian[row, problem.names.index('log_resolution')] = physical[name]
    for row, name in ((2, 'depth'), (3, 'resolution')):
        if 'log_'+name in problem.names:
            jacobian[row, problem.names.index('log_'+name)] = physical[name]
    if 'alpha' in problem.names:
        jacobian[4, problem.names.index('alpha')] = 1.
    physical_covariance = jacobian @ covariance @ jacobian.T
    z = norm.ppf((1+confidence)/2)
    for row, name in enumerate(PHYSICAL_NAMES):
        coordinate = 'image_'+name if name in ('vy', 'vx') else 'alpha' if name == 'alpha' else 'log_'+name
        if coordinate not in problem.names:
            continue
        if name in ('depth', 'resolution'):
            i = problem.names.index(coordinate)
            endpoints = physical[name]*np.exp(z*np.sqrt(covariance[i, i])*np.array([-1, 1]))
        else:
            endpoints = physical[name] + z*np.sqrt(physical_covariance[row, row])*np.array([-1, 1])
        limits = problem.physical_bounds[name]
        if np.all(np.isfinite(endpoints)) and endpoints[0] >= limits[0] and endpoints[1] <= limits[1]:
            record['accepted_intervals'][name] = endpoints.tolist()
    free = [n for n in PHYSICAL_NAMES if n in ('vy', 'vx') or problem.free[n]]
    record.update(valid=all(record['accepted_intervals'][n] is not None for n in free),
                  covariance=covariance.tolist(), physical_covariance=physical_covariance.tolist(),
                  hessian=hessian.tolist(), n_effective=k, confidence=confidence,
                  variance_estimator=estimator,
                  reason='accepted' if all(record['accepted_intervals'][n] is not None for n in free)
                  else 'one or more intervals extend outside the physical search bounds')
    return record
