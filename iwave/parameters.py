"""Optional joint parameter reconstruction, separate from the legacy fit path.

The measured spectrum stays in FFT-bin coordinates. Trial resolution converts
those coordinates inside the forward model only. All editions share this model,
DE stages, result layout and uncertainty calculation; only the FFT provider and
availability of the Hough initialiser differ.
"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
import warnings
import numpy as np
from scipy.optimize import differential_evolution, minimize

from iwave import dispersion
from .parameter_spectra import ParameterSpectrumArray, axes_for
from .parameter_uncertainty import ParameterUncertainty, local_uncertainty


class EquifinalityWarning(UserWarning):
    """Several optional parameters may explain nearly the same measured spectrum."""


class ExponentialPlaceholderWarning(UserWarning):
    """The selected exponential equation has not yet been supplied."""


def is_parameter_request(owner, estimate_resolution, estimate_depth, estimate_alpha,
                         profile_shape, parameter_options):
    """Leave untouched calls on the original fitting path, including its defaults."""
    for flag, name in ((estimate_resolution, 'estimate_resolution'), (estimate_alpha, 'estimate_alpha')):
        if not isinstance(flag, (bool, np.bool_)):
            raise TypeError(name+' must be Boolean.')
    if estimate_depth is not None and not isinstance(estimate_depth, (bool, np.bool_)):
        raise TypeError('estimate_depth must be Boolean or None.')
    return (estimate_resolution or estimate_depth is not None or estimate_alpha
            or profile_shape != 'linear' or parameter_options is not None
            or isinstance(getattr(owner, '_spectrum', None), ParameterSpectrumArray))


def _limits(values, name, positive=False):
    values = np.asarray(values, float)
    if values.shape != (2,) or not np.all(np.isfinite(values)) or values[0] > values[1]:
        raise ValueError(name+' must be a finite ordered (lower, upper) pair.')
    if positive and values[0] <= 0:
        raise ValueError(name+' must be positive.')
    return tuple(values)


class ParameterProblem:
    """One fixed measured spectrum and its active optimisation coordinates.

    Image velocities are pixels/frame. Optimising them alongside log-resolution
    follows the directly observed advection, rather than forcing changes in
    physical velocity to be independent of changes in the image scale.
    """
    def __init__(self, data, axes, config, free=None, fixed=None):
        self.data, self.axes, self.config = np.asarray(data, float), axes, config
        self.fps, self.smax = config['fps'], config['smax']
        self.free = dict(config['free'] if free is None else free)
        self.fixed = dict(config['fixed'] if fixed is None else fixed)
        self.physical_bounds = config['bounds']
        smallest = config['bounds']['resolution'][0] if self.free['resolution'] else self.fixed['resolution']
        maximum = self.smax/(smallest*self.fps)
        self.names = ['image_vy', 'image_vx']
        self.bounds = [(-maximum, maximum), (-maximum, maximum)]
        for name in ('resolution', 'depth', 'alpha'):
            if self.free[name]:
                self.names.append(name if name == 'alpha' else 'log_'+name)
                pair = self.physical_bounds[name]
                self.bounds.append(pair if name == 'alpha' else tuple(np.log(pair)))
        self.geometry = np.ones(self.data.shape, bool)
        self.geometry[0] = False
        self.geometry[:, len(axes[1])//2, len(axes[2])//2] = False

    def encode(self, values):
        velocity_scale = values['resolution']*self.fps
        out = [values['vy']/velocity_scale, values['vx']/velocity_scale]
        for name in ('resolution', 'depth', 'alpha'):
            if self.free[name]:
                out.append(values[name] if name == 'alpha' else np.log(values[name]))
        return np.asarray(out)

    def decode(self, x):
        values = dict(self.fixed)
        for i, name in enumerate(self.names[2:], 2):
            values[name[4:] if name.startswith('log_') else name] = float(
                np.exp(x[i]) if name.startswith('log_') else x[i])
        values['vy'] = float(x[0]*values['resolution']*self.fps)
        values['vx'] = float(x[1]*values['resolution']*self.fps)
        return values

    def template(self, x):
        values = self.decode(x)
        omega, qy, qx = self.axes
        # This is the only conversion from pixels to metres in the forward fit.
        # Frequencies and Gaussian width are converted to radians/frame together.
        waves, carried = dispersion.dispersion(
            qy/values['resolution'], qx/values['resolution'],
            (values['vy'], values['vx']), values['depth'], values['alpha'],
            profile_shape=self.config['profile_shape'])
        model = np.zeros(self.data.shape)
        width = self.config['gauss_width']/self.fps
        for enabled, branch in ((self.config['waves'], waves), (self.config['turbulence'], carried)):
            if enabled:
                difference = omega[:, None, None] - branch/self.fps
                model += np.exp(-(difference/width)**2)
        return np.where(self.geometry, model, 0.)

    def loss(self, x, penalty=0.):
        values = self.decode(x)
        if max(abs(values['vy']), abs(values['vx'])) > self.smax*(1+1e-12):
            return 1e100
        model = self.template(x)
        overlap = np.sum(model*self.data)
        if overlap <= 0 or np.sum(model) <= 0 or np.sum(self.data) <= 0:
            return 1e100
        # The logarithm has the same unpenalised optimum as inverse overlap,
        # but is more stable over spectra with widely differing amplitudes.
        score = np.log(np.sum(model)) + np.log(np.sum(self.data)) - np.log(overlap)
        if penalty:
            score += np.log1p(2*penalty*np.linalg.norm(x[:2]))
        return float(score)


def _crop(data, axes, factor):
    """Trim low-wavenumber bins without inventing a new effective pixel size."""
    iy = np.flatnonzero(np.abs(axes[1]) <= np.pi/factor+1e-12)
    ix = np.flatnonzero(np.abs(axes[2]) <= np.pi/factor+1e-12)
    if min(len(iy), len(ix)) < 3:
        raise ValueError('DE crop has fewer than three bins; use a smaller pass_downsampling factor.')
    return data[:, iy[:, None], ix], (axes[0], axes[1][iy], axes[2][ix])


def _simplex(problem, x, options):
    """Build inward-pointing trial steps when a start lies on a search limit."""
    out = np.tile(x, (len(x)+1, 1))
    for i, name in enumerate(problem.names):
        step = options.get('parameter_step', .08)
        if name.startswith('image_'):
            step = (options.get('velocity_step', .01)/(problem.fixed['resolution']*problem.fps)
                    *options.get('initial_step_factor',2.))
        elif name == 'log_depth':
            step = options.get('log_depth_step',.1)
        lower, upper = problem.bounds[i]
        change = min(step, .2*(upper-lower))
        out[i+1, i] += change if x[i]+change <= upper else -change
    return out


def fit_window(data, context, axes, config):
    """Fit one spectrum; this top-level function is also safe for spawn workers."""
    if not np.any(data):
        return dict(values={n: np.nan for n in ('vy','vx','depth','resolution','alpha')},
                    success=False, message='Spectrum has no retained power', cost=np.nan,
                    quality=np.nan, stages=[], uncertainty=None)
    stages, local_boundary = [], False
    values = dict(config['fixed'], vy=0., vx=0.)
    if config['method'] == 'DE':
        factors = config['passes']
        for number, factor in enumerate(factors):
            final = number == len(factors)-1
            free = dict(config['free'])
            if not final:
                free['depth'] = free['alpha'] = False
            selected, coordinates = _crop(data, axes, factor)
            problem = ParameterProblem(selected, coordinates, config, free, values)
            opts = dict(config['de'])
            # The initial speed penalty is retained. Only the final pass of a
            # multi-pass fit removes it, matching the established DE workflow.
            penalty = 0. if final and len(factors)>1 else config['penalty']
            x0 = np.clip(problem.encode(values), *np.array(problem.bounds).T)
            result = differential_evolution(problem.loss, problem.bounds,
                                            args=(penalty,), x0=x0, **opts)
            values = problem.decode(result.x)
            stages.append(dict(stage='DE', factor=int(factor), parameters=list(problem.names),
                               penalty=penalty, success=bool(result.success),
                               message=str(result.message), values=dict(values), nfev=int(result.nfev)))
        success, message = bool(result.success), str(result.message)
        # Uncertainty always uses the complete final fitting support, not the
        # cropped first pass or its penalty. Final-pass coordinates are full bins.
        problem = ParameterProblem(data, axes, config, fixed=values)
        x = problem.encode(values)
    else:
        from .parameter_hough import hough_candidates
        starts, hough_record = hough_candidates(data, axes, config)
        stages.append(hough_record)
        if not starts:
            return dict(values={n: np.nan for n in ('vy','vx','depth','resolution','alpha')},
                        success=False, message='Hough stage found no usable joint starts',
                        cost=np.nan, quality=np.nan, stages=stages, uncertainty=None)
        problem = ParameterProblem(data, axes, config)
        options = config['hnm']
        main = problem.encode(starts[0])[:2]
        image_step = options.get('velocity_step', .01)/(config['fixed']['resolution']*config['fps'])
        radius = max(options.get('relative_radius', .5)*np.linalg.norm(main),
                     options.get('min_radius')/(config['fixed']['resolution']*config['fps'])
                     if options.get('min_radius') is not None else 2*image_step)
        def objective(trial):
            if np.linalg.norm(trial[:2]-main) > radius:
                return 1e100
            return problem.loss(trial)
        best = None
        for start in starts:
            initial = problem.encode(start)
            if np.linalg.norm(initial[:2]-main) > radius:
                continue
            fitted = minimize(objective, initial, method='Nelder-Mead', bounds=problem.bounds,
                              options=dict(maxfev=options.get('maxfev', 1600),
                                           xatol=options.get('xatol', 1e-5),
                                           fatol=options.get('fatol', 1e-8),
                                           initial_simplex=_simplex(problem, initial, options)))
            stages.append(dict(stage='NM', parameters=list(problem.names), success=bool(fitted.success),
                               message=str(fitted.message), values=problem.decode(fitted.x),
                               score=float(fitted.fun), nfev=int(fitted.nfev)))
            # Prefer converged fits, then the common full-spectrum score.
            if best is None or (not fitted.success, fitted.fun) < (not best.success, best.fun):
                best = fitted
        if best is None:
            raise RuntimeError('No Hough start lies inside its own refinement region.')
        x, values = best.x, problem.decode(best.x)
        local_boundary = np.linalg.norm(x[:2]-main) >= radius*(1-1e-4)
        success = bool(best.success) and not local_boundary
        message = 'Refinement reached its image-velocity trust boundary' if local_boundary else str(best.message)
    score = problem.loss(x, 0.)
    if not np.isfinite(score) or score >= 1e50:
        success, message = False, 'No finite in-bounds spectral match was found'
    template = problem.template(x)
    ideal = np.sum(template)**2/np.sum(template*template) if np.any(template) else np.nan
    # Retain the package's quality definition; it is not an inverse score or a
    # success probability. The legacy HNM cost stores the squared inverse score.
    quality = 1-.2*(score-np.log(ideal))/np.log(10) if np.isfinite(ideal) else np.nan
    uncertainty = None
    if config['uncertainty'] is not None:
        if config['method'] == 'DE' and len(config['passes']) == 1 and config['penalty'] > 0:
            uncertainty = dict(valid=False, reason='final fit retains a speed penalty',
                               accepted_intervals={n:None for n in ('vy','vx','depth','resolution','alpha')})
        else:
            uncertainty = local_uncertainty(problem, x, context, success, config['uncertainty'], local_boundary)
    return dict(values=values, success=success, message=message,
                cost=float(np.exp(min(score*(2 if config['method']=='HNM' else 1), 700))),
                quality=float(quality),
                stages=stages, uncertainty=uncertainty)


def _configuration(owner, *, alpha, depth, estimate_resolution, estimate_depth,
                   estimate_alpha, resolution_bounds, alpha_bounds, dmin, dmax,
                   profile_shape, method, de_options, hnm_options, pass_downsampling,
                   penalty_weight, gauss_width, calculate_spectral_uncertainty,
                   spectral_uncertainty_options, parameter_options, legacy):
    """Validate one public request in the parent, before FFTs or workers start."""
    for flag, name in ((estimate_resolution, 'estimate_resolution'), (estimate_alpha, 'estimate_alpha'),
                       (calculate_spectral_uncertainty, 'calculate_spectral_uncertainty')):
        if not isinstance(flag, (bool, np.bool_)):
            raise TypeError(name+' must be Boolean.')
    if estimate_depth is not None and not isinstance(estimate_depth, (bool, np.bool_)):
        raise TypeError('estimate_depth must be Boolean or None.')
    if profile_shape not in ('linear', 'exponential'):
        raise ValueError("profile_shape must be 'linear' or 'exponential'.")
    method = method.upper()
    if method not in ('DE', 'HNM'):
        raise ValueError("method must be 'DE' or 'HNM'.")
    if method == 'HNM':
        import importlib.util
        if importlib.util.find_spec('iwave.parameter_hough') is None:
            raise ValueError('The base edition supports DE only; use the HNM edition for method=HNM.')
    for value, name in ((owner.resolution, 'nominal resolution'), (owner.fps, 'fps'), (owner.smax, 'smax')):
        if value is None or not np.isfinite(value) or value <= 0:
            raise ValueError(name+' must be positive and finite.')
    bounds = dict(resolution=_limits(resolution_bounds if resolution_bounds is not None
                                    else (.5*owner.resolution, 2*owner.resolution), 'resolution_bounds', True),
                  depth=_limits((dmin,dmax), 'depth bounds', True),
                  alpha=_limits(alpha_bounds, 'alpha_bounds'),
                  vx=(-owner.smax,owner.smax), vy=(-owner.smax,owner.smax))
    free = dict(resolution=bool(estimate_resolution), depth=depth == 0 if estimate_depth is None else bool(estimate_depth),
                alpha=bool(estimate_alpha))
    for name in free:
        free[name] = free[name] and bounds[name][0] < bounds[name][1]
    if estimate_depth is False and depth <= 0:
        raise ValueError('Supply positive depth when estimate_depth=False.')
    fixed = dict(resolution=float(owner.resolution),
                 depth=float(depth) if depth > 0 else float(np.sqrt(dmin*dmax)), alpha=float(alpha))
    for name in free:
        if not np.isfinite(fixed[name]) or (name != 'alpha' and fixed[name] <= 0):
            raise ValueError(name+' must have a finite usable reference value.')
        if free[name]:
            fixed[name] = float(np.clip(fixed[name], *bounds[name]))
        else:
            if bounds[name][0] == bounds[name][1]:
                fixed[name] = bounds[name][0]
            bounds[name] = (fixed[name], fixed[name])
    requested = [name for name in free if free[name]]
    if len(requested) > 1:
        warnings.warn('Simultaneous reconstruction of '+', '.join(requested)+
                      ' can have large errors because of equifinality.', EquifinalityWarning, stacklevel=3)
    if profile_shape == 'exponential':
        warnings.warn('Exponential is a placeholder using the LINEAR dispersion equation; '
                      'do not interpret alpha as a calibrated exponential-profile parameter.',
                      ExponentialPlaceholderWarning, stacklevel=3)
    options = dict(parameter_options or {})
    unknown = set(options)-{'workers'}
    if unknown:
        raise ValueError('Unknown parameter_options: '+', '.join(sorted(unknown)))
    de_input = dict(de_options or {})
    unknown = set(de_input)-{'scipy_options','pass_downsampling','penalty_weight','gauss_width'}
    if unknown:
        raise ValueError('Unknown de_options: '+', '.join(sorted(unknown)))
    if de_options is not None and legacy:
        raise ValueError('Use de_options or legacy SciPy keyword arguments, not both.')
    de = dict(popsize=8, maxiter=2000, tol=1e-7, atol=1e-10, polish=True, workers=1)
    de.update(de_input.get('scipy_options', legacy))
    if de.get('workers', 1) != 1 or de.get('vectorized', False):
        raise ValueError('Use scalar DE workers=1; parameter_options[workers] controls parallel windows.')
    passes = de_input.get('pass_downsampling', pass_downsampling if pass_downsampling is not None else [2,1])
    if (not isinstance(passes, (list,tuple)) or not passes
            or any(not isinstance(v,(int,np.integer)) or v < 1 for v in passes) or passes[-1] != 1):
        raise ValueError('pass_downsampling must be positive integers ending in 1.')
    if method == 'DE' and (free['depth'] or free['alpha']) and len(passes) < 2:
        raise ValueError('Depth/profile reconstruction needs at least two DE passes.')
    if method == 'HNM' and de_options is not None:
        raise ValueError('DE options cannot be used for HNM.')
    if method == 'DE' and hnm_options is not None:
        raise ValueError('HNM options cannot be used for DE.')
    hnm = dict(hnm_options or {})
    if method == 'HNM':
        from .optimise_hnm import HNM_DEFAULTS
        extra = {'resolution_samples','parameter_step'}
        if set(hnm)-set(HNM_DEFAULTS)-extra:
            raise ValueError('Unknown hnm_options: '+', '.join(sorted(set(hnm)-set(HNM_DEFAULTS)-extra)))
        resolved = dict(HNM_DEFAULTS)
        # More active coordinates need several scale starts and a larger local
        # budget; these defaults apply only to this opt-in parameter engine.
        resolved.update(resolution_samples=9,parameter_step=.08,n_candidates=12,
                        maxfev=1600,xatol=1e-5,fatol=1e-8)
        resolved.update(hnm)
        hnm = resolved
        if free['depth'] and hnm['depth_initial'] is not None:
            initial = float(hnm['depth_initial'])
            if not np.isfinite(initial) or not bounds['depth'][0] <= initial <= bounds['depth'][1]:
                raise ValueError('depth_initial must lie inside the depth bounds.')
            fixed['depth'] = initial
        if hnm['sampling'] != 'fixed' or not hnm['refine']:
            raise ValueError('Joint Hough needs sampling=fixed and refine=True.')
        for key in ('velocity_step','gauss_width','xatol','fatol','parameter_step','initial_step_factor','log_depth_step'):
            if not np.isfinite(hnm[key]) or hnm[key] <= 0:
                raise ValueError(key+' must be positive.')
        for key in ('relative_radius','vote_sigma','candidate_separation','peak_height','peak_prominence','k_min_factor'):
            if not np.isfinite(hnm[key]) or hnm[key] < 0:
                raise ValueError(key+' must be nonnegative.')
        for key in ('maxfev','n_candidates','min_ridges','resolution_samples'):
            if not isinstance(hnm[key],(int,np.integer)) or hnm[key] < (3 if key=='resolution_samples' else 1):
                raise ValueError(key+' must be a positive integer (resolution_samples >= 3).')
    penalty = de_input.get('penalty_weight', 1. if penalty_weight is None else penalty_weight)
    width = de_input.get('gauss_width', 1. if gauss_width is None else gauss_width)
    if method == 'HNM':
        if legacy or penalty_weight is not None or gauss_width is not None or pass_downsampling is not None:
            raise ValueError('Use hnm_options for HNM; top-level DE tuning is not applied.')
        width, penalty = hnm.get('gauss_width',1.), 0.
    if not np.isfinite(width) or width <= 0 or not np.isfinite(penalty) or penalty < 0:
        raise ValueError('Model width must be positive and DE penalty nonnegative.')
    uncertainty = None
    if calculate_spectral_uncertainty:
        uncertainty = dict(spectral_uncertainty_options or {})
        confidence = uncertainty.get('confidence',.95)
        step = uncertainty.get('step',1e-4)
        if not np.isfinite(confidence) or not 0 < confidence < 1 or not np.isfinite(step) or step <= 0:
            raise ValueError('Use 0 < confidence < 1 and a positive uncertainty step.')
        if uncertainty.get('variance_estimator','plugin') not in ('plugin','gamma_corrected'):
            raise ValueError('Unknown spectral variance_estimator.')
        unknown = set(uncertainty)-{'confidence','n_effective','variance_estimator','step'}
        if unknown:
            raise ValueError('Unknown spectral_uncertainty_options: '+', '.join(sorted(unknown)))
    elif spectral_uncertainty_options is not None:
        raise ValueError('Enable calculate_spectral_uncertainty to use its options.')
    from iwave import CONCURRENCY
    workers = options.get('workers', CONCURRENCY if CONCURRENCY is not None else os.cpu_count())
    if not isinstance(workers,(int,np.integer)) or workers < 1:
        raise ValueError('parameter_options workers must be a positive integer.')
    return dict(free=free, fixed=fixed, bounds=bounds, fps=float(owner.fps), smax=float(owner.smax),
                profile_shape=profile_shape, method=method, de=de, hnm=hnm, passes=list(passes),
                penalty=float(penalty), gauss_width=float(width), uncertainty=uncertainty, workers=int(workers))


def run(owner, *, alpha=.85, depth=1., estimate_resolution=False, estimate_depth=None,
        estimate_alpha=False, resolution_bounds=None, alpha_bounds=(.5,1.), dmin=.01, dmax=3.,
        profile_shape='linear', method='DE', de_options=None, hnm_options=None,
        pass_downsampling=None, penalty_weight=None, gauss_width=None,
        gravity_waves_switch=True, turbulence_switch=True,
        calculate_spectral_uncertainty=False, spectral_uncertainty_options=None,
        spectral_contexts=None, parameter_options=None, progress=True, legacy=None):
    """Run the opt-in path, keeping the edition's ordinary fitting route intact."""
    if spectral_contexts is not None:
        spectral_contexts = list(spectral_contexts)
    config = _configuration(owner, alpha=alpha, depth=depth, estimate_resolution=estimate_resolution,
        estimate_depth=estimate_depth, estimate_alpha=estimate_alpha, resolution_bounds=resolution_bounds,
        alpha_bounds=alpha_bounds, dmin=dmin, dmax=dmax, profile_shape=profile_shape, method=method,
        de_options=de_options, hnm_options=hnm_options, pass_downsampling=pass_downsampling,
        penalty_weight=penalty_weight, gauss_width=gauss_width,
        calculate_spectral_uncertainty=calculate_spectral_uncertainty,
        spectral_uncertainty_options=spectral_uncertainty_options,
        parameter_options=parameter_options, legacy=dict(legacy or {}))
    for switch in (gravity_waves_switch,turbulence_switch):
        if not isinstance(switch,(bool,np.bool_)):
            raise TypeError('Spectral component switches must be Boolean.')
    config.update(waves=bool(gravity_waves_switch), turbulence=bool(turbulence_switch))
    if not config['waves'] and not config['turbulence']:
        raise ValueError('Enable at least one spectral component.')
    if not config['waves'] and any(config['free'].values()):
        raise ValueError('Resolution, depth and profile cannot be reconstructed from advection alone.')
    existing = getattr(owner, '_spectrum', None)
    if isinstance(existing, ParameterSpectrumArray):
        source = existing
    elif getattr(owner, 'imgs', None) is not None:
        source = ParameterSpectrumArray(owner)
    elif spectral_contexts is not None:
        contexts = list(spectral_contexts)
        powers = np.stack([c['normalized_spectrum'] for c in contexts])
        # Keep each window's original averaging information below; contexts are
        # full pre-filter powers, never the old speed-masked fitting arrays.
        source = ParameterSpectrumArray(owner, powers, n_averages=1)
    else:
        raise ValueError('New reconstruction requires images, full spectral_contexts, or '
                         'set_nondimensional_spectrum(); old masked arrays cannot identify resolution safely.')
    if spectral_contexts is not None and len(spectral_contexts) != len(source):
        raise ValueError('Provide exactly one spectral context per window.')
    shape = (len(owner.y), len(owner.x))
    if np.prod(shape) != len(source):
        raise ValueError('Window coordinates do not match the spectral array.')
    owner._spectrum = source
    axes = source.axes
    results = []
    chunk = owner.window_chunk_size or 50
    if not isinstance(chunk,(int,np.integer)) or chunk < 1:
        raise ValueError('window_chunk_size must be positive.')
    # Only fitting is parallel. FFT power, normalisation and chunk transport are
    # prepared once in the parent, including the integrated gathered-input path.
    workers = min(config['workers'], len(source), chunk)
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) if workers>1 else None
    try:
        for start in range(0, len(source), chunk):
            stop = min(start+chunk, len(source))
            data, noise = source.get_with_spectral_context(slice(start,stop))
            if spectral_contexts is not None:
                for j, record in enumerate(noise):
                    original = spectral_contexts[start+j]
                    for key in ('n_effective','n_averages','time_size','time_overlap'):
                        if key in original:
                            record[key] = original[key]
            arguments = [(data[j], noise[j], axes, config) for j in range(len(data))]
            if executor is None:
                results.extend(fit_window(*args) for args in arguments)
            else:
                futures = [executor.submit(fit_window, *args) for args in arguments]
                results.extend(f.result() for f in futures)
            if progress:
                print(f'Parameter reconstruction: {stop}/{len(source)} windows', flush=True)
    finally:
        if executor is not None:
            executor.shutdown()
    for attr, key in (('vy','vy'),('vx','vx'),('d','depth'),('resolution_map','resolution'),('alpha_map','alpha')):
        setattr(owner, attr, np.array([r['values'][key] for r in results]).reshape(shape))
    owner.cost = np.array([r['cost'] for r in results]).reshape(shape)
    owner.quality = np.array([r['quality'] for r in results]).reshape(shape)
    flags = np.array([r['success'] for r in results]).reshape(shape)
    messages = np.array([r['message'] for r in results], object).reshape(shape)
    from importlib import import_module
    status_type = getattr(import_module('.iwave', __package__), 'VelocimetryStatus', None)
    if status_type is not None:
        owner.status = status_type(windows=flags, windows_message=messages, method=config['method'])
    else:
        owner.status, owner.message = bool(flags.all()), f'{np.count_nonzero(flags)}/{flags.size} windows converged'
        owner.status_windows, owner.message_windows = flags, messages
    owner.parameter_reconstruction = True
    owner.profile_shape = config['profile_shape']
    owner.depth_estimated, owner.resolution_estimated, owner.alpha_estimated = (
        config['free'][n] for n in ('depth','resolution','alpha'))
    owner.nd_kt, owner.nd_ky, owner.nd_kx = axes
    owner.method, owner.method_options = config['method'], config
    owner.sampling_metadata = np.empty(shape, object)
    owner.spectral_uncertainty = ParameterUncertainty(shape) if config['uncertainty'] is not None else None
    owner.calculate_spectral_uncertainty = config['uncertainty'] is not None
    owner.spectral_uncertainty_options = config['uncertainty']
    owner.mode_ambiguity = None
    for index, record in zip(np.ndindex(shape), results):
        owner.sampling_metadata[index] = record
        if owner.spectral_uncertainty is not None:
            uncertainty = record['uncertainty']
            if uncertainty is None:
                uncertainty = dict(valid=False, reason=record['message'],
                                   accepted_intervals={n:None for n in ('vy','vx','depth','resolution','alpha')})
            owner.spectral_uncertainty.store(index, uncertainty)
    if hasattr(owner, '_clear_filtered'):
        owner._clear_filtered()
