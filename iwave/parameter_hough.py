"""Joint Hough initialisation of image velocity and resolution.

Keep one 2D accumulator at a time rather than allocating a 3D velocity/scale
array. Every scale uses the same non-dimensional ridge points and column plan.
Depth and profile alpha stay at their reference values until NM refinement.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter
from scipy.optimize import brentq
from iwave import dispersion
from . import optimise_hnm as native
from .parameters import ParameterProblem


def _wave_projection(qy, qx, omega, resolution, config, maximum):
    """Invert the wave equation for q dot image_velocity, not velocity magnitude.

    The existing linear formula has an analytic inverse. The exponential branch
    is inverted through its actual forward function, so replacing that one
    placeholder also updates Hough without having to derive a second inverse.
    Numerical inversion assumes the wave frequency is monotone over this range.
    """
    depth, alpha = config['fixed']['depth'], config['fixed']['alpha']
    fps = config['fps']
    if config['profile_shape'] == 'linear':
        k = np.hypot(qy,qx)/resolution
        beta = float(dispersion.beta_calc(np.array([k]),depth,alpha)[0])
        intrinsic = float(dispersion.omega_i_calc(np.array([k]),depth)[0])/fps
        discriminant = beta*beta*omega*omega + (1-2*beta)*intrinsic*intrinsic
        if discriminant < 0:
            return None
        denominator = (1-beta)*omega + np.sqrt(discriminant)
        return (omega*omega-intrinsic*intrinsic)/denominator if denominator>0 else None
    q2 = qy*qy+qx*qx
    def difference(projection):
        velocity = resolution*fps*projection*np.array([qy,qx])/q2
        waves,_ = dispersion.dispersion(
            np.array([qy/resolution]),np.array([qx/resolution]),velocity,depth,alpha,
            profile_shape=config['profile_shape'])
        return float(waves[0,0,0])/fps-omega
    left,right = difference(-maximum),difference(maximum)
    if not np.isfinite(left+right) or left*right > 0:
        return None
    return float(brentq(difference,-maximum,maximum,xtol=1e-10))


def hough_candidates(data, axes, config):
    """Return multiple joint starts, ranked by the common full-spectrum score."""
    supplied = config['hnm']
    allowed = set(native.HNM_DEFAULTS)|{'resolution_samples','parameter_step'}
    if set(supplied)-allowed:
        raise ValueError('Unknown hnm_options: '+', '.join(sorted(set(supplied)-allowed)))
    opts = dict(native.HNM_DEFAULTS)
    opts.update(supplied)
    if opts['sampling'] != 'fixed':
        raise ValueError('Joint parameter Hough currently uses a shared fixed column plan; use sampling=fixed.')
    if not opts['refine']:
        raise ValueError('Joint parameter reconstruction requires NM refinement.')
    if config['profile_shape'] == 'linear' and not .5 < config['fixed']['alpha'] <= 1:
        raise ValueError('Linear Hough initialisation requires a reference alpha in (0.5, 1].')
    omega,qy,qx = axes
    for name in ('velocity_step','gauss_width'):
        if not np.isfinite(opts[name]) or opts[name] <= 0:
            raise ValueError(name+' must be positive.')
    fraction = opts['filling_ratio']
    if not 0 < fraction <= 1:
        raise ValueError('filling_ratio must lie in (0,1].')
    eligible,_ = native.eligible_pairs(qy,qx,opts['k_min_factor'])
    pairs = native.fixed_plan(qy,qx,fraction,opts['k_min_factor'])
    if len(pairs) == 0:
        return [],dict(stage='Hough',parameters=[],reason='no eligible columns')
    columns = data[:,pairs[:,0],pairs[:,1]]
    scale = np.percentile(columns,opts['scale_percentile'])
    scale = max(float(scale),float(np.max(columns))*1e-12,np.finfo(float).tiny)
    smoothed = gaussian_filter1d(columns/scale,sigma=2.,axis=0,mode='reflect')
    points = native._ridge_points(smoothed,pairs,omega,qy,qx,opts['peak_height'],opts['peak_prominence'])
    record = dict(stage='Hough',parameters=['image_vy','image_vx']+
                  (['log_resolution'] if config['free']['resolution'] else []),
                  reference_depth=config['fixed']['depth'],reference_alpha=config['fixed']['alpha'],
                  eligible_columns=len(eligible),selected_columns=len(pairs),ridge_points=len(points))
    if len(points) < opts['min_ridges']:
        record['reason'] = 'too few detected ridge points'
        return [],record
    if config['free']['resolution']:
        samples = supplied.get('resolution_samples',9)
        if not isinstance(samples,(int,np.integer)) or samples < 3:
            raise ValueError('resolution_samples must be an integer >= 3.')
        resolutions = np.unique(np.r_[np.geomspace(*config['bounds']['resolution'],samples),
                                     config['fixed']['resolution']])
    else:
        resolutions = np.array([config['fixed']['resolution']])
    reference = config['fixed']['resolution']*config['fps']
    step = opts['velocity_step']/reference
    maximum = config['smax']/(min(resolutions)*config['fps'])
    count = 2*int(np.ceil(maximum/step))+1
    cap = opts['max_accumulator_mb'] if opts['max_accumulator_mb'] is not None else 256.
    if 3*count*count*8 > cap*1024**2:
        raise MemoryError('Joint Hough 2D workspace exceeds its memory cap; increase velocity_step or narrow resolution_bounds.')
    grid = np.linspace(-maximum,maximum,count)
    actual_step = grid[1]-grid[0]
    candidates = []
    bank = []
    n_candidates = supplied.get('n_candidates',max(4,len(resolutions)))
    if not isinstance(n_candidates,(int,np.integer)) or n_candidates < 1:
        raise ValueError('n_candidates must be a positive integer.')
    for resolution in resolutions:
        accumulator = np.zeros((count,count))
        if config['profile_shape'] == 'linear':
            k = np.hypot(points[:,0],points[:,1])/resolution
            beta = dispersion.beta_calc(k,config['fixed']['depth'],config['fixed']['alpha'])
            intrinsic = dispersion.omega_i_calc(k,config['fixed']['depth'])/config['fps']
            # Reuse the accepted compiled voting kernel, including its linear
            # split between adjacent cells. Its velocities are image units here.
            native._accumulate_votes(accumulator,points,beta,intrinsic,grid,grid,
                                     actual_step,actual_step,config['waves'],config['turbulence'])
        else:
            projected = []
            for x,y,w,weight in points:
                if config['turbulence']:
                    projected.append((x,y,w,weight))
                if config['waves']:
                    bound = (abs(y)+abs(x))*config['smax']/(resolution*config['fps'])
                    projection = _wave_projection(y,x,w,resolution,config,bound)
                    if projection is not None:
                        projected.append((x,y,projection,weight))
            if projected:
                projected = np.asarray(projected,float)
                zeros = np.zeros(len(projected))
                # Each numerical root is already a required projection. The
                # advected-pattern branch of the same kernel draws that line;
                # no second physical equation is hidden in the voting code.
                native._accumulate_votes(accumulator,projected,zeros,zeros,grid,grid,
                                         actual_step,actual_step,False,True)
        accumulator = gaussian_filter(accumulator,opts['vote_sigma']/reference/actual_step)
        allowed_velocity = abs(grid)*resolution*config['fps'] <= config['smax']*(1+1e-12)
        accumulator[~allowed_velocity] = 0.
        accumulator[:,~allowed_velocity] = 0.
        peaks = np.argwhere((accumulator == maximum_filter(accumulator,size=3))&(accumulator>0))
        order = sorted(peaks,key=lambda p:accumulator[tuple(p)],reverse=True)
        chosen = []
        for iy,ix in order:
            if all(np.hypot(grid[iy]-grid[a],grid[ix]-grid[b])*reference >= opts['candidate_separation']
                   for a,b in chosen):
                chosen.append((iy,ix))
            if len(chosen) >= max(3,n_candidates):
                break
        local = []
        problem = ParameterProblem(data,axes,config)
        for iy,ix in chosen:
            values = dict(config['fixed'],resolution=float(resolution),
                          vy=float(grid[iy]*resolution*config['fps']),
                          vx=float(grid[ix]*resolution*config['fps']))
            local.append((problem.loss(problem.encode(values)),values))
        local.sort(key=lambda item:item[0])
        if local:
            bank.append(local[0])
            candidates.extend(local)
    # Preserve scale diversity before filling remaining slots with other peaks.
    # Final selection is by a shared spectral loss, not incomparable raw vote mass.
    bank.sort(key=lambda item:item[0])
    selected = bank[:n_candidates]
    for item in sorted(candidates,key=lambda item:item[0]):
        if len(selected) >= n_candidates:
            break
        if not any(item[1] == old[1] for old in selected):
            selected.append(item)
    selected.sort(key=lambda item:item[0])
    record.update(resolution_grid=resolutions.tolist(),candidate_count=len(selected),
                  scoring='common full-spectrum negative log overlap',workspace_mb=3*count*count*8/1024**2)
    return [values for _,values in selected],record
