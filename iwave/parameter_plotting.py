"""Plots for extended parameter fits; no fitting or extra FFTs for transects."""
import numpy as np
import matplotlib.pyplot as plt
from iwave import io, dispersion


def plot_transect(owner, *, row=None, column=None, include_depth=None,
                  include_resolution=None, include_alpha=None, show_uncertainty=True,
                  show_modes=True, distance_units='pixels', axes=None, label=None, color=None):
    """Plot velocity, reconstructed parameters and quality along one window line.

    Positions remain image pixels by default. Independently estimated local pixel
    sizes do not define a single consistent metric coordinate system; request
    pixels or window indices in that case, not nominally converted metres.
    """
    if (row is None) == (column is None):
        raise ValueError('Supply exactly one of row or column.')
    if owner.vx is None:
        raise ValueError('Fit velocities before plotting a transect.')
    along_column = column is not None
    number = column if along_column else row
    limit = owner.vx.shape[1 if along_column else 0]
    if not isinstance(number, (int,np.integer)) or not 0 <= number < limit:
        raise ValueError('Transect index is outside the window grid.')
    selection = (slice(None), number) if along_column else (number, slice(None))
    position = np.asarray(owner.y if along_column else owner.x, float)
    if distance_units == 'index':
        position = np.arange(len(position)); unit = 'Window index'
    elif distance_units in ('pixels','m'):
        if distance_units == 'm' and getattr(owner,'resolution_estimated',False):
            raise ValueError('Locally reconstructed resolution does not define metric positions; use pixels or index.')
        position = position*(owner.resolution if distance_units == 'm' else 1.)
        unit = ('y' if along_column else 'x')+' ['+distance_units+']'
    else:
        raise ValueError("distance_units must be 'pixels', 'm' or 'index'.")
    panels = [('vx',owner.vx,'Velocity x [m/s]'),('vy',owner.vy,'Velocity y [m/s]')]
    for name, request, estimated, values, title in (
        ('depth',include_depth,getattr(owner,'depth_estimated',False),owner.d,'Depth [m]'),
        ('resolution',include_resolution,getattr(owner,'resolution_estimated',False),
         getattr(owner,'resolution_map',None),'Resolution [m/pixel]'),
        ('alpha',include_alpha,getattr(owner,'alpha_estimated',False),
         getattr(owner,'alpha_map',None),'Profile alpha [-]')):
        if request is True and not estimated:
            raise ValueError(name+' was fixed, not reconstructed.')
        if estimated and request is not False:
            panels.append((name,values,title))
    panels.append(('quality',owner.quality,'Quality [-]'))
    if axes is None:
        figure, axes = plt.subplots(len(panels),1,sharex=True,figsize=(8,2.2*len(panels)),squeeze=False)
        axes = axes[:,0]
        figure.subplots_adjust(right=.76,hspace=.15)
    else:
        axes = np.asarray(axes,dtype=object).ravel()
        if len(axes) != len(panels):
            raise ValueError('Supplied axes do not match the requested panel count.')
        figure = axes[0].figure
    status = getattr(owner.status,'windows',getattr(owner,'status_windows',None))
    successful = np.ones(owner.vx.shape,bool) if status is None else np.asarray(status,bool)
    uncertainty = getattr(owner,'spectral_uncertainty',None)
    for ax,(name,field,title) in zip(axes,panels):
        values = np.asarray(field)[selection]
        finite = np.isfinite(values)
        accepted = finite & successful[selection]
        line, = ax.plot(position,np.where(accepted,values,np.nan),'.-',color=color,label=label or 'Selected fit')
        if np.any(finite & ~accepted):
            ax.plot(position[finite & ~accepted],values[finite & ~accepted],'x',color='0.4',label='Fit not converged')
        if show_uncertainty and uncertainty is not None and name != 'quality':
            endpoints = getattr(uncertainty,name+'_bounds')[selection]
            available = accepted & np.isfinite(endpoints).all(axis=-1)
            available &= (endpoints[:,0] <= values) & (endpoints[:,1] >= values)
            if available.any():
                errors = np.vstack((values[available]-endpoints[available,0],
                                    endpoints[available,1]-values[available]))
                ax.errorbar(position[available],values[available],yerr=errors,fmt='none',
                            color=line.get_color(),capsize=3,label='Local spectral bounds')
        ax.set_ylabel(title)
        ax.grid(alpha=.25)
    axes[-1].set_xlabel(unit)
    if hasattr(io,'_shared_legend'):
        io._shared_legend(figure,axes)
    else:
        handles,labels = [],[]
        for ax in axes:
            for handle,text in zip(*ax.get_legend_handles_labels()):
                if text not in labels:
                    handles.append(handle);labels.append(text)
        figure.legend(handles,labels,loc='upper right')
    return figure,axes


def plot_spectrum(owner, window_idx, dim='x', slice=None, ax=None, log=True, fitted=False, **kwargs):
    """Convert axes for display using this window's fitted scale and profile.

    These conversions are labels/overlays only. They do not alter the cached
    non-dimensional powers or enter their preprocessing.
    """
    r = owner.resolution_map.flat[window_idx]
    omega,qy,qx = owner.spectrum.axes
    physical_axes = (omega*owner.fps,qy/r,qx/r)
    measured = owner.spectrum[window_idx]
    if not fitted:
        return io.plot_spectrum(measured,*physical_axes,dim,slice,ax=ax,log=log,**kwargs)
    waves,carried = dispersion.dispersion(
        physical_axes[1],physical_axes[2],(owner.vy.flat[window_idx],owner.vx.flat[window_idx]),
        owner.d.flat[window_idx],owner.alpha_map.flat[window_idx],profile_shape=owner.profile_shape)
    mesh = io.plot_spectrum(measured,*physical_axes,dim,slice,ax=ax,log=log,**kwargs)
    ax = mesh.axes
    # Use the same fitted frequency surfaces for every view. In a time slice,
    # their intersection with that frequency is a contour, not a frequency line.
    for surface,enabled in ((waves,owner.method_options['waves']),
                            (carried,owner.method_options['turbulence'])):
        if not enabled:
            continue
        if dim == 'time':
            index = measured.shape[0]//2 if slice is None else slice
            level = physical_axes[0][index]
            ax.contour(physical_axes[2],physical_axes[1],surface[0],levels=[level],colors='red')
        elif dim == 'x':
            index = measured.shape[2]//2 if slice is None else slice
            ax.plot(physical_axes[1],surface[0,:,index],color='red')
        else:
            index = measured.shape[1]//2 if slice is None else slice
            ax.plot(physical_axes[2],surface[0,index,:],color='red')
    return mesh
