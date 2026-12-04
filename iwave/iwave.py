"""IWaVE main api."""

import cv2
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np

from typing import List, Optional, Tuple, Literal
from iwave import window, spectral, io, optimise, dispersion, LazySpectrumArray, LazyWindowArray


repr_template = """
Resolution [m]: {}
Window size (y, x): {}
Overlap (y, x): {}
Size of time slices: {}
Overlap in time slices: {}
Number of images: {}
Frames per second: {}
""".format

# optim kwargs for differential evolution algorithm
OPTIM_KWARGS_SADE = {
    "strategy" : 'best1bin', 
    "popsize": 8,
    "maxiter": int(1e05),
    "workers": 1,
    "init" : 'sobol',
    "atol" : 1e-12
}

class Iwave(object):
    def __init__(
        self,
        resolution: float,
        window_size: Tuple[int, int] = (64, 64),
        overlap: Tuple[int, int] = (0, 0),
        time_size: int = 128,
        time_overlap: int = 0,
        fps: Optional[float] = None,
        imgs: Optional[np.ndarray] = None,
        norm: Literal["time", "xy"] = "time",
        spectrum_threshold: Optional[float] = 1.0,
        smax: float = 4.0,
        window_chunk_size: Optional[int] = 50,
    ):
        """Initialize an Iwave instance.

        Parameters
        ----------
        resolution : float
            Physical resolution of the images that will be provided.
        window_size : Tuple[int, int], optional
            Size (pixels y, pixels x) of interrogation windows over which velocities are estimated.
        overlap : Tuple[int, int], optional
            Overlap in space (y, x) used to select windows from images or frames.
        time_size : int, optional
            Amount of frames in time used for one spectral analysis. Must be <= amount of frames available.
        time_overlap : int, optional
            Amount of overlap in frames, used to establish time slices.
        fps : float, optional
            Frames per second, can be set at the start, otherwise inherited from read video, or imposed with image set.
        imgs : Optional[np.ndarray], optional
            Array of images used for analysis. If not provided, defaults to None.
        norm : Literal["time", "xy"]
            Normalization to apply over subwindowed images, either over time ("time") or space ("xy").
        spectrum_threshold : float, optional
            cut-off threshold for spectrum intensities, anything below this value is set to zero. Defaults to 1.0.
        smax : float, optional
            Maximum velocity expected in the scene. Defaults to 4 m/s
        window_chunk_size : int, optional
            Number of windows to process at a time. Defaults to 50.
        """
        self.window_chunk_size = window_chunk_size
        self.resolution = resolution
        # ensures that window dimensions are even. this is to facilitate dimension reduction of the spectra.
        # this is currently working only for a downsampling rate of 2
        # TODO: generalise to any downsampling value
        self.window_size: tuple[int, int] = (
            window_size[0] if window_size[0] % 2 == 0 else window_size[0] + 1,
            window_size[1] if window_size[1] % 2 == 0 else window_size[1] + 1,
        )
        self.overlap = tuple(int(o) for o in overlap)
        self.time_size = time_size
        self.time_overlap = time_overlap
        self.norm = norm
        self.spectrum_threshold = spectrum_threshold
        self.smax = smax
        self.fps = fps
        if imgs is not None:
            self.imgs = imgs
        else:
            self.imgs = None
        self.win_x = None
        self.win_y = None
        self.vy = None  # y velocity component (m/s)
        self.vx = None  # x velocity component (m/s)
        self.d = None  # water depth (m)
        self.cost = None  # cost function value (float)
        self.quality = None  # quality parameter (0 < q < 1), where 1 is highest quality and 0 is lowest quality
        self.status = None  # Boolean flag indicating if the optimizer exited successfully
        self.message = None  # termination message returned by the optimiser
        self._clear_filtered()
                
    def __repr__(self):
        if self.imgs is not None:
            no_imgs = len(self.imgs)
        else:
            no_imgs = None

        return repr_template(
            self.resolution,
            self.window_size,
            self.overlap,
            self.time_size,
            self.time_overlap,
            no_imgs,
            self.fps
        )

    @property
    def imgs(self):
        """Return image set."""
        return self._imgs

    @imgs.setter
    def imgs(self, images):
        """Set images and derived properties subwindows, x and y axes, wave number axes and derived spectra."""
        if images is not None:
            if images.ndim != 3:
                raise ValueError(f"Provided image array must have 3 dimensions. Provided dimensions are {images.ndim}: {images.shape}")
        self._imgs = images
        if images is not None:
            # TODO: check if image set is large enough for the given dimension of subwindowing and time windowing
            # subwindow images and get axes. This always necessary, so in-scope methods only.
            # self._get_subwindow(images)
            # self._get_subwindow(da.from_array(images, chunks=(len(images), -1, -1)))
            self._get_win_xy(images[0])  # set sampling indexes per interrogation window
            self._get_x_y_axes(images)  # set envisaged axes
            # set the wave numbers from image fps
            self._get_wave_numbers()
            self._windows = LazyWindowArray(
                self.imgs,
                sliding_window_func=window.multi_sliding_window_array,
                win_x=self.win_x,
                win_y=self.win_y,
                norm=self.norm
            )
            self._spectrum = LazySpectrumArray(
                windows=self.windows,
                time_size=self.time_size,
                time_overlap=self.time_overlap,
                kt=self.kt,
                kx=self.kx,
                ky=self.ky,
                smax=self.smax,
                threshold=self.spectrum_threshold
            )

    @property
    def spectrum(self):
        """Return images represented in subwindows."""
        if not hasattr(self, "_spectrum"):
            if self.imgs is None:
                return None
            else:
                self._spectrum = LazySpectrumArray(
                    windows=self.windows,
                    time_size=self.time_size,
                    time_overlap=self.time_overlap,
                    kt=self.kt,
                    kx=self.kx,
                    ky=self.ky,
                    smax=self.smax,
                    threshold=self.spectrum_threshold
                )
        return self._spectrum

    @spectrum.setter
    def spectrum(self, _spectrum):
        """Set images represented in subwindows directly, only used for testing purposes."""
        self._spectrum = _spectrum

    @property
    def windows(self):
        """Return images represented in subwindows."""
        if not hasattr(self, "_windows"):
            if self.imgs is None:
                return None
            else:
                self._windows = LazyWindowArray(
                    self.imgs,
                    sliding_window_func=window.multi_sliding_window_array,
                    win_x=self.win_x,
                    win_y=self.win_y,
                    norm=self.norm
                )
        return self._windows

    @property
    def x(self):
        """Return x-axis of velocimetry field."""
        return self._x

    @x.setter
    def x(self, _x):
        self._x = _x

    @property
    def y(self):
        """Return y-axis of velocimetry field."""
        return self._y

    @y.setter
    def y(self, _y):
        self._y = _y

    @property
    def win_x(self):
        return self._win_x

    @win_x.setter
    def win_x(self, win_x):
        self._win_x = win_x

    @property
    def win_y(self):
        return self._win_y

    @win_y.setter
    def win_y(self, win_y):
        self._win_y = win_y

    @property
    def spectrum_dims(self) -> tuple[int, int, int]:
        """Return expected dimensions of the spectrum derived from image windows."""
        return (self.time_size, *self.window_size)

    def _get_win_xy(self, img_sample):
        win_x, win_y = window.sliding_window_idx(
            img_sample,
            window_size=self.window_size,
            overlap=self.overlap,
        )
        self.win_x = win_x
        self.win_y = win_y

    def _get_wave_numbers(self):
        """Prepare and set wave number axes."""
        self.kt, self.ky, self.kx = spectral.wave_numbers(
            self.spectrum_dims,
            self.resolution, self.fps
        )

    def _get_x_y_axes(self, images: np.ndarray):
        """Prepare and set x and y axes of velocity grid."""
        x, y = window.get_rect_coordinates(
            dim_sizes=images.shape[-2:],
            window_sizes=self.window_size,
            overlap=self.overlap,
        )
        self.x = x
        self.y = y

    def plot_spectrum(
        self,
        window_idx: int,
        dim: Literal["x", "y", "time"],
        slice: Optional[int] = None,
        log: bool = True,
        ax: Optional[matplotlib.axes.Axes] = None,
        **kwargs
    ):
        """Plot 2D slice of spectrum of selected subwindow.

        Parameters
        ----------
        window_idx : int
            Index of the spectrum window to plot.
        dim : {"x", "y", "time"}
            Dimension along which to plot the spectrum.
        slice : int, optional
            Index of the slice to plot in the specified dimension. If not provided, the middle index is used.
        log : bool, optional
            If True (default), spectrum is plotted on log scale.
        ax : matplotlib.axes.Axes, optional
            Matplotlib Axes object to plot on. New axes will be generated if not provided.
        kwargs
            Additional keyword arguments to pass to the plotting function pcolormesh.
            See :py:func:`matplotlib.pyplot.pcolormesh` for options.
        """
        spectrum_sel = self.spectrum[window_idx]
        p = io.plot_spectrum(spectrum_sel, self.kt, self.ky, self.kx, dim, slice, ax=ax, log=log, **kwargs)
        return p
    
    def plot_spectrum_fitted(
        self,
        window_idx: int,
        dim: Literal["x", "y", "time"],
        slice: Optional[int] = None,
        log: bool = True,
        ax: Optional[matplotlib.axes.Axes] = None,
        **kwargs
        ):
        """Plot 2D slice of spectrum of selected subwindow.

        Parameters
        ----------
        window_idx : int
            Index of the spectrum window to plot.
        dim: {"x", "y", "time"}
            Dimension along which to plot the spectrum.
        slice : int, optional
            Index of the slice to plot in the specified dimension. If not provided, the middle index is used.
        log : bool, optional
            If True (default), spectrum is plotted on log scale.
        ax : matplotlib.axes.Axes, optional
            Matplotlib Axes object to plot on. New axes will be generated if not provided.
        kwargs
            Additional keyword arguments to pass to the plotting function pcolormesh.
            See :py:func:`matplotlib.pyplot.pcolormesh` for options.
        """
        spectrum_sel = self.spectrum[window_idx]
        kt_waves_theory, kt_advected_theory = dispersion.dispersion(
            self.ky,
            self.kx,
            (self.vy.flatten()[window_idx], self.vx.flatten()[window_idx]),
            depth=1,
            vel_indx=0.85
        )
        p = io.plot_spectrum_fitted(
            spectrum_sel,
            kt_waves_theory,
            kt_advected_theory,
            self.kt,
            self.ky,
            self.kx,
            dim,
            slice,
            ax=ax,
            log=log,
            **kwargs
        )
        return p

    def read_imgs(self, path: str, fps: float, wildcard: str = None):
        """Read frames stored as images on disk from path and wildcard.

        Parameters
        ----------
        path : str
            The directory path where the image frames are located.
        fps : float
           frames per second (must be explicitly set if it cannot be read from the video)
        wildcard : str, optional
            The pattern to match filenames. Defaults to None, meaning all files in the directory will be read.
        """
        self.fps = fps
        self.imgs = io.get_imgs(path=path, wildcard=wildcard)

    def read_video(self, file: str, start_frame: int = 0, end_frame: int = 4, stride: int = 1, fps: Optional[float] = None):
        """Read video from start to end frame.

        Parameters
        ----------
        file : str
            Path to the video file.
        start_frame : int, optional
            The starting frame number from which to begin reading the video.
        end_frame : int, optional
            The ending frame number until which to read the video.
        fps : float, optional
            frames per second (must be explicitly set if it cannot be read from the video)
        stride : int, optional
            lower the sampling rate by this factor. Default 1.
        """
        # set the FPS from the video metadata
        cap = cv2.VideoCapture(file)
        self.fps = cap.get(cv2.CAP_PROP_FPS)
        if fps is not None:
            self.fps = fps
        if self.fps is None:
            raise ValueError("FPS could not be read from video metadata. Please provide fps explicitly with `fps=<value>`.")

        cap.release()
        del cap
        # Retrieve images
        self.imgs = io.get_video(fn=file, start_frame=start_frame, end_frame=end_frame, stride=stride)



    def save_frames(self, dst: str):
        raise NotImplementedError

    def save_windows(self):
        raise NotImplementedError


    def velocimetry(
        self,
        alpha: float = 0.85,
        depth: float = 1.,  # If depth = 0, then the water depth is estimated.
        pass_downsampling: Optional[List[int]] = None,
        dmin: Optional[float] = 0.01,
        dmax: Optional[float] = 3.0,
        gravity_waves_switch: Optional[bool] = True,
        turbulence_switch: Optional[bool] = True,
        penalty_weight: Optional[float] = 1,
        **opt_kwargs # If True, the calculations are initially performed on a spectrum with reduced dimensions,
                            # and subsequently refined during a second step using the whole spectrum. This will reduce 
                            # computational time for large problems.
    ):
        """
        Estimate and set the velocity components u and v on the instance from the subwindowed spectra.

        The optimisation is performed using the differential evolution algorithm of `scipy.optimize`. You can pass
        arguments of this function to the optimiser. Default arguments are set as a starting point.

        If you set `twosteps=True`, the optimisation is performed twice per chunk, with a reduced spectrum in the 
        first step without optimizing depth, and a refined step with full spectrum and optimizing depth.

        Parameters
        ----------
        alpha : float, optional
            depth-average to surface velocity ratio [-], default 0.85
        depth : float, optional
            depth of the water column [m], default 1. If set to 0. it will be estimated.
        pass_downsampling : List[int], optional
            List of downsampling factors to use during the passes of the multi-steps optimisation. Defaults to [2, 1].
        dmin : float, optional
            Minimum depth expected in the scene. Defaults to 0.01 m
        dmax : float, optional
            Maximum depth expected in the scene. Defaults to 3 m
        gravity_waves_switch: bool, optional
            If True, gravity waves are modelled. If False, gravity waves are NOT modelled. Default True. 
            Setting gravity_waves_swtich = False may improve performance if floating tracers dominate the scene and waves are minimal.
        turbulence_switch: bool=True
            If True, turbulence-generated patterns and/or floating particles are modelled. If False, 
            turbulence-generated patterns and/or floating particles are NOT modelled. Default True.
            Setting turbulence_switch = False may improve performance if water waves dominate the scene, or if tracers
            dynamics are not representative of the actual flow velocity (e.g., due to air resistance, surface tension, etc.)
        penalty_weight : float, optional
            Parameter to reduce the risk of outliers by penalising solutions with high velocity modulus.
            Inactive if set to 0. Defaults to 1. 
            Outliers can be frequent if smax > 2 * flow velocity. Increase penalty_weight only if reducing smax 
            is not possible, since setting penalty_weight > 0 may introduce a bias.
        
        See also
        --------
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html

        """
        if self.spectrum is None:
            raise AttributeError(
                "No images available. Please set images first `iw.imgs = imgs`, where `imgs` is a numpy array "
                "of images, or read a video file using `iw.read_video(file)`")
        # ensure defaults are set if nothing is provided
        if not opt_kwargs:
            opt_kwargs = OPTIM_KWARGS_SADE
        if not pass_downsampling:
            pass_downsampling = [2, 1]
        if len(pass_downsampling)==1 and penalty_weight != 0:
            # self.penalty_weight = 0
            print(
                f"Velocity and especially depth estimations with the 1 step approach are biased when `penalty_weight` "
                f"is not zero. It is recommended to use the two steps approach and/or set `first_pass_downsample=1`, "
                f"or alternatively to set `penalty_weight = 0` and `smax` to reduce the number of outliers."
            )
        # decide if downsampling is applied or not
        if len(pass_downsampling) > 1:
            print(
                    f"Optimization in {len(pass_downsampling)} steps with spectrum downsampling factor {pass_downsampling}"
                )
        else:
            print("Optimization in one step with full resolution.")
        # set search bounds to -/+ maximum velocity for both directions, and depth if applicable
        if depth == 0:  # If depth = 0, then the water depth is estimated.
            bounds = [(-self.smax, self.smax), (-self.smax, self.smax), (dmin, dmax)]
        else:
            bounds = [(-self.smax, self.smax), (-self.smax, self.smax), (depth, depth)]
        
        # bounds = [(-self.smax, self.smax), (-self.smax, self.smax)]
        # if depth == 0:
        #     # also estimate water depth, set bounds
        #     bounds.append((dmin, dmax))
        # Create a list of bounds for each window.
        bounds_list = [tuple(bounds) for _ in range(len(self.spectrum))]
        
        # Optimize velocities and depth for each window in the spectrum
        output, cost, quality = optimise.optimise_velocity(
            measured_spectra=self.spectrum,
            bnds_list=bounds_list,
            vel_indx=alpha,
            window_dims=self.spectrum_dims,
            res=self.resolution,
            fps=self.fps,
            penalty_weight=penalty_weight,
            gravity_waves_switch=gravity_waves_switch,
            turbulence_switch=turbulence_switch,
            chunk_size=self.window_chunk_size,
            gauss_width=1,  # TODO: figure out defaults
            pass_downsampling=pass_downsampling,
            desc="Optimizing windows",
            **opt_kwargs
        )
        self.vy = output[:, 0].reshape(len(self.y), len(self.x))
        self.vx = output[:, 1].reshape(len(self.y), len(self.x))
        self.d = output[:, 2].reshape(len(self.y), len(self.x))
        self.cost = cost.reshape(len(self.y), len(self.x))
        self.quality = quality.reshape(len(self.y), len(self.x))
        self._clear_filtered()
        self.status = True
        self.message = "Optimization terminated successfully."
        
    
    def _clear_filtered(self):
        """Discard filtered fields when a new velocity result becomes available."""
        self.vx_filtered = None
        self.vy_filtered = None
        self.depth_filtered = None
        self.quality_filtered = None
        self.valid_filtered = None
        self.q_threshold = None
        self.q_threshold_info = None

    def _set_filtered(self, result):
        """Store aligned filtered copies without changing any raw fit results."""
        self.vx_filtered = result.vx
        self.vy_filtered = result.vy
        self.depth_filtered = result.depth
        self.quality_filtered = result.quality
        self.valid_filtered = result.valid
        return result

    def postprocess(
        self, *, median_filter_velocity=True, median_filter_quality=True,
        size=(3, 3), velocity_median_tolerance=0.6, quality_median_tolerance=0.05,
        valid=None, remove_invalid=True, min_quality=None, max_speed=None,
        q_probability=0.95, verbose=False,
    ):
        """Filter fresh copies of the raw results using independent Boolean selectors.

        Apply optional validity/quality/speed cutoffs, then the enabled median
        checks: quality first, velocity second. size is in grid cells.
        velocity_median_tolerance is the allowed absolute deviation of either
        component from its local median, in m/s. quality_median_tolerance is the
        allowed absolute deviation from the local quality median, in quality
        units. Unlike min_quality and max_speed, these are not absolute field
        cutoffs. Quality filtering requires a quality field. Checks reject
        vectors rather than smooth them.

        Raw results are unchanged. Store copies in vx_filtered, vy_filtered,
        depth_filtered and quality_filtered, setting all to NaN where a vector
        is rejected. valid_filtered contains the retained-vector mask. Missing
        validity masks and scalar overall status are skipped. Each call starts
        from raw data and returns a PostprocessResult.

        min_quality='auto' fits two separated Gaussian quality populations before
        median checks. q_probability sets higher-quality group membership at the
        cutoff, not measurement accuracy. q_threshold stores the selected cutoff;
        q_threshold_info stores diagnostics. Without convincing separation, warn
        and skip the automatic cutoff. Other enabled filters still run.
        """
        from .postprocess import (
            estimate_q_threshold,
            filter_velocities,
            median_filter_velocity as filter_velocity,
            median_filter_quality as filter_quality,
        )

        for flag, name in ((median_filter_velocity, 'median_filter_velocity'),
                           (median_filter_quality, 'median_filter_quality')):
            if not isinstance(flag, (bool, np.bool_)):
                raise TypeError(name + ' must be Boolean.')
        if self.vx is None or self.vy is None:
            raise ValueError('No velocity field is available. Run velocimetry or set vx and vy first.')
        if valid is None and remove_invalid:
            status = getattr(self, 'status', None)
            candidates = (getattr(self, 'valid', None), getattr(status, 'windows', None), status)
            for candidate in candidates:
                # A scalar overall flag cannot identify individual failed vectors.
                if candidate is not None and np.ndim(candidate) != 0:
                    valid = candidate
                    break
        automatic = isinstance(min_quality, str) and min_quality == 'auto'
        result = filter_velocities(
            self.vx, self.vy, self.quality, self.d, valid=valid,
            remove_invalid=remove_invalid,
            min_quality=None if automatic else min_quality, max_speed=max_speed,
        )
        cutoff = None if automatic or min_quality is None else float(min_quality)
        info = None
        if automatic:
            if result.quality is None:
                raise ValueError("min_quality='auto' requires a quality field.")
            info = estimate_q_threshold(result.quality[result.valid], probability=q_probability)
            cutoff = info['threshold']
            if cutoff is None:
                from warnings import warn
                warn('Automatic quality threshold skipped: ' + info['reason'], UserWarning, stacklevel=2)
            result = filter_velocities(
                result.vx, result.vy, result.quality, result.depth,
                valid=np.isfinite(result.quality), min_quality=cutoff,
            )
        if median_filter_quality:
            result = filter_quality(
                result.vx, result.vy, result.quality, result.depth,
                size=size, threshold=quality_median_tolerance, verbose=verbose,
            )
        if median_filter_velocity:
            result = filter_velocity(
                result.vx, result.vy, result.quality, result.depth,
                size=size, threshold=velocity_median_tolerance, verbose=verbose,
            )
        self.q_threshold = cutoff
        self.q_threshold_info = info
        return self._set_filtered(result)

    def plot_velocimetry(self, ax: Optional[matplotlib.axes.Axes] = None,
                         mode='raw', raw_color='0.7', *, streamlines=False,
                         streamline_options=None, **kwargs):
        """Plot raw, filtered, or both velocity fields on the same axes.

        mode='raw' retains the original behaviour and returns one Quiver artist.
        mode='filtered' uses the filtered fields and returns one Quiver artist.
        mode='both' returns (raw_artist, filtered_artist), drawing raw vectors
        underneath in raw_color (default grey), and filtered vectors in color
        (default C0). Both layers share one scale, even when scale is automatic.
        Run postprocess() before requesting filtered data.

        streamlines=True adds streamlines for the displayed field(s), without
        changing the quiver return value. Each returned Quiver then exposes its
        StreamplotSet as .streamlines. streamline_options is a dictionary of
        Matplotlib streamplot settings; color='speed' uses velocity magnitude.
        In both mode, raw streamlines stay raw_color. Missing vectors remain
        masked; a regular grid with at least two rows/columns is required.
        Streamline plots use equal pixel aspect. Default quiver directions are
        preserved over upper-origin images; explicit angles='xy' uses the data
        components directly for both artists. Remaining kwargs go to quiver.
        """
        if not isinstance(streamlines, (bool, np.bool_)):
            raise TypeError('streamlines must be Boolean.')
        if streamline_options is not None and not isinstance(streamline_options, dict):
            raise TypeError('streamline_options must be a dictionary or None.')
        if streamline_options is not None and not streamlines:
            raise ValueError('Set streamlines=True when supplying streamline_options.')
        if mode not in ('raw', 'filtered', 'both'):
            raise ValueError("mode must be 'raw', 'filtered' or 'both'.")
        if mode != 'raw' and self.vx_filtered is None:
            raise ValueError('No filtered field is available. Run postprocess() first.')
        if ax is None:
            ax = plt.axes()
        def add_streamlines(artist, vx, vy, raw_layer=False):
            if streamlines:
                from .postprocess import _plot_streamlines
                options = dict(streamline_options or {})
                options.setdefault('density', 1.0)
                options.setdefault('linewidth', 0.5)
                options.setdefault('color', kwargs.get('color', 'C0'))
                for name in ('cmap', 'norm'):
                    if name in kwargs:
                        options.setdefault(name, kwargs[name])
                if raw_layer:
                    # Match the comparison's constant-colour raw arrows even
                    # when the filtered streamlines are coloured by speed.
                    options['color'] = raw_color
                artist.streamlines = _plot_streamlines(
                    ax, self.x, self.y, vx, vy,
                    quiver_angles=artist.angles, **options,
                )
            return artist

        if mode == 'raw':
            artist = ax.quiver(self.x, self.y, self.vx, self.vy, **kwargs)
            return add_streamlines(artist, self.vx, self.vy)
        filtered_options = dict(kwargs)
        filtered_options.setdefault('color', 'C0')
        if mode == 'filtered':
            artist = ax.quiver(self.x, self.y, self.vx_filtered, self.vy_filtered, **filtered_options)
            return add_streamlines(artist, self.vx_filtered, self.vy_filtered)
        raw_options = dict(kwargs)
        raw_options['color'] = raw_color
        raw_options['label'] = 'Raw'
        raw_artist = ax.quiver(self.x, self.y, self.vx, self.vy, **raw_options)
        # Keep raw vectors a constant colour even if a colour array was supplied.
        raw_artist.set_array(None)
        raw_artist.set_facecolor(raw_color)
        add_streamlines(raw_artist, self.vx, self.vy, raw_layer=True)
        if kwargs.get('scale') is None:
            # Matplotlib computes its automatic scale on the first draw. Reuse
            # that scale so the overlay does not compare differently sized arrows.
            speed = np.hypot(self.vx, self.vy)
            if np.any(np.isfinite(speed) & (speed > 0)):
                ax.figure.canvas.draw()
            else:
                # Empty or zero fields have no useful automatic arrow scale.
                raw_artist.scale = 1.0
            filtered_options['scale'] = raw_artist.scale
        filtered_options.setdefault('label', 'Filtered')
        filtered_artist = ax.quiver(
            self.x, self.y, self.vx_filtered, self.vy_filtered, **filtered_options,
        )
        add_streamlines(filtered_artist, self.vx_filtered, self.vy_filtered)
        return raw_artist, filtered_artist
