"""Resolution-independent spectra used by optional parameter reconstruction.

Frequency is in radians/frame and spatial wavenumbers in radians/pixel. The
measured powers, normalisation, threshold and selected bins never use a trial
or nominal resolution. Metres enter only when evaluating a trial forward model.
"""
import numpy as np
from iwave import spectral, LazySpectrumArray


def axes_for(dimensions):
    """Return the actual FFT-bin coordinates, using the package's time sign."""
    nt, ny, nx = dimensions
    return (2*np.pi*np.fft.fftfreq(nt)[:(nt+1)//2],
            2*np.pi*np.fft.fftshift(np.fft.fftfreq(ny)),
            2*np.pi*np.fft.fftshift(np.fft.fftfreq(nx)))


def prepare_power(power, threshold):
    """Normalise each frequency slice and return data, full power and fixed mask.

    Keep complete pre-threshold power for uncertainty propagation. Remove DC and
    the zero spatial-wavenumber column; neither can identify velocity. Unlike the
    legacy preprocessing, there is no speed cone expressed in metres/second.
    """
    power = np.asarray(power, dtype=float)
    if power.ndim != 4 or not np.all(np.isfinite(power)) or np.any(power < 0):
        raise ValueError('Power must be a finite nonnegative (window, frequency, y, x) array.')
    average = np.mean(power, axis=(-2, -1), keepdims=True)
    full = np.divide(power, average, out=np.zeros_like(power), where=average > 0)
    mask = full >= threshold*np.mean(full, axis=1, keepdims=True)
    mask[:, 0] = False
    mask[:, :, full.shape[-2]//2, full.shape[-1]//2] = False
    return np.where(mask, full, 0.), full, mask


class ParameterSpectrumArray:
    """Read raw powers through the edition's FFT backend, then preprocess once.

    Video requests remain lazy and chunked. The integrated edition's _power
    method retains its accepted gathered-input FFT path and reusable workspace;
    no new FFT implementation or extra transform is introduced here.
    """
    def __init__(self, owner, power=None, n_averages=None, n_effective=None):
        self.dimensions = tuple(owner.spectrum_dims)
        self.axes = axes_for(self.dimensions)
        self.threshold = float(owner.spectrum_threshold)
        if not np.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError('spectrum_threshold must be finite and nonnegative.')
        self.time_size, self.time_overlap = owner.time_size, owner.time_overlap
        if (not isinstance(self.time_size,(int,np.integer)) or self.time_size < 2
                or not isinstance(self.time_overlap,(int,np.integer))
                or not 0 <= self.time_overlap < self.time_size):
            raise ValueError('Require integer time_size >= 2 and 0 <= time_overlap < time_size.')
        self.power = None if power is None else np.array(power, dtype=float, copy=True)
        self.n_effective = n_effective
        if n_effective is not None and (not np.isfinite(n_effective) or n_effective <= 0):
            raise ValueError('n_effective must be positive.')
        if power is not None:
            expected = tuple(len(a) for a in self.axes)
            if self.power.ndim != 4 or self.power.shape[1:] != expected:
                raise ValueError('Power shape must match time_size and window_size.')
            if not np.all(np.isfinite(self.power)) or np.any(self.power < 0):
                raise ValueError('Supply full finite nonnegative bin powers, before any masking.')
            self.windows = self.raw_source = None
            self.n_averages = 1 if n_averages is None else n_averages
        else:
            self.windows = owner.windows
            if self.windows is None:
                raise ValueError('Load images or supply full powers with set_nondimensional_spectrum().')
            self.n_averages = (self.windows.shape[1]-self.time_size)//(self.time_size-self.time_overlap)+1
            if self.n_averages < 1:
                raise ValueError('The video is shorter than time_size.')
            # Construction sets up geometry only. Its physical preprocessing is
            # deliberately never called; only the raw FFT-power method is used.
            self.raw_source = LazySpectrumArray(
                self.windows, self.time_size, self.time_overlap,
                self.axes[0], self.axes[2], self.axes[1], threshold=self.threshold)
        if (not isinstance(self.n_averages, (int, np.integer)) or self.n_averages < 1):
            raise ValueError('n_averages must be a positive integer.')

    def __len__(self):
        return len(self.power) if self.power is not None else len(self.windows)

    @property
    def shape(self):
        return (len(self), *(len(a) for a in self.axes))

    def get_with_spectral_context(self, selection):
        """Return fitting power and noise context from the same FFT calculation."""
        scalar = isinstance(selection, (int, np.integer))
        if scalar:
            if selection < 0:
                selection += len(self)
            if not 0 <= selection < len(self):
                raise IndexError('Spectrum index is outside the window grid.')
            selection = slice(selection, selection+1)
        if self.power is not None:
            raw = self.power[selection]
        elif hasattr(self.raw_source, '_power'):
            raw = self.raw_source._power(selection)
        else:
            # Base and HNM-only editions use their unchanged ordinary FFT path.
            windows = self.windows[selection]
            raw = spectral.sliding_window_spectrum(
                windows[:, :, ::-1, :], self.time_size, self.time_overlap)
        processed, full, mask = prepare_power(raw, self.threshold)
        contexts = [dict(normalized_spectrum=full[i], mask=mask[i],
                         n_averages=self.n_averages, n_effective=self.n_effective,
                         time_size=self.time_size, time_overlap=self.time_overlap,
                         source='nondimensional_full_power_before_threshold')
                    for i in range(len(processed))]
        return (processed[0], contexts[0]) if scalar else (processed, contexts)

    def __getitem__(self, selection):
        return self.get_with_spectral_context(selection)[0]


def set_power(owner, power, *, n_averages=1, n_effective=None):
    """Explicitly mark cached full bin powers as independent of resolution.

    Do not pass old speed-masked spectra: discarded information cannot be
    reconstructed. Five-dimensional input may specify (rows, columns, f, y, x).
    Four-dimensional input uses existing window coordinates or one row by default.
    """
    power = np.asarray(power)
    shape = power.shape[:2] if power.ndim == 5 else None
    if shape is not None:
        power = power.reshape((-1, *power.shape[2:]))
    source = ParameterSpectrumArray(owner, power, n_averages, n_effective)
    x, y = getattr(owner, 'x', None), getattr(owner, 'y', None)
    if shape is not None or x is None or y is None:
        rows, cols = shape if shape is not None else (1, len(source))
        owner.x = owner.window_size[1]/2 + np.arange(cols)*(owner.window_size[1]-owner.overlap[1])
        owner.y = owner.window_size[0]/2 + np.arange(rows)*(owner.window_size[0]-owner.overlap[0])
    if len(owner.x)*len(owner.y) != len(source):
        raise ValueError('Window-coordinate count does not match the supplied powers.')
    owner._spectrum = source
    return source
