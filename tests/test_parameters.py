"""Two focused checks for the optional parameter path and its public results."""
import importlib.util
import matplotlib.pyplot as plt
import numpy as np
import pytest

from iwave import Iwave, dispersion
from iwave.parameter_spectra import ParameterSpectrumArray, axes_for
from iwave.parameters import ParameterProblem, EquifinalityWarning, ExponentialPlaceholderWarning


def test_nondimensional_spectrum_and_profile():
    """Nominal calibration must not affect measured spectra; placeholder is exact."""
    images = np.random.default_rng(1).integers(0,255,(32,8,8),dtype=np.uint8)
    spectra = []
    for resolution in (.02,.06):
        iw = Iwave(resolution=resolution,window_size=(8,8),time_size=16,time_overlap=8,
                   fps=20,imgs=images)
        source = ParameterSpectrumArray(iw)
        data, context = source.get_with_spectral_context(0)
        spectra.append(data)
        assert context['n_averages'] == 3
        assert not context['mask'][0].any()
    assert np.array_equal(*spectra)
    _,qy,qx = axes_for((64,8,8))
    linear = dispersion.dispersion(qy/.03,qx/.03,(.1,.45),.4,.85)
    exponential = dispersion.dispersion(qy/.03,qx/.03,(.1,.45),.4,.85,profile_shape='exponential')
    for actual,expected in zip(exponential,linear):
        assert np.array_equal(actual,expected)


def test_parameter_fit_and_transect():
    """Check recovery, staged free parameters, joint bounds and automatic panels."""
    iw = Iwave(resolution=.03,window_size=(8,8),time_size=64,fps=20,smax=1.)
    axes = axes_for(iw.spectrum_dims)
    config = dict(fps=20.,smax=1.,free=dict(resolution=True,depth=False,alpha=False),
                  fixed=dict(resolution=.03,depth=.4,alpha=.85),
                  bounds=dict(resolution=(.02,.05),depth=(.4,.4),alpha=(.85,.85),vx=(-1,1),vy=(-1,1)),
                  gauss_width=.5,profile_shape='linear',waves=True,turbulence=True)
    problem = ParameterProblem(np.ones((32,8,8)),axes,config)
    truth = dict(resolution=.03,depth=.4,alpha=.85,vx=.45,vy=.1)
    power = problem.template(problem.encode(truth))[None]
    iw.set_nondimensional_spectrum(power,n_averages=11,n_effective=8.)
    iw.velocimetry(depth=.4,estimate_resolution=True,resolution_bounds=(.02,.05),
                   de_options=dict(gauss_width=.5,penalty_weight=0,
                                   scipy_options=dict(seed=4,popsize=8,maxiter=300)),
                   calculate_spectral_uncertainty=True,parameter_options={'workers':1},progress=False)
    assert np.allclose(iw.vx,.45,atol=.02) and np.allclose(iw.vy,.1,atol=.02)
    assert np.allclose(iw.resolution_map,.03,atol=.002)
    assert iw.resolution == .03  # Fitted values never overwrite the calibration.
    assert iw.spectral_uncertainty.valid[0,0]
    assert np.isfinite(iw.spectral_uncertainty.resolution_bounds).all()
    assert iw.spectral_uncertainty.details[0,0]['physical_order'] == ['vy','vx','depth','resolution','alpha']
    figure,panels = iw.plot_transect(row=0)
    assert len(panels) == 4  # vx, vy, reconstructed resolution, quality
    plt.close(figure)
    with pytest.raises(ValueError,match='metric'):
        iw.plot_transect(row=0,distance_units='m')
    # A short all-parameter run checks scheduling and warnings, not identifiability.
    with pytest.warns((EquifinalityWarning,ExponentialPlaceholderWarning)):
        iw.velocimetry(depth=.4,estimate_depth=True,dmin=.2,dmax=.8,estimate_alpha=True,
                       estimate_resolution=True,resolution_bounds=(.02,.05),profile_shape='exponential',
                       de_options=dict(penalty_weight=.7,gauss_width=.5,
                                       scipy_options=dict(seed=2,maxiter=8,popsize=4)),
                       parameter_options={'workers':1},progress=False)
    first,last = iw.sampling_metadata[0,0]['stages']
    assert first['parameters'] == ['image_vy','image_vx','log_resolution'] and first['penalty'] == .7
    assert last['parameters'] == ['image_vy','image_vx','log_resolution','log_depth','alpha']
    assert last['penalty'] == 0
    figure,panels = iw.plot_transect(row=0)
    assert len(panels) == 6
    plt.close(figure)
    if importlib.util.find_spec('iwave.parameter_hough') is not None:
        iw.velocimetry(method='HNM',depth=.4,estimate_resolution=True,resolution_bounds=(.02,.05),
                       hnm_options=dict(gauss_width=.5,velocity_step=.03,resolution_samples=5,n_candidates=6,
                                        maxfev=1000,peak_height=.02,peak_prominence=.02,min_ridges=4,
                                        candidate_separation=.05),
                       calculate_spectral_uncertainty=True,parameter_options={'workers':1},progress=False)
        assert np.allclose(iw.vx,.45,atol=.02) and np.allclose(iw.resolution_map,.03,atol=.002)
        assert iw.sampling_metadata[0,0]['stages'][0]['parameters'] == ['image_vy','image_vx','log_resolution']
        assert all(stage['stage']=='NM' for stage in iw.sampling_metadata[0,0]['stages'][1:])
        assert iw.spectral_uncertainty.valid[0,0]
