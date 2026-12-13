import math

import numpy as np
import pytest

from app.services.mtf import MtfAnalyzer


def test_gaussian_lsf_fit_is_analytic_and_not_a_radial_or_equivalent_curve():
    y,x = np.mgrid[-40:41,-40:41]
    image = 75 + 1300*np.exp(-.5*(((x-.3)/2)**2+((y+.4)/3)**2))
    r = MtfAnalyzer.analyze_roi(image, spacing_xy=(.4,.7), method="gaussian", check_stability=True)
    assert r.actual_method == "gaussian"
    assert r.sensitivity is None
    assert r.mtf50 is None and r.mtf10 is None and not r.values.size
    for sigma,freq,response,threshold,width in [
        (.8,r.frequencies_w,r.values_w,r.mtf50_w,r.fwhm_w),
        (2.1,r.frequencies_h,r.values_h,r.mtf50_h,r.fwhm_h)]:
        # The four-pass discrete fit agrees with analytic truth to 0.2%.
        np.testing.assert_allclose(response,np.exp(-2*(math.pi*sigma*freq)**2),atol=.002)
        assert threshold == pytest.approx(math.sqrt(math.log(2)/2)/(math.pi*sigma),rel=.002)
        assert width == pytest.approx(2*math.sqrt(2*math.log(2))*sigma,rel=.002)
    # Independent VoxPlane result for the same off-center, anisotropic profile.
    assert (r.fwhm_w,r.fwhm_h) == pytest.approx((1.8864736193110425,4.945343657240941),abs=1e-10)


def test_nyquist_is_direction_specific_and_never_extrapolated():
    y,x=np.mgrid[-20:21,-20:21]
    r=MtfAnalyzer.analyze_roi(20+800*np.exp(-.5*((x/.32)**2+(y/2)**2)),method="gaussian")
    assert r.actual_method=="gaussian"
    assert r.mtf10_w is None and r.mtf10_h is not None
    codes={w.code for w in r.quality_warnings}
    assert "mtf10-w-beyond-nyquist" in codes and "mtf10-beyond-nyquist" not in codes


def test_switch_requires_a_connected_lobe_above_the_noise_floor():
    from app.services.mtf_gaussian import has_negative_lobe
    profile=np.array([0,0,-6,-8,0,50,100,60,20,0,0],float)
    assert has_negative_lobe(profile,3,0)
    assert not has_negative_lobe(profile,3,4)
    profile[2]=0
    assert not has_negative_lobe(profile,3,0)


def test_sharp_kernel_falls_back_to_the_same_weighted_source():
    x = np.arange(-64,65)/2
    profile = (2-x*x)*np.exp(-.5*x*x)
    image = 80 + 1000*np.outer(profile,profile)
    crop = image[56:73,56:73]
    args = dict(spacing_xy=(.4,.7),context=(image,56,56))
    requested = MtfAnalyzer.analyze_roi(crop,method="gaussian",**args)
    weighted = MtfAnalyzer.analyze_roi(crop,method="tukey_fft",**args)
    assert requested.actual_method == "tukey_fft"
    fallback_comparison = MtfAnalyzer.analyze_roi(crop,method="gaussian",check_stability=True,**args)
    explicit_comparison = MtfAnalyzer.analyze_roi(crop,method="tukey_fft",check_stability=True,**args)
    assert len(fallback_comparison.sensitivity) == 4
    assert fallback_comparison.sensitivity == explicit_comparison.sensitivity
    np.testing.assert_array_equal(requested.values_w,weighted.values_w)
    np.testing.assert_array_equal(requested.values_h,weighted.values_h)
    assert requested.center_x == requested.center_y == 8
    codes = [w.code for w in requested.quality_warnings]
    assert "gaussian-fallback-w" in codes and "gaussian-fallback-h" in codes and "tukey-expanded" in codes
    with pytest.raises(ValueError,match="background"):
        MtfAnalyzer.analyze_roi(crop,method="gaussian")


@pytest.mark.parametrize("method", ["gaussian", "direct_fft"])
def test_unreliable_point_source_preserves_api_rejection(method):
    from fastapi import HTTPException
    from app.services.mtf_analysis_service import MtfAnalysisService

    y, x = np.indices((37, 37))
    weak = 2 * ((x + y) % 2) - 1 + np.exp(-((x - 18)**2 + (y - 18)**2) / 8)
    for image, code in ((weak, "mtf-snr-too-low"), (np.zeros_like(weak), "mtf-no-detectable-source")):
        with pytest.raises(ValueError) as error:
            MtfAnalyzer.analyze_roi(image, method=method)
        with pytest.raises(HTTPException) as reply:
            MtfAnalysisService._raise_value_error(error.value)
        assert reply.value.status_code == 422
        assert reply.value.detail["code"] == code
        assert "text." not in reply.value.detail["message"]


@pytest.mark.parametrize("method", ["gaussian", "direct_fft"])
def test_background_noise_warnings_for_measurable_source(method):
    y, x = np.indices((45, 45))
    point = 100 * np.exp(-.5 * (((x - 21.31) / 1.7)**2 + ((y - 20.74) / 2.1)**2))
    image = point + np.random.default_rng(2).normal(0, 17, point.shape)
    result = MtfAnalyzer.analyze_roi(image, spacing_xy=(.65, 1.1), method=method)
    assert {"low-snr", "nonuniform-background"} <= {w.code for w in result.quality_warnings}
