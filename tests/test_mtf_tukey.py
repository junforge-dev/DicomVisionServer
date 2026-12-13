import numpy as np
import pytest

from app.services.mtf import MtfAnalyzer


def bead(size=129):
    y,x=np.mgrid[:size,:size]-size//2
    return 200+.12*x-.04*y+1000*np.exp(-.5*((x/2)**2+(y/3)**2))


def test_physical_axes_and_real_context_agree_without_switching_peak():
    image=bead()
    full=MtfAnalyzer.analyze_roi(image,spacing_xy=(.4,.7),method='tukey_fft')
    assert full.mtf50_w==pytest.approx(.2342,abs=.0002)
    assert full.mtf50_h==pytest.approx(.0892,abs=.0002)
    roi=image[44:85,44:85]
    with pytest.raises(ValueError,match='background'):
        MtfAnalyzer.analyze_roi(roi,method='tukey_fft')
    image[100,65]+=4000
    cropped=MtfAnalyzer.analyze_roi(roi,spacing_xy=(.4,.7),method='tukey_fft',context=(image,44,44))
    np.testing.assert_allclose(cropped.values_w,full.values_w,atol=1e-10)
    assert cropped.center_x==20 and cropped.center_y==20
    assert any(w.code=='tukey-expanded' for w in cropped.quality_warnings)


def test_incomplete_real_background_and_wrong_selected_source_are_rejected():
    image=bead()
    roi=image[44:85,44:85]
    with pytest.raises(ValueError,match='background'):
        MtfAnalyzer.analyze_roi(roi,method='tukey_fft',context=(roi,0,0))
    with pytest.raises(ValueError,match='outside'):
        MtfAnalyzer.analyze_roi(image,method='tukey_fft',source_bounds=(0,0,4,4))


@pytest.mark.parametrize("mass",[.5,-.25])
def test_signed_one_sided_tail_expands_only_horizontal_context(mass):
    x=np.arange(-256,257)
    core=np.exp(-x**2/4.5)
    kernel=np.exp(-np.arange(257)/12.)
    spread=core+mass*np.convolve(core,kernel/kernel.sum())[:x.size]
    psf=np.outer(core[232:281],spread)
    pixels=100+2000*psf
    top,left=17,249
    result=MtfAnalyzer.analyze_roi(pixels[top:top+15,left:left+15],spacing_xy=(.1,.23),
                                  method="tukey_fft",context=(pixels,top,left))
    assert result.center_x==result.center_y==7
    assert result.support_xy[0]>result.support_xy[1]*2
    for profile,spacing,frequencies,mtf in ((spread,.1,result.frequencies_w,result.values_w),
                                            (psf.sum(axis=1),.23,result.frequencies_h,result.values_h)):
        phase=np.outer(frequencies,spacing*np.arange(len(profile)))
        truth=np.abs(np.exp(-2j*np.pi*phase)@profile)/profile.sum()
        np.testing.assert_allclose(mtf,truth,atol=.006)


@pytest.mark.parametrize("method", ["tukey_fft", "gaussian"])
def test_weighted_radial_fft_budget_checked_before_allocation(method, monkeypatch):
    from app.services import mtf

    # Force a small budget to exercise the same guarded calculation on both
    # direct Tukey and automatic Gaussian fallback, without allocating a large FFT.
    monkeypatch.setattr(mtf, "MAX_WEIGHTED_FFT_POINTS", 1024)
    x = np.arange(-64, 65) / 2
    profile = (2 - x*x) * np.exp(-.5*x*x)
    image = 80 + 1000 * np.outer(profile, profile)
    monkeypatch.setattr(np.fft, "fft2", lambda *a, **kw: pytest.fail("FFT allocated before budget check"))
    with pytest.raises(ValueError, match="supported FFT grid"):
        MtfAnalyzer.analyze_roi(image, method=method)
