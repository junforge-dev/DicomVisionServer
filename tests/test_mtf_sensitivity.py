import numpy as np
import pytest

from app.services.mtf import MtfAnalyzer


def sample():
    y,x=np.mgrid[-32:33,-32:33]
    return 80+1000*np.exp(-.5*((x/1.6)**2+(y/1.8)**2))+135*np.random.default_rng(7).normal(size=x.shape)


def test_variants_never_replace_the_reported_baseline():
    roi=sample()
    opts=dict(spacing_xy=(.1953,.1953),method="tukey_fft")
    plain=MtfAnalyzer.analyze_roi(roi,**opts)
    report=MtfAnalyzer.analyze_roi(roi,**opts,check_stability=True)
    assert plain.sensitivity is None
    np.testing.assert_array_equal(plain.values_w,report.values_w)
    assert plain.mtf10_w==report.mtf10_w==pytest.approx(1.0325223434691626)
    assert [s.variant for s in report.sensitivity]==["baseline110","window90","window100","background55"]
    assert max(s.w.mtf10 for s in report.sensitivity)==pytest.approx(1.2923795475004596)
    assert all(not axis.error for s in report.sensitivity for axis in (s.w,s.h))


def test_optional_background_failure_does_not_change_baseline(monkeypatch):
    from app.services import mtf_tukey

    original = mtf_tukey._source_fit
    extents = []

    def fit(*args):
        extents.append(args[-1])
        if args[-1] == 5.5:
            raise ValueError("no diagnostic background")
        return original(*args)

    monkeypatch.setattr(mtf_tukey, "_source_fit", fit)
    plain = MtfAnalyzer.analyze_roi(sample(), method="tukey_fft")
    assert 5.5 not in extents
    result = MtfAnalyzer.analyze_roi(sample(), method="tukey_fft", check_stability=True)
    assert result.mtf10_w == plain.mtf10_w
    assert [r.w.error for r in result.sensitivity] == [None, None, None, "background"]


def test_missing_crossing_and_invalid_spectrum_are_distinct():
    impulse = np.zeros(33)
    impulse[16] = 1
    missing = MtfAnalyzer._comparison_axis(impulse, 1)
    assert missing.mtf10 is None and missing.error is None
    assert MtfAnalyzer._comparison_axis(-impulse, 1).error == "spectrum"
