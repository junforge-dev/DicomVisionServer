import math

import numpy as np
import pytest

from app.services.ramp_qa import measure_ramp


@pytest.mark.parametrize("direction,spacing", [("x", .13), ("y", .2)])
@pytest.mark.parametrize("method", ["half_height", "gaussian"])
def test_known_one_mm_wire_ramp(direction, spacing, method):
    sigma = 1 / math.tan(math.radians(23)) / math.sqrt(8 * math.log(2))
    distance = (np.arange(101) - 50.3) * spacing
    line = 70 + 1000 * np.exp(-.5 * (distance / sigma)**2)
    image = np.tile(line, (5, 1))
    if direction == "y":
        image = image.T
    r = measure_ramp(image, (.13, .2), direction, method, 23)
    assert r.thickness_mm == pytest.approx(1, rel=.008)
    assert r.spacing_mm == spacing
    assert r.method == method
    assert r.warnings == []
    if method == "gaussian":
        np.testing.assert_allclose(np.array(r.fitted_profile) + r.background, line, atol=.02)


@pytest.mark.parametrize("method", ["half_height", "gaussian"])
def test_cut_off_peak_has_no_width_even_when_fit_requested(method):
    r = measure_ramp(np.arange(16.)[None,:], (.5,.8), "x", method, 23)
    assert r.fwhm_mm is None and r.thickness_mm is None
    assert r.method == "half_height" and r.fitted_profile is None
    assert "missing-crossing" in r.warnings


def test_two_lobes_do_not_bridge_the_dip():
    profile = np.array([0,0,0,1,4,8,10,8,4,3,6,5,1,0,0,0])
    r = measure_ramp(profile[None,:], (.2,.8), "x", "half_height", 45)
    assert r.fwhm_mm == pytest.approx(.7)
    assert r.thickness_mm == pytest.approx(.7)
    assert "multiple-lobes" in r.warnings


@pytest.mark.parametrize("roi", [np.ones((3,7)), np.ones((1,10)), np.full((2,10),np.nan)])
def test_unusable_profile_is_rejected(roi):
    with pytest.raises(ValueError):
        measure_ramp(roi, (1,1), "x", "half_height", 23)
