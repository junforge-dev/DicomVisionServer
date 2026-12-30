"""CT table suppression must be a display-only, positive selection."""
import numpy as np
import pytest

from app.services.viewer_service import viewer_service


@pytest.mark.parametrize("support", [False, True])
def test_filter_never_uses_the_largest_high_density_core_as_the_body(support):
    z, y, x = np.ogrid[:201, :112, :128]
    body = ((x - 64) / 36)**2 + ((y - 42) / 29)**2 + ((z - 100) / 86)**2 <= 1
    core = ((x - 54) / 12)**2 + ((y - 41) / 12)**2 + ((z - 81) / 52)**2 <= 1
    core |= ((x - 81) / 7)**2 + ((y - 42) / 9)**2 + ((z - 125) / 40)**2 <= 1
    v = np.where(body, np.where(core, 750, 42), -1024).astype(np.float32)
    for cx, cy, cz, r in ((13, 10, 28, 5), (105, 80, 151, 7), (112, 12, 178, 4)):
        v[(x - cx)**2 + (y - cy)**2 + (z - cz)**2 <= r*r] = 750.
    v[5, 4, 2] = np.nan
    expected = v.copy()
    if support:
        v[5:196, 98:105, 4:124] = 58.
    before = v.copy()
    v.flags.writeable = False
    shown = viewer_service._remove_bed_from_render_volume(v)
    np.testing.assert_array_equal(shown, expected)
    np.testing.assert_array_equal(before, v)
