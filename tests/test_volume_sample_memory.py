"""The 3D histogram uses the original C-order stride at every source precision."""
import math

import numpy as np
import pytest

from app.services import volume_render_config as config


@pytest.mark.parametrize("dtype", [np.int16, np.uint16, ">i2", np.float32, np.float64])
@pytest.mark.parametrize("layout", ["c", "transposed", "negative_stride"])
@pytest.mark.parametrize("limit", [17, 72, 503, 504, 505])
def test_sample_positions_and_rounding_match_full_float_conversion(monkeypatch, dtype, layout, limit):
    monkeypatch.setattr(config, "MAX_VOLUME_STATS_SAMPLES", limit)
    grid = np.arange(7 * 8 * 9).reshape(7, 8, 9)
    data = (grid * 61).astype(dtype)
    if data.dtype.kind == "f":
        data = data / 3 - 5100.875
        data.flat[[0, 7, 72, 250]] = [np.nan, np.inf, -np.inf, -0.]
        if dtype is np.float64:
            data.flat[1] = np.finfo(dtype).max
    if layout == "transposed":
        data = data.transpose(1, 0, 2)
    elif layout == "negative_stride":
        data = data[:, ::-1, ::-1]
    data.setflags(write=False)
    with np.errstate(over="ignore"):
        original = np.asarray(data, dtype=np.float32).ravel()[::math.ceil(data.size / limit)]
        expected = original[np.isfinite(original)]
        result = config._sample_finite_volume_values(data)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result.view(np.uint32), expected.view(np.uint32))


def test_large_integral_volume_is_sampled_before_promoting_to_float(monkeypatch):
    limit = 257
    monkeypatch.setattr(config, "MAX_VOLUME_STATS_SAMPLES", limit)
    volume = np.arange(16 * 64 * 32, dtype=np.int16).reshape(16, 64, 32)
    expected = volume.ravel()[::math.ceil(volume.size / limit)].astype(np.float32)
    conversions = []
    original = np.asarray

    def record(value, *args, **kwargs):
        array = original(value, *args, **kwargs)
        if array.dtype == np.float32:
            conversions.append(array.size)
        return array

    with monkeypatch.context() as context:
        context.setattr(np, "asarray", record)
        result = config._sample_finite_volume_values(volume)
    np.testing.assert_array_equal(result, expected)
    assert max(conversions, default=0) <= limit
