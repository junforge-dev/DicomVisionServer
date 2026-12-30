import numpy as np

from app.services.representative_slice_selector import (
    build_representative_sample_indexes,
    score_representative_pixels,
)


def test_representative_sample_indexes_are_bounded_and_include_edges() -> None:
    indexes = build_representative_sample_indexes(200, sample_limit=10)

    assert len(indexes) == 10
    assert indexes[0] == 0
    assert indexes[-1] == 199
    assert indexes == sorted(set(indexes))


def test_representative_score_prefers_content_over_blank_background() -> None:
    blank = np.full((16, 16), -1000.0, dtype=np.float32)
    content = blank.copy()
    content[4:12, 4:12] = 180.0

    assert score_representative_pixels(content) > score_representative_pixels(blank)


def test_integer_ct_scoring_avoids_repartitioning_full_frames(monkeypatch) -> None:
    rng = np.random.default_rng(3401)
    pixels = rng.integers(-1024, 1901, size=(512, 512)).astype(np.float32)
    pixels[:50, :] = -1000
    initial = pixels.copy()
    expected = score_representative_pixels(pixels)
    original = np.percentile

    def traced(values, *args, **kwargs):
        assert values.size < 65536, "Should use the exact intensity counts for integer planes"
        return original(values, *args, **kwargs)

    monkeypatch.setattr(np, "percentile", traced)
    pixels.flags.writeable = False
    assert score_representative_pixels(pixels) == expected > 0
    np.testing.assert_array_equal(initial, pixels)


def test_representative_count_path_matches_linear_percentiles_and_selection() -> None:
    from app.services import representative_slice_selector as selector

    rng = np.random.default_rng(440)
    expected, scores = [], []
    # Include odd counts, zero or one foreground sample, a half-value border
    # median, a wide intensity range, and non-contiguous source views.
    for shape in [(257, 257), (256, 320), (287, 431)]:
        flat = np.zeros(shape, dtype=np.float32)
        single = flat.copy()
        single[120, 130] = 255
        examples = [flat, single]
        for low, high in [(-1024, 2500), (0, 256), (0, 257), (-32768, 32768), (0, 65536)]:
            image = rng.integers(low, high, size=shape).astype(np.float32)
            border = np.full(shape, low, dtype=np.float32)
            border[-1, :] += 1
            border[:, 0] += 1
            border[2:-2, 2:-2] = image[2:-2, 2:-2]
            examples.extend((image.T, border[::-1]))
        for image in examples:
            original = image.copy()
            old = selector._score_sample_values(image)
            new = score_representative_pixels(image)
            assert new == old
            np.testing.assert_array_equal(image, original)
            expected.append(old)
            scores.append(new)
    assert np.argmax(scores) == np.argmax(expected)


def test_fractional_and_nonfinite_values_remain_on_the_sample_path(monkeypatch) -> None:
    from app.services import representative_slice_selector as selector

    samples = np.arange(512 * 256, dtype=np.float32).reshape((512, 256)) % 256
    real_score = selector._score_sample_values
    calls = []

    def observe(pixels):
        calls.append(pixels.shape)
        return real_score(pixels)

    monkeypatch.setattr(selector, "_score_sample_values", observe)
    for value in (123.5, np.nan, np.inf, -np.inf, 2**24, -1e12):
        samples[100, 101] = value
        assert score_representative_pixels(samples) == real_score(samples)
    assert calls == [samples.shape] * 6
