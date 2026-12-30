"""Exact agreement with the per-volume PET auto-window contract."""

import numpy as np
import pytest

from app.services.pet_quantification import (
    PetLinearMapping,
    PetQuantificationContext,
    PetUnitOption,
    apply_pet_mapping,
    derive_pet_auto_range,
)
from app.services.viewer.shared import PetAutoWindows


def _context():
    mappings = {
        unit: PetLinearMapping(scale, offset, unit, "synthetic")
        for unit, scale, offset in [
            ("source", 1., 0.), ("SUVbw", .0014, 0.), ("kBqml", .001, 0.),
            ("SUL", 1.3, 0.), ("SUVbsa", .0037, -3.), ("offset", .001, 3.),
        ]
    }
    return PetQuantificationContext(
        "BQML", "Bq/ml", None, mappings, tuple(PetUnitOption(k, k, True) for k in mappings)
    )


def _check(raw):
    context = _context()
    before = raw.tobytes()
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ranges = PetAutoWindows().resolve(raw, context)
        for unit, mapping in context.mappings.items():
            expected = derive_pet_auto_range(apply_pet_mapping(raw, mapping), unit)
            # Exact binary doubles. A one-bit discrepancy can change a rendered colour.
            assert np.asarray(ranges[unit], "<f8").tobytes() == np.asarray(expected, "<f8").tobytes(), (
                unit, raw.shape, ranges[unit], expected,
            )
    assert raw.tobytes() == before


@pytest.mark.parametrize("size", [1, 2, 3, 17, 100, 101, 200, 201, 202, 401, 1001, 65_537])
def test_positive_ranks_around_integer_and_half_positions(size):
    rng = np.random.default_rng(size)
    values = rng.uniform(.001, 1_500_000, size=size).astype(np.float32)
    _check(np.concatenate((values, np.zeros(110), [np.nan])).astype(np.float32)[::-1])


@pytest.mark.parametrize("values", [
    [], [0], [-0., 0., 0.], [-3, -1], [-4, 0, 1, 17, 20000],
    [np.nan, -np.inf, np.inf], [np.nan, 0, 20000], [np.finfo(np.float32).smallest_subnormal, 1., 20000],
    [np.finfo(np.float32).tiny, np.finfo(np.float32).tiny * 2], [1., np.finfo(np.float32).max],
    [0.] * 715 + [20000., 20000.], [3.] * 201, [0., 1., 1000000., 1e17],
])
def test_ranks_unusable_or_degenerate(values):
    _check(np.asarray(values, dtype=np.float32))


def test_large_positive_grids_only_map_endpoints_for_other_proportional_units(monkeypatch):
    from app.services.viewer import shared

    raw = np.arange(1, 10001, dtype=np.float32)
    mapped = []

    def observe(values, mapping):
        if mapping.offset == 0 and mapping.scale != 1:
            mapped.append(values.size)
        return apply_pet_mapping(values, mapping)

    monkeypatch.setattr(shared, "apply_pet_mapping", observe)
    _check(raw)
    assert len(mapped) == 3 and max(mapped) <= 4
