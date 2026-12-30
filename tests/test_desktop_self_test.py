from app.services.desktop_self_test import run_self_test


def test_offline_release_decoder_checks():
    result = run_self_test()
    assert result["ok"] is True
    assert result["jpegLsRoundtripSamples"] == 1024
    assert result["segRoundtripVoxels"] == 16
    errors = result["htj2kMaxAbsErrors"]
    assert errors["1.2.840.10008.1.2.4.201"] == 0
    assert errors["1.2.840.10008.1.2.4.202"] == 0
    assert 0 < errors["1.2.840.10008.1.2.4.203"] <= 4
