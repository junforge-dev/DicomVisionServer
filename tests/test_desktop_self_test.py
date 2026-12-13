from app.services.desktop_self_test import run_self_test


def test_offline_release_decoder_checks():
    result = run_self_test()
    assert result["ok"] is True
    assert result["jpegLsRoundtripSamples"] == 1024
    assert result["segRoundtripVoxels"] == 16
