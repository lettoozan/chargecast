from chargecast.drift import _demo_current, drift_report


def test_no_drift_on_same_distribution(small_data):
    # random split: both halves come from the same distribution
    shuffled = small_data.sample(frac=1, random_state=0)
    half = len(shuffled) // 2
    a, b = shuffled.iloc[:half], shuffled.iloc[half:]
    assert not drift_report(a, b).drift.any()


def test_heat_wave_is_detected(small_data):
    report = drift_report(small_data, _demo_current())
    assert report.set_index("feature").loc["temperature", "drift"]
