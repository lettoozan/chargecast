from chargecast.data import FEATURES, STATION_TYPES, TARGET, generate


def test_shape_and_columns(small_data):
    # 1 station per type x 3 types x 8760 hours in a non-leap year
    assert len(small_data) == 3 * 8760
    assert set(FEATURES + [TARGET]).issubset(small_data.columns)


def test_values_are_valid(small_data):
    assert (small_data[TARGET] >= 0).all()
    assert small_data["hour"].between(0, 23).all()
    assert set(small_data["station_type"]) == set(STATION_TYPES)
    assert not small_data[FEATURES].isna().any().any()


def test_same_seed_same_data():
    # reproducibility: the same seed must give identical data
    a = generate(n_stations_per_type=1, seed=5)
    b = generate(n_stations_per_type=1, seed=5)
    assert a.equals(b)
