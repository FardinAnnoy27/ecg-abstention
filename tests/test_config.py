from ecgabs.config import (DS1, DS2, VAL_RECORDS, TRAIN_RECORDS, PACED_EXCLUDED,
                           MITBIH_SYM_TO_CLASS, INCART_SYM_TO_CLASS,
                           MATCH_TOL_S, MATCH_TOL_V1_S, AMENDMENT, DETECTOR)

def test_amendment_2_tolerance_is_locked():
    assert AMENDMENT == 2
    assert MATCH_TOL_S == 0.150
    assert MATCH_TOL_V1_S == 0.075
    assert DETECTOR == "xqrs"

def test_split_sizes_and_disjointness():
    assert len(DS1) == 22 and len(DS2) == 22
    assert set(DS1).isdisjoint(DS2)
    assert set(PACED_EXCLUDED).isdisjoint(set(DS1) | set(DS2))

def test_threshold_set_inside_ds1_and_train_excludes_it():
    assert set(VAL_RECORDS) <= set(DS1)
    assert set(TRAIN_RECORDS).isdisjoint(VAL_RECORDS)

def test_mapping_is_consistent():
    assert MITBIH_SYM_TO_CLASS["N"] == "N"
    assert INCART_SYM_TO_CLASS["B"] == "N"
    assert "n" not in INCART_SYM_TO_CLASS
    assert "Q" not in MITBIH_SYM_TO_CLASS
