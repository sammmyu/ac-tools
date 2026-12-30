"""Tests run against a real car from an Assetto Corsa install and skip when it is not there.

Set ACAERO_TEST_CAR to a car folder to use a different one.
"""
import os
from pathlib import Path

import pytest
from acrhd.paths import ac_root

DEFAULT_CAR = ac_root() / 'content' / 'cars' / 'bmw_m3_e92_s1'


@pytest.fixture(scope='session')
def car_dir():
    p = Path(os.environ.get('ACAERO_TEST_CAR', DEFAULT_CAR))
    if not p.is_dir():
        pytest.skip(f'test car not found: {p}')
    return p
