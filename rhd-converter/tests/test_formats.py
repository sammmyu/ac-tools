from pathlib import Path

import numpy as np
import pytest

from acrhd import formats as F

AC = Path(r'D:\Steam Games HDD\steamapps\common\assettocorsa\content')
CAR = AC / 'cars' / 'renault_sport_megane_rs_trophy_2012'
KN5 = sorted(CAR.glob('*.kn5')) + [AC / 'driver' / 'driver_no_HANS.kn5']


@pytest.mark.parametrize('p', KN5, ids=lambda p: p.name)
def test_kn5_roundtrip(p):
    assert F.kn5_bytes(F.read_kn5(p)) == p.read_bytes()


@pytest.mark.parametrize('p', sorted(CAR.glob('animations/*.ksanim')), ids=lambda p: p.name)
def test_ksanim_roundtrip(p):
    a = F.read_ksanim(p)
    assert F.ksanim_bytes(a) == p.read_bytes()
    for _, fr in a.tracks:  # frame layout: unit quaternion first, scale last
        assert np.allclose(np.linalg.norm(fr['q'], axis=1), 1, atol=1e-3)
        m = F.frames_to_mats(fr)
        assert np.allclose(F.frames_to_mats(F.mats_to_frames(m)), m, atol=1e-5)


def test_knh_roundtrip():
    p = CAR / 'driver_base_pos.knh'
    assert F.knh_bytes(F.read_knh(p)) == p.read_bytes()
