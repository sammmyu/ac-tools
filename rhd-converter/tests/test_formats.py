from pathlib import Path

import numpy as np
import pytest

from acrhd import formats as F
from acrhd.paths import ac_root

AC = ac_root() / 'content'
CAR = AC / 'cars' / 'renault_sport_megane_rs_trophy_2012'
E92 = AC / 'cars' / 'bmw_m3_e92_s1'       # a Kunos car: some of its animations are in the older matrix layout
KN5 = sorted(CAR.glob('*.kn5')) + sorted(E92.glob('*.kn5')) + sorted(AC.glob('driver/driver_no_HANS.kn5'))


@pytest.mark.parametrize('p', KN5, ids=lambda p: p.name)
def test_kn5_roundtrip(p):
    assert F.kn5_bytes(F.read_kn5(p)) == p.read_bytes()


def test_kn5_trailer(tmp_path):
    """Bytes after the node tree stop a strict read; a lenient one keeps them and writes them back."""
    src = E92 / 'collider.kn5'
    if not src.is_file():
        pytest.skip('needs the game')
    p = tmp_path / 'tagged.kn5'
    p.write_bytes(src.read_bytes() + b'SOME_TOOLS_TAG')
    with pytest.raises(AssertionError, match='14 leftover bytes'):
        F.read_kn5(p)
    k = F.read_kn5(p, strict=False)
    assert k.trailer == b'SOME_TOOLS_TAG' and F.kn5_bytes(k) == p.read_bytes()
    assert F.read_kn5(src, strict=False).trailer == b''
    assert F.kn5_bytes(F.read_car_kn5(p)) == p.read_bytes(), 'a car with a short tag converts, and keeps the tag'
    p.write_bytes(src.read_bytes() + bytes(4096))
    with pytest.raises(AssertionError, match='meshes are locked'):
        F.read_car_kn5(p)


@pytest.mark.parametrize('p', sorted(CAR.glob('animations/*.ksanim')) + sorted(E92.glob('animations/*.ksanim')),
                         ids=lambda p: f'{p.parent.parent.name[:3]}-{p.name}')
def test_ksanim_roundtrip(p):
    a = F.read_ksanim(p)
    assert F.ksanim_bytes(a) == p.read_bytes()
    for _, fr in a.tracks:
        m = F.track_mats(a, fr)
        assert m.shape[1:] == (4, 4) and np.allclose(m[:, :, 3], [0, 0, 0, 1], atol=1e-6)
        assert np.allclose(F.track_mats(a, F.mats_track(a, m)), m, atol=1e-5)
        if a.version == 2:  # frame layout: unit quaternion first, scale last
            assert np.allclose(np.linalg.norm(fr['q'], axis=1), 1, atol=1e-3)


def test_knh_roundtrip():
    p = CAR / 'driver_base_pos.knh'
    assert F.knh_bytes(F.read_knh(p)) == p.read_bytes()
