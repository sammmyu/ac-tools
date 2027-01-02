import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import replaycams as rc  # noqa: E402

CAM = ('NAME=1\nPOSITION={} ,2 ,{}\nFORWARD=1 ,0 ,0\nUP=0 ,1 ,0\nIN_POINT={}\nOUT_POINT={}\nSPLINE=\n')


def circle(start=0., n=2000, r=500., bulge=0.):
    """A round lap. bulge pushes a tenth of it that far out, as a loop the other lap does not have."""
    a = start + np.linspace(0, 2 * np.pi, n, endpoint=False)
    near = np.abs((a / (2 * np.pi) - .5 + .5) % 1 - .5) < .05
    rr = r + np.where(near, bulge, 0)
    p = np.c_[rr * np.cos(a), np.zeros(n), rr * np.sin(a)]
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return rc.Line(p, along / along[-1], along[-1])


def cameras(n=10, r=520., turn=0.):
    out = []
    for i in range(n):
        a = 2 * np.pi * (i + .5) / n + turn
        x, z = r * np.cos(a), r * np.sin(a)
        out.append(rc.Camera(CAM.format(x, z, i / n, (i + 1) / n), i / n, (i + 1) / n, np.array([x, 2, z])))
    return out


def test_same_lap_is_left_as_it_is():
    cams, _ = rc.fit(circle(), [(circle(), cameras())])
    assert [c.start for c in cams] == pytest.approx([i / 10 for i in range(10)], abs=1e-3)
    assert [c.end for c in cams] == pytest.approx([(i + 1) / 10 for i in range(10)], abs=1e-3)


def test_another_start_line_splits_the_camera_it_falls_in():
    lap = circle(start=2 * np.pi * .25)
    cams, _ = rc.fit(lap, [(circle(), cameras())])
    assert len(cams) == 11 and all(c.start < c.end for c in cams)
    assert np.nanmax(rc.showing(lap, cams)) < 170 and not np.isnan(rc.showing(lap, cams)).any()


def test_a_stretch_the_first_source_lacks_comes_from_the_second():
    lap = circle(bulge=200)
    second = cameras(20, r=720)
    cams, used = rc.fit(lap, [(circle(), cameras()), (lap, second)])
    assert used[0] > 2000 and used[1] > 200
    assert not np.isnan(rc.showing(lap, cams)).any()
    assert sum(any(c.text == s.text for s in second) for c in cams) >= 1


def test_the_other_direction_is_not_the_same_road():
    back = circle()
    back.pos = back.pos[::-1].copy()
    assert np.isnan(rc.match(circle(), back)).all()


def test_camera_file_round_trip(tmp_path):
    f = tmp_path / 'c.ini'
    f.write_bytes(rc.write_cameras('TV 1', cameras()))
    name, cams = rc.read_cameras(f)
    assert name == 'TV 1' and len(cams) == 10 and rc.write_cameras(name, cams) == f.read_bytes()


def test_line_reader(tmp_path):
    f = tmp_path / 'l.ai'
    f.write_bytes(struct.pack('<4i', 7, 20, 0, 0) + b''.join(struct.pack('<4fi', i, 0, 0, i, i) for i in range(20)))
    line = rc.read_line(f)
    assert line.length == 19 and line.at[-1] == 1


def test_install_twice_update_and_restore(tmp_path):
    (tmp_path / 'gp').mkdir()
    a, new = tmp_path / 'gp/a.ini', tmp_path / 'gp/new.csv'
    a.write_bytes(b'mod 1')
    files = {'gp/a.ini': b'ours', 'gp/new.csv': b'crane'}
    assert rc.install(tmp_path, files) == (1, 2)
    assert rc.install(tmp_path, files) == (0, 0)                    # ours is not taken for an original
    a.write_bytes(b'mod 2')                                         # the mod was updated
    assert rc.install(tmp_path, files) == (1, 1)
    assert [p.read_bytes() for p in (tmp_path / rc.BACKUP / 'older').rglob('a.ini')] == [b'mod 1']
    assert rc.restore(tmp_path) == (['gp/a.ini', 'gp/new.csv'], [])
    assert a.read_bytes() == b'mod 2' and not new.exists()
    assert rc.install(tmp_path, files) == (0, 2)                    # and on again after putting it back


def test_restore_leaves_a_file_someone_else_changed(tmp_path):
    a = tmp_path / 'a.ini'
    a.write_bytes(b'mod')
    rc.install(tmp_path, {'a.ini': b'ours'})
    a.write_bytes(b'by hand')
    assert rc.restore(tmp_path) == ([], ['a.ini']) and a.read_bytes() == b'by hand'
