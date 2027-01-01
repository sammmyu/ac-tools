"""The wheels on their own: no car needed."""
import numpy as np
import pytest

from acwheels import mesh as M
from acwheels import wheels as W

FITS = {'split_mesh': [W.Fit(.119, -.115, .0755, .0605, .120, face=.0945), W.Fit(.133, -.131, .058, .0485, .120, face=.082)],
        'ten_spoke': [W.Fit(.1215, -.1205, .070, .0405, .1143)],
        'six_spoke': [W.Fit(.119, -.115, .0755, .0605, .120), W.Fit(.133, -.131, .058, .0485, .120)]}
CASES = [(n, f) for n, fs in FITS.items() for f in fs]


@pytest.fixture(scope='module', params=CASES, ids=lambda c: f'{c[0]}-{c[1].lip}')
def built(request):
    name, f = request.param
    return name, f, W.WHEELS[name](f, W.NEAR)


def test_stays_in_its_space(built):
    """Nothing reaches past the rim's faces or edge, and nothing but the hub comes nearer the car than the spokes may."""
    _, f, w = built
    pos = np.vstack([p for part in (w.centre, w.rim) for v in part.values() for p, _ in v])
    r = np.hypot(pos[:, 0], pos[:, 1])
    assert pos[:, 2].max() <= f.lip + 1e-6 and pos[:, 2].min() >= f.inner - 1e-6 and r.max() <= W.FLANGE_R + 1e-6
    caliper = (r > .085) & (r < .190)
    assert pos[caliper, 2].min() >= f.back - 1e-6


@pytest.mark.parametrize('outline,openings', [(W.split_mesh_outline, 20), (W.ten_spoke_outline, 10), (W.six_spoke_outline, 6)])
def test_openings(outline, openings):
    loops = M.contours(outline, .225, .003)
    assert len(loops) == openings + 1                           # and the outer edge
    area = [np.cross(np.c_[a, a[:, :1] * 0], np.c_[np.roll(a, -1, 0), a[:, :1] * 0])[:, 2].sum() / 2 for a in loops]
    assert sum(x > 0 for x in area) == 1                        # metal on the left: openings run the other way


def test_face_covers_the_metal():
    """The triangles over the front are exactly the metal's area: no gaps in thin spokes, none across an opening."""
    for outline in (W.split_mesh_outline, W.ten_spoke_outline, W.six_spoke_outline):
        for d in (W.NEAR, W.MID, W.FAR):
            loops = M.contours(outline, .225, d.step)
            want = sum((a[:, 0] * np.roll(a[:, 1], -1) - a[:, 1] * np.roll(a[:, 0], -1)).sum() / 2 for a in loops)
            p, t = M.fill(loops, outline, 0.0, d.spacing)
            e1, e2 = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
            got = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / 2
            assert got == pytest.approx(want, rel=.012), d.name


def test_lower_detail_is_lighter(built):
    name, f, w = built
    count = lambda w: sum(len(t) for part in (w.centre, w.rim) for v in part.values() for _, t in v)
    near, mid, far = count(w), count(W.WHEELS[name](f, W.MID)), count(W.WHEELS[name](f, W.FAR))
    assert near < 50000 and mid < near / 5 and far < mid


@pytest.mark.parametrize('clear', [.232, W.ROOM + .0127])
@pytest.mark.parametrize('name', sorted(W.WHEELS))
def test_bigger_size_clears_bigger_brakes(name, clear):
    """19 inch round a 229 mm caliper, and round the biggest it takes: the rim's edge is an inch further out and its inside clears, all the way to the spokes."""
    f = W.Fit(.129, -.124, .073, .034, .120, 19, clear, .097)
    for d in (W.NEAR, W.MID, W.FAR):
        w = W.make(name, f, d)
        pos = np.vstack([p for part in (w.centre, w.rim) for v in part.values() for p, _ in v])
        r, h = np.hypot(pos[:, 0], pos[:, 1]), pos[:, 2]
        small = W.make(name, W.Fit(.129, -.124, .073, .034, .120, face=.097), d)
        edge = max(np.hypot(p[:, 0], p[:, 1]).max() for part in (small.centre, small.rim) for v in part.values() for p, _ in v)
        assert r.max() == pytest.approx(edge + .0127, abs=1e-6)
        assert r[(h > f.inner + .012) & (h < f.back - .002) & (r > .090)].min() >= f.clear - 1e-6, d.name


def test_finishes():
    """The same wheel in another colour: same shape, no trace of the first colour, and a colour it lacks is refused."""
    f = FITS['six_spoke'][0]
    bronze, white = (W.make('six_spoke', f, W.MID, c) for c in ('bronze', 'white'))
    assert 'white' not in bronze.centre | bronze.rim and 'bronze' not in white.centre | white.rim
    for a, b in ((bronze.centre['bronze'], white.centre['white']), (bronze.rim['bronze'], white.rim['white'])):
        assert all(np.array_equal(p, q) for (p, _), (q, _) in zip(a, b, strict=True))
    assert 'bronze' in W.make('six_spoke', f, W.MID).centre
    with pytest.raises(AssertionError, match='does not come in'):
        W.make('ten_spoke', FITS['ten_spoke'][0], W.MID, 'white')


@pytest.mark.parametrize('name', sorted(W.WHEELS))
def test_has_something_to_blur(name):
    """A car that swaps its rims for a blurred disc at speed would otherwise lose the wheel's centre."""
    w = W.make(name, FITS[name][0], W.FAR)
    assert len(w.blur) > 3 and w.blur[-1][1] > .19 and max(h for h, _ in w.blur) < FITS[name][0].lip
