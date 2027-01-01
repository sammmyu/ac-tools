"""Tyre sizes typed by hand: what a size means, and what fitting it does to a compound's numbers.

A wider tyre does not simply grip more. Each part of it carries less of the car, and a tyre grips better the less
it is loaded, so its grip at any load is the grip the narrower tyre had at a smaller one. How much smaller was
measured on the game's own cars, and what that is worth comes from the compound's own grip-against-load numbers."""
import re
from dataclasses import dataclass

from .car import fmt, ini, num, setv

# 262 compounds of the game's cars (and a few named like them) that are wider at the rear than the front: the load
# at which grip is the same goes up with width to this power. The middle half of them lie between 0.44 and 1.08.
WIDTH_LOAD = 0.73
# on the same cars, the inertia of a wheel with its tyre goes up with width x radius squared to this power
WIDTH_INERTIA = 0.56
INCH = 25.4
FORMS = 'write it like 265/35R18, or 265/645R18 for a race tyre sized by its diameter'


@dataclass(frozen=True)
class Size:
    text: str           # as tyre makers write it
    width: float        # mm
    rim: float          # inches
    diameter: float     # mm


def parse(typed):
    """The size somebody typed, however they spaced it."""
    m = re.fullmatch(r'\s*(\d{3})\s*[/\- ]\s*(\d{2,3})\s*[/\- ]?\s*(?:Z?R)?\s*(\d{2})\s*', str(typed), re.IGNORECASE)
    assert m, f'"{typed}" is not a tyre size: {FORMS}'
    width, second, rim = (int(g) for g in m.groups())
    diameter = second if len(m[2]) == 3 else rim * INCH + 2 * width * second / 100
    wall = (diameter - rim * INCH) / 2
    assert 125 <= width <= 405 and 10 <= rim <= 24 and 15 <= wall <= 200, f'"{typed}" is not a size a car tyre comes in: {FORMS}'
    return Size(f'{width}/{m[2]}R{rim}', width, rim, diameter)


def own_size(section, known=None):
    """The size a compound has as the car came: the catalogue's where it knows it, else read from the data, where
    the rim is given one inch over its nominal size, as the game's own cars have it."""
    if known:
        return parse(known)
    width, diameter = 1000 * num(section.get('WIDTH')), 2000 * num(section.get('RADIUS'))
    rim = round(2000 * num(section.get('RIM_RADIUS')) / INCH) - 1
    assert width > 0 and diameter > 0, 'the car\'s tyres have no width or radius in its data to work from'
    aspect = 5 * round(20 * (diameter - rim * INCH) / 2 / width)
    return Size(f'{width:.0f}/{aspect}R{rim}', width, rim, diameter)


def load_share(new, old):
    """How much more load the new size carries for the same grip."""
    return (new.width / old.width) ** WIDTH_LOAD


def resize(t, sec, new, old):
    """A compound's section with the new size's width, radii, inertia and grip against load. Grip tables are in
    files of their own, so the caller scales those."""
    own = ini(t)[sec]
    radius = new.diameter / 2000
    values = dict(WIDTH=num(own.get('WIDTH')) + (new.width - old.width) / 1000, RADIUS=radius)
    if 'RIM_RADIUS' in own:
        values['RIM_RADIUS'] = num(own['RIM_RADIUS']) + (new.rim - old.rim) * INCH / 2000
        assert values['RIM_RADIUS'] < radius - 0.005, f'{new.text} leaves no sidewall between the rim and the road'
    if 'ANGULAR_INERTIA' in own:
        spin = (new.width / old.width) * (new.diameter / old.diameter) ** 2
        values['ANGULAR_INERTIA'] = num(own['ANGULAR_INERTIA']) * spin ** WIDTH_INERTIA
    more = load_share(new, old)
    if num(own.get('FZ0')):         # the load the grip numbers are for
        values['FZ0'] = num(own['FZ0']) * more
    else:                           # or what each step of load costs, on a car without one
        values.update({k: num(own[k]) / more for k in ('DY1', 'DX1') if k in own})
    for key, v in values.items():
        t = setv(t, sec, key, fmt(v, 5))
    return t
