"""The editor's tables of settings, checked without opening a window."""
from dataclasses import fields

from acaero.gui import NAMES, SPEC
from acaero.kit import Kit


def drop_downs():
    return [(kind, name, values) for kind, (title, rows) in SPEC.items() for name, label, *rest in rows
            if len(rest) == 1 for values in rest]


def test_every_setting_shown_exists_on_its_part():
    for kind, (title, rows) in SPEC.items():
        have = {f.name for f in fields(getattr(Kit(), kind))}
        assert {name for name, *rest in rows} <= have, kind


def test_every_drop_down_has_its_own_label_for_each_value():
    """Two settings may use the same word: the wing's 'cut' endplate is not the splitter's 'cut' underside."""
    assert len(drop_downs()) == len(NAMES) and len({name for kind, name, values in drop_downs()}) == len(NAMES)
    for kind, name, values in drop_downs():
        labels = [NAMES[name][v] for v in values]
        assert set(NAMES[name]) == set(values) and len(set(labels)) == len(labels), name
    assert NAMES['endplate']['cut'] == 'Cut corner' and 'bumper' in NAMES['underside']['cut']
