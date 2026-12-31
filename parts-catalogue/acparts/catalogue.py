"""The catalogue: what can be fitted, and what is known about each car, read from the JSON files beside this package.

A number in it is a real-world one (a spring rate in N/mm, a lap-time gap), never a value for the game's files, and
it says where it was published and how far to trust it. What a part does to a particular car is worked out from
these and from the car's own data when it is fitted."""
import json
from dataclasses import dataclass, field
from fnmatch import fnmatch
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).parent.parent / 'catalogue'
CATEGORIES = ('coilovers', 'anti_roll_bars', 'brake_pads', 'brake_kit', 'tyres', 'weight', 'power')
# how far a number can be trusted: a maker's own document, a dealer's listing or several owners agreeing, one
# owner's word, and this tool's own estimate
CONFIDENCE = ('high', 'medium', 'low', 'estimate')


def _check(node, sources, where):
    """Every number that says how far to trust it must use a known word and name a source the file lists."""
    if isinstance(node, dict):
        if 'confidence' in node:
            assert node['confidence'] in CONFIDENCE, f'{where}: confidence {node["confidence"]!r} is not one of {CONFIDENCE}'
            assert node.get('source') in sources, f'{where}: source {node.get("source")!r} is not listed in this file'
        for k, v in node.items():
            if k != 'sources':
                _check(v, sources, f'{where}.{k}')
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _check(v, sources, f'{where}[{i}]')


def _read(path):
    doc = json.loads(path.read_text('utf-8'))
    _check(doc, doc.get('sources', {}), path.name)
    return doc


@dataclass
class Catalogue:
    coilovers: dict
    anti_roll_bars: dict
    brake_pads: dict
    brake_kit: dict
    tyres: dict
    weight: dict
    power: dict
    cars: list = field(default_factory=list)

    def part(self, category, part_id):
        found = [p for p in getattr(self, category)['parts'] if p['id'] == part_id]
        assert found, f'the catalogue has no {category} part {part_id!r}'
        return found[0]

    def profile(self, car_name):
        """What the catalogue knows about this car's platform, or None. A car folder is matched by name, so a
        copy made from a known car (…_rhd, …_aero) is still that car."""
        low = car_name.lower()
        return next((c for c in self.cars if any(fnmatch(low, pat.lower()) for pat in c['cars'])), None)

    def source(self, doc, key):
        return doc.get('sources', {}).get(key, dict(title=key, url=''))


@lru_cache
def load(root=ROOT):
    root = Path(root)
    docs = {c: _read(root / f'{c}.json') for c in CATEGORIES}
    for c, doc in docs.items():
        assert doc['category'] == c, f'{c}.json says it is {doc["category"]!r}'
        ids = [p['id'] for p in doc.get('parts', ())]
        assert len(ids) == len(set(ids)), f'two {c} parts share an id'
    return Catalogue(cars=[_read(p) for p in sorted((root / 'cars').glob('*.json'))], **docs)
