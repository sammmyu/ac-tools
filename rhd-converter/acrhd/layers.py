"""Changes made to a car folder itself, shared by every tool that makes them.

A car changed in place keeps its original files in <car>/.actools_backup. What each tool did to it is one layer
there: a name and that tool's settings. Whenever a layer is put on, changed or taken off, the car is made again
from the originals with every layer it should carry, always in the same order. So one tool never buries or undoes
another's work, and taking the last layer off leaves the folder byte for byte as it came.
"""
import importlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from . import acd

BACKUP, MANIFEST = '.actools_backup', 'manifest.json'
LEGACY = '.acaero_backup'       # what acaero called it while it was the only tool changing cars in place
# layer -> where its function lives ('module:function', or the function itself), in the order layers go onto a car:
# parts first, so the aero is worked out for the car as the parts leave it, and wheels last, over the
# model as the aero leaves it. It is called as fn(state, settings, say), changes the state and returns a report.
LAYERS = {'parts': 'acparts.build:replay', 'aero': 'acaero.build:replay', 'wheels': 'acwheels.build:replay'}


@dataclass
class State:
    """A car on its way to being written. Every layer changes this in memory, and only then is the folder touched."""
    car: Path                                       # the car folder
    source: Path                                    # where its original files are: the backup, or the folder itself
    files: acd.Data                                 # its data files, as the layers so far leave them
    created: frozenset = frozenset()                # files in the folder that an earlier change added to the car
    extra: dict = field(default_factory=dict)       # any other file to write: path relative to the folder -> bytes

    def original(self, rel):
        """Where a file other than data is as the car came, or None if the car did not come with it."""
        kept = self.source / rel                    # in the backup only if a layer replaced it
        if kept.is_file():
            return kept
        return self.car / rel if rel not in self.created and (self.car / rel).is_file() else None

    def read(self, rel):
        """A file other than data as the layers so far leave it. A layer that rewrites a file another may have
        rewritten reads it here, not from the folder."""
        if rel in self.extra:
            return self.extra[rel]
        p = self.original(rel)
        assert p, f'{self.car.name} has no {rel}'
        return p.read_bytes()


def _manifest(car_dir):
    """(backup folder, its manifest) of a car changed in place, or (None, None). A backup without its manifest
    was never finished, so it is not trusted."""
    for name in (BACKUP, LEGACY):
        p = Path(car_dir) / name / MANIFEST
        if p.is_file():
            m = json.loads(p.read_text('utf-8'))
            if 'layers' not in m:       # acaero's own, from before layers: one kit, and models the only other files
                m = dict(files=m['models'], created=[], packed=m['packed'], folder=m['folder'], layers={'aero': m['kit']})
            return p.parent, m
    return None, None


def originals(car_dir):
    """Where the car's files are as they were before anything was changed in place: its backup, if it has one."""
    return _manifest(car_dir)[0] or Path(car_dir)


def applied(car_dir):
    """The layers on this car, name -> settings, in the order they go on. Empty for a car that is as it came."""
    m = _manifest(car_dir)[1]
    return {n: m['layers'][n] for n in _ordered(m['layers'])} if m else {}


def _ordered(layers):
    unknown = sorted(set(layers) - set(LAYERS))
    assert not unknown, f'unknown layers {unknown}: this tool knows {list(LAYERS)}'
    return [n for n in LAYERS if n in layers]


def _function(name):
    where = LAYERS[name]
    if callable(where):
        return where
    module, fn = where.split(':')
    try:
        return getattr(importlib.import_module(module), fn)
    except ImportError as e:
        raise AssertionError(f'this car carries {name} changes, and {module.split(".")[0]}, the tool that makes them, '
                             'is not installed here, so the car cannot be made again with them') from e


def restore(car_dir):
    """Put a car changed in place back exactly as it came and remove its backup. True if it had been changed."""
    car = Path(car_dir)
    backup, m = _manifest(car)
    if m:
        for rel in m['files']:
            shutil.copy2(backup / rel, car / rel)
        for rel in m['created']:
            (car / rel).unlink(missing_ok=True)
        if m['packed']:
            shutil.copy2(backup / 'data.acd', car / 'data.acd')
        if (car / 'data').is_dir():
            shutil.rmtree(car / 'data')             # also drops the data files a layer added
        if m['folder']:
            shutil.copytree(backup / 'data', car / 'data')
        (backup / MANIFEST).unlink()                # first, so a half-removed backup is never taken for a whole one
    for name in (BACKUP, LEGACY):                   # and one that was never finished: nothing was changed yet
        if (car / name).is_dir():
            shutil.rmtree(car / name)
    return m is not None


def _start(car):
    """The car as it came, ready for its layers."""
    source, m = _manifest(car)
    source = source or car
    return State(car, source, acd.load_data(source, folder_name=car.name), frozenset(m['created'] if m else ()))


def below(car_dir, name, say=lambda *a: None):
    """The car as the layers that go on before this one leave it, worked out in memory: nothing is written. For a tool
    that shows a car before it changes it."""
    car = Path(car_dir)
    assert car.is_dir(), f'{car} is not a car folder'
    state, on = _start(car), applied(car)
    for n in list(LAYERS)[:list(LAYERS).index(name)]:
        if n in on:
            _function(n)(state, on[n], say)
    return state


def _rebuild(car_dir, layers, say):
    car = Path(car_dir)
    assert car.is_dir(), f'{car} is not a car folder'
    if not layers:
        restore(car)
        return {}
    state = _start(car)
    reports = {name: _function(name)(state, layers[name], say) for name in _ordered(layers)}

    # nothing has been written so far: a layer that cannot be made leaves the car as it was. From here the folder
    # goes back to its originals, those about to be replaced are kept, and only then are the new files written.
    restore(car)
    backup = car / BACKUP
    backup.mkdir()
    packed, folder = (car / 'data.acd').is_file(), (car / 'data').is_dir()
    kept = sorted(rel for rel in state.extra if (car / rel).is_file())
    for rel in kept:
        (backup / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(car / rel, backup / rel)
    if packed:
        shutil.copy2(car / 'data.acd', backup / 'data.acd')
    if folder:
        shutil.copytree(car / 'data', backup / 'data')
    # written last: a backup without its manifest is not trusted, so a crash before here leaves the car untouched
    (backup / MANIFEST).write_text(json.dumps(dict(
        files=kept, created=sorted(set(state.extra) - set(kept)), packed=packed, folder=folder,
        layers={n: layers[n] for n in reports}), indent=1), 'utf-8')

    for rel, data in state.extra.items():
        (car / rel).parent.mkdir(parents=True, exist_ok=True)
        (car / rel).write_bytes(data)
    if packed:                                      # the game reads this one; the folder name, and so the key, is unchanged
        acd.write_acd(car / 'data.acd', state.files, car.name)
    if folder or not packed:
        acd.save_data(car, state.files)
    return reports


def apply(car_dir, name, settings, say=print):
    """Put a layer on the car, or change the one it carries, and make the car again from its originals with every
    layer it has. The settings must survive JSON. Returns each layer's report, by name."""
    assert name in LAYERS, f'unknown layer {name!r}: this tool knows {list(LAYERS)}'
    return _rebuild(car_dir, {**applied(car_dir), name: settings}, say)


def remove(car_dir, name, say=print):
    """Take one layer off and leave the others on; with none left the car is exactly as it came. True if it had it."""
    layers = applied(car_dir)
    had = layers.pop(name, None) is not None
    if had or not layers:
        _rebuild(car_dir, layers, say)
    return had


def unchange(car_dir, copy):
    """Make a copy of a car folder the car as it came, data aside: put back the files that were changed in place
    and drop the ones that were added. For a tool building a new car from one that carries layers."""
    backup, m = _manifest(car_dir)
    for rel in m['files'] if m else ():
        shutil.copy2(backup / rel, Path(copy) / rel)
    for rel in m['created'] if m else ():
        (Path(copy) / rel).unlink(missing_ok=True)
