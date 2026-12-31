"""Finding the Assetto Corsa install, so no one's own paths are written into the repo."""
import json
import os
import re
from pathlib import Path

DEFAULT_STEAM = r'C:\Program Files (x86)\Steam'


def _steam_dir():
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Valve\Steam') as k:
            return Path(winreg.QueryValueEx(k, 'SteamPath')[0])
    except (ImportError, OSError):
        return Path(DEFAULT_STEAM)


def ac_root():
    """The assettocorsa folder: AC_ROOT if set, else looked up in Steam's libraries.

    Returns the default location when the game is not found, so callers can report or skip.
    """
    if os.environ.get('AC_ROOT'):
        return Path(os.environ['AC_ROOT'])
    steam = _steam_dir()
    libraries = [steam]
    vdf = steam / 'steamapps' / 'libraryfolders.vdf'
    if vdf.is_file():
        found = re.findall(r'"path"\s+"((?:[^"\\]|\\.)*)"', vdf.read_text('utf-8', errors='replace'))
        libraries += [Path(p.replace('\\\\', '\\')) for p in found]
    games = [lib / 'steamapps' / 'common' / 'assettocorsa' for lib in libraries]
    return next((g for g in games if g.is_dir()), games[0])


def load_config(path):
    """A car settings file, with its folders resolved against the game folder (absolute ones are kept)."""
    cfg = json.loads(Path(path).read_text('utf-8'))
    root = ac_root()
    for key in ('source', 'driver_dir'):
        cfg[key] = str(root / cfg[key])
    return cfg


def car_dir(car):
    """A car's folder, from its name (looked up in the game's cars folder) or a path to it."""
    p = Path(car)
    return p if p.is_dir() else ac_root() / 'content' / 'cars' / p.name
