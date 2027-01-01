"""A car's preview pictures (skins/<skin>/preview.jpg), drawn again by Content Manager once the car looks different.

Content Manager does the drawing: this only asks it to, through the acmanager:// link it registers in Windows. It
works on after the tool that asked has finished, so the car's own pictures are kept in its backup first
(acrhd.layers), for undo to put back.
"""
import os
from pathlib import Path
from urllib.parse import quote

from . import layers
from .paths import ac_root

STYLE = 'Kunos'     # Content Manager's built-in style, framed like the game's own pictures; unasked, it may use an off-centre camera
SENT = ('Content Manager is redrawing the preview pictures. Let it finish before changing or undoing anything on this car.')


def link(car_dir):
    """What Content Manager is asked with: every enabled skin of this car."""
    return f'acmanager://tool/update-car-preview?car={quote(Path(car_dir).name, safe="")}&preset={STYLE}'


def has_content_manager():
    """Whether anything on this PC answers acmanager:// links."""
    try:
        import winreg
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, r'acmanager\shell\open\command'))
        return True
    except (ImportError, OSError):
        return False


def open_link(url):
    os.startfile(url)


def update(car_dir):
    """Keep the car's own pictures if it was changed in place, then have all of them drawn again. Returns a line to
    show. The pictures are an extra, so a reason they cannot be drawn is told and not raised."""
    car = Path(car_dir)
    try:
        assert car.resolve().parent == (ac_root() / 'content' / 'cars').resolve(), 'this car is not in the game\'s cars folder'
        assert has_content_manager(), 'Content Manager is not set up to open acmanager links on this PC'
        layers.keep_pictures(car)
        open_link(link(car))
    except (AssertionError, OSError) as e:
        return f'Preview pictures not updated: {e}'
    return SENT
