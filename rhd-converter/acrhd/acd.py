"""A car's physics data: the packed data.acd, or the unpacked data/ folder."""
import struct
from pathlib import Path

import numpy as np


class Data(dict):
    """File name -> bytes. Names are kept as stored but found whatever their case, as the game does."""
    header = b''        # the optional 8 bytes some data.acd files start with

    def _key(self, name):
        if dict.__contains__(self, name):
            return name
        low = name.lower()
        return next((k for k in self if k.lower() == low), name)

    def __getitem__(self, name):
        return dict.__getitem__(self, self._key(name))

    def __setitem__(self, name, value):
        dict.__setitem__(self, self._key(name), value)

    def __contains__(self, name):
        return dict.__contains__(self, self._key(name))

    def get(self, name, default=None):
        return dict.get(self, self._key(name), default)

    def copy(self):
        out = Data(self)
        out.header = self.header
        return out


def _i32(v):
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def _div(a, b):
    """Integer division that truncates towards zero, as the game's does."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _mod(a, b):
    return a - _div(a, b) * b


def make_key(folder_name):
    """The data.acd cipher key: eight numbers worked out from the car's folder name with 32-bit arithmetic."""
    s = [ord(c) for c in folder_name.lower()]
    n = len(s)
    k1 = sum(s)
    k2 = 0
    for i in range(0, n - 1, 2):
        k2 = _i32(_i32(s[i] * k2) - s[i + 1])
    k3 = 0
    for i in range(1, n - 3, 3):
        k3 = _i32(-0x1b - s[i - 1] + _div(_i32(s[i] * k3), s[i + 1] + 0x1b))
    k4 = 0x1683 - sum(s[1:])
    k5 = 0x42
    for i in range(1, n - 4, 4):
        k5 = _i32(_i32((s[i - 1] + 0xf) * _i32((s[i] + 0xf) * k5)) + 0x16)
    k6 = 0x65 - sum(s[0:max(n - 2, 0):2])
    k7 = 0xab
    for i in range(0, n - 2, 2):
        k7 = _mod(k7, s[i])
    k8 = 0xab
    for i in range(0, n - 1):
        k8 = _div(k8, s[i]) + s[i + 1]
    return '-'.join(str((_mod(k, 256) + 256) % 256) for k in (k1, k2, k3, k4, k5, k6, k7, k8))


def _key_bytes(folder_name, size):
    return np.resize(np.frombuffer(make_key(folder_name).encode('ascii'), 'u1'), size)


def read_acd(path, folder_name=None):
    """Unpack a data.acd. The key comes from the folder the car was packed in: pass folder_name if it was renamed since."""
    path = Path(path)
    name_for_key = folder_name or path.resolve().parent.name
    d = path.read_bytes()
    files, o = Data(), 0
    if len(d) >= 8 and struct.unpack_from('<i', d, 0)[0] == -1111:
        files.header, o = d[:8], 8
    while o < len(d):
        n, = struct.unpack_from('<i', d, o)
        name = d[o + 4:o + 4 + n].decode('latin-1')
        size, = struct.unpack_from('<i', d, o + 4 + n)
        o += 8 + n
        assert 0 <= n < 1024 and 0 <= size and o + size * 4 <= len(d), f'{path} is not a data.acd'
        enc = np.frombuffer(d, 'u1', size * 4, o)[::4]      # one byte per 32-bit slot
        dict.__setitem__(files, name, (enc - _key_bytes(name_for_key, size)).astype('u1').tobytes())
        o += size * 4
    return files


def write_acd(path, files, folder_name):
    """Pack files into a data.acd that the game will read from a car folder called folder_name."""
    out = [getattr(files, 'header', b'')]
    for name, data in files.items():
        nb = name.encode('latin-1')
        enc = (np.frombuffer(data, 'u1') + _key_bytes(folder_name, len(data))).astype('u1')
        out += [struct.pack('<i', len(nb)), nb, struct.pack('<i', len(data)), enc.astype('<u4').tobytes()]
    Path(path).write_bytes(b''.join(out))


def _is_text(b):
    a = np.frombuffer(b, 'u1')
    return len(a) > 0 and np.mean((a >= 32) | (a == 9) | (a == 10) | (a == 13)) > 0.97


def load_data(car_dir, folder_name=None):
    """A car's data files, from data.acd when there is one (the game prefers it), else from the data/ folder."""
    car_dir = Path(car_dir)
    acd = car_dir / 'data.acd'
    if acd.is_file():
        files = read_acd(acd, folder_name)
        if 'car.ini' not in files or not _is_text(files['car.ini']):
            raise ValueError(
                f'{acd} does not decrypt with the key for "{folder_name or car_dir.resolve().name}". The car folder was '
                'probably renamed after it was packed: pass the original folder name as folder_name.')
        return files
    folder = car_dir / 'data'
    if not folder.is_dir():
        raise FileNotFoundError(f'{car_dir} has neither data.acd nor a data folder')
    return Data({p.name: p.read_bytes() for p in sorted(folder.iterdir()) if p.is_file()})


def save_data(car_dir, files):
    """Write the files as an unpacked data/ folder."""
    folder = Path(car_dir) / 'data'
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)
