"""Run blip.lua over a telemetry recording and report what it would have done on every gear change.

    python auto-blip/tests/replay.py [recording.act]     the last session driven if no file is given

Needs lupa (a Lua runtime) and aero-kit. The engine is a simple model, free of the wheels while the clutch is
down; its two rates were read off an E46 M3 recording, so the revs it reports are an estimate.
"""
import sys
from pathlib import Path

import numpy as np
from acaero import telemetry
from acrhd import acd
from acrhd.paths import ac_root
from lupa.luajit21 import LuaRuntime

FPS = 60
RISE, FALL = 13500, 2400        # rpm per second with the throttle open and shut


def main(path=None, clutch_up=1, quiet=False):
    run = telemetry.read_dump(path or telemetry.live_dump())
    gears = telemetry._ini(acd.Data(acd.load_data(ac_root() / 'content' / 'cars' / run.car))['drivetrain.ini'])['GEARS']
    lua = LuaRuntime()
    ratios = {n: float(gears[f'GEAR_{n}']) for n in range(1, int(gears['COUNT']) + 1)}
    limiter = 8000
    blip = lua.execute((Path(__file__).parent.parent / 'AutoBlip' / 'blip.lua').read_text()).new(lua.table_from(ratios), limiter)

    hz = run.rate('GEAR')
    at = np.arange(0, run.seconds - 1, 1 / FPS) * hz
    ch = {k: np.interp(at, np.arange(len(run.get(k))), run.get(k)) for k in ('THROTTLE', 'BRAKE', 'CLUTCH', 'RPMS', 'SPEED')}
    gear = np.round(run.get('GEAR')).astype(int)[at.astype(int)]
    down = ch['CLUTCH'] / 100
    rpm, gas, pending = 0.0, np.zeros(len(at)), 0.0
    revs, needs = np.zeros(len(at)), {}
    for i in range(len(at)):
        if down[i] > 0.5:       # the throttle asked for a frame ago, and the driver's own left out
            rpm = min(limiter, rpm + (pending * RISE - (1 - pending) * FALL) / FPS)
        else:
            rpm = ch['RPMS'][i]
        revs[i] = rpm
        pending = gas[i] = blip.update(blip, 1 / FPS, lua.table(
            gear=int(gear[i]), clutch=clutch_up + (1 - 2 * clutch_up) * down[i], gas=ch['THROTTLE'][i] / 100,
            brake=ch['BRAKE'][i] / 100, rpm=float(rpm), speed=float(ch['SPEED'][i] * 3.6)))

    # every stretch with the clutch down that starts in one gear and ends in another
    rows, i = [], 1
    while i < len(at):
        if down[i] > 0.5 >= down[i - 1]:
            j = i
            while j < len(at) - 1 and down[j] > 0.5:
                j += 1
            a, b = gear[i - 1], next((g for g in gear[j:j + FPS // 2] if g), 0)
            if a > 0 and b > 0:
                need = ch['RPMS'][i - 1] * ratios[b] / ratios[a] * ch['SPEED'][j] / max(1, ch['SPEED'][i - 1])
                rows.append((at[i] / hz, a, b, gas[i:j].max(), revs[j - 1], min(need, limiter), ch['BRAKE'][i], ch['RPMS'][i:j][-1]))
            i = j
        i += 1
    if not quiet:
        for t, a, b, g, got, need, brake, was in rows:
            if b < a:
                print(f'{t:6.1f}s {a}>{b} brake {brake:3.0f}%  throttle {100 * g:3.0f}%  revs {got:5.0f} of {need:5.0f} ({got - need:+5.0f}), was {was - need:+5.0f}')
    lower, other = [r for r in rows if r[2] < r[1]], [r for r in rows if r[2] >= r[1]]
    print(f'clutch up reads {clutch_up}: {sum(r[3] > 0 for r in lower)} of {len(lower)} downshifts blipped, '
          f'{sum(r[3] > 0 for r in other)} of {len(other)} other clutch presses, '
          f'throttle with the clutch up: {gas[down <= 0.5].max():.2f}')
    print(f'  median revs short of the lower gear: {np.median([r[5] - r[4] for r in lower]):.0f}, as driven {np.median([r[5] - r[7] for r in lower]):.0f}')
    return rows


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else None
    main(path)
    main(path, clutch_up=0, quiet=True)
