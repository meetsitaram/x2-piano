"""What was heard, and how well it fits the notes."""
from dataclasses import dataclass

import numpy as np

from .piano import KEYS, SILENT_DEPTH, SOUND_DEPTH


@dataclass
class Heard:
    key: str
    on: float
    off: float
    speed: float        # of the key while it sounds, m/s: what a touch-sensitive keyboard turns into loudness


class Ear:
    "listens to the keys during a simulation: call it after every physics step"

    def __init__(self, dt):
        self.dt, self.t = dt, 0.0
        self.down, self.last, self.start = np.zeros(61, bool), np.zeros(61), [None] * 61
        self.heard = []

    def __call__(self, depth, velocity):
        "both in metres at the front edge, + is down"
        self.t += self.dt
        new = ~self.down & (depth >= SOUND_DEPTH)
        for i in np.flatnonzero(new):
            self.start[i] = Heard(KEYS[i], self.t, np.inf, float(velocity[i]))
            self.heard.append(self.start[i])
        up = self.down & (depth < SILENT_DEPTH)
        for i in np.flatnonzero(up):
            self.start[i].off = self.t
        self.down = (self.down | new) & ~up
        return new


def score(notes, heard, delay=0.0, window=0.15, soft=0.10):
    """notes hit within +-window seconds, each heard note used once. delay: how late the whole performance may be (the audience cannot hear it).
    soft: below this key speed (m/s) a note counts as too soft (a value from piano studies, not measured on the real keyboard)"""
    left, hits, err = list(heard), [], []
    for n in sorted(notes, key=lambda n: n.on):
        c = [h for h in left if h.key == n.key and abs(h.on - delay - n.on) <= window]
        if c:
            h = min(c, key=lambda h: abs(h.on - delay - n.on))
            left.remove(h)
            hits.append(h)
            err.append(h.on - delay - n.on)
    return dict(notes=len(notes), hit=len(hits), wrong=len(left), loud_enough=sum(h.speed >= soft for h in hits),
                timing_ms=round(float(np.std(err)) * 1e3, 1) if err else None, key_speed_m_s=round(float(np.median([h.speed for h in hits])), 3) if hits else None,
                wrong_keys=[(h.key, round(h.on, 2)) for h in left])


def best_score(notes, heard):
    "score with the constant delay that fits best (0 to 0.4 s)"
    return max((dict(score(notes, heard, d), delay_ms=round(d * 1e3)) for d in np.arange(0, 0.41, 0.01)), key=lambda r: (r["hit"], -(r["timing_ms"] or 0)))
