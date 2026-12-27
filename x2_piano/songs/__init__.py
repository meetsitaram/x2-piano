"""Songs as text: melody as note:beats, left hand as chord:beats. '|' is only for reading.

    notes("jingle_bells")   ->  [Note(hand, key, on, off)], seconds, sorted by time
"""
from dataclasses import dataclass

CHORDS = {"C": ("c3", "g3"), "F": ("c3", "f3"), "G": ("d3", "g3")}
SONGS = {"jingle_bells": dict(bpm=80, melody="""
    e5:1 e5:1 e5:2 | e5:1 e5:1 e5:2 | e5:1 g5:1 c5:1.5 d5:.5 | e5:4 | f5:1 f5:1 f5:1.5 f5:.5 | f5:1 e5:1 e5:1 e5:.5 e5:.5 | e5:1 d5:1 d5:1 e5:1 | d5:2 g5:2 |
    e5:1 e5:1 e5:2 | e5:1 e5:1 e5:2 | e5:1 g5:1 c5:1.5 d5:.5 | e5:4 | f5:1 f5:1 f5:1.5 f5:.5 | f5:1 e5:1 e5:1 e5:.5 e5:.5 | g5:1 g5:1 f5:1 d5:1 | c5:4""",
    left="C:2 C:2 | C:2 C:2 | C:2 C:2 | C:2 C:2 | F:2 F:2 | C:2 C:2 | G:2 G:2 | G:2 G:2 | C:2 C:2 | C:2 C:2 | C:2 C:2 | C:2 C:2 | F:2 F:2 | C:2 C:2 | G:2 G:2 | C:4")}


@dataclass(frozen=True)
class Note:
    hand: str
    key: str
    on: float           # when it should sound, s
    off: float          # latest moment to hold it: a key has to come up before it can sound again


def notes(song="jingle_bells", bpm=None, hands=("right", "left"), start=1.0):
    s, out = SONGS[song], []
    beat = 60.0 / (bpm or s["bpm"])
    for hand, text in (("right", s["melody"]), ("left", s["left"])):
        t = start
        for x in text.replace("|", " ").split() if hand in hands else ():
            name, beats = x.split(":")
            n = float(beats) * beat
            for key in ((name,) if hand == "right" else CHORDS[name]):
                out.append(Note(hand, key, t, t + max(0.45 * n, min(0.85 * n, n - 0.16))))
            t += n
    return sorted(out, key=lambda n: (n.on, n.hand, n.key))
