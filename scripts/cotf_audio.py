"""
cotf_audio.py - music, voices and sound effects of Transformers: Call of the
Future (PS2)

All the game's audio is Sony PS-ADPCM ("VAG" data: 16-byte frames of 28
samples):

  D_AUDIO.BIN  music: 48 tracks (entries of the executable's file table),
               stereo, interleaved every 16 bytes (one frame left, one
               frame right), 44100 Hz (the sound driver SNDCTLTX.IRX plays
               its streams at pitch 0xEB3 = 44100 Hz). A frame flag 6 marks
               the loop start and 3 the loop end; three short jingles loop
               on a silent last frame, i.e. they don't loop.
  VOICE.BIN    voices: about 3,450 mono clips, each starting on a
               2048-byte boundary with a silent frame and ending with a
               frame flagged 1 (end) and a flag-7 frame. The file has no
               table and no sample rate; 22050 Hz is inferred from the
               recordings (speech pitch and spectrum).
  D_SE.BIN     sound effects: 193 entries, each a pack holding a Sony sound
               bank - an .HD header ("IECSsreV", "IECSdaeH", the "IECSigaV"
               table with every sample's offset and sample rate, programs,
               split sets) and the .BD body with the samples - plus,
               sometimes, short .SQ sequences ("IECSuqeS"; not played here).

Voice clips get their lines from the story scripts: D_SCE entry k (the
script of story chapter k) plays clip (group << 8 | index) with opcode
0x90 0x0A, shows the speaker's face with 0xB0 0x2A <unit|0x80> 0x19, and
then shows message (word >> 6) of D_MESS entry 16+k (the word's low six
bits are 0x0E). The executable maps group/index to a clip: a table of 65
group bases (u16 at file offset 0x1291C2) and, from 0x129250, one record
per clip: u32 (frames + 2) << 12 | flags, u32 start sector in VOICE.BIN.
See label_voices().

decode(raw) turns PS-ADPCM into 16-bit samples; Sound.pcm() gives a
(samples, channels) int16 array; write_wav() saves it (with the loop points
in a "smpl" chunk).
"""

import io
import os
import struct
import wave

import numpy as np

MUSIC_ARCHIVE = "D_AUDIO.BIN"
SE_ARCHIVE = "D_SE.BIN"
VOICE_FILE = "VOICE.BIN"
MUSIC_RATE = 44100
VOICE_RATE = 22050

# ----------------------------------------------------------------------------
# PS-ADPCM decoder
# ----------------------------------------------------------------------------
_COEF = np.array([[0, 0], [60, 0], [115, -52], [98, -55], [122, -60]], np.float64) / 64.0


def _tables():
    """Per filter: A (28x28), the frame's response to its residuals, and H
    (28x2), its response to the two samples before the frame."""
    A = np.zeros((5, 28, 28))
    H = np.zeros((5, 28, 2))
    for f in range(5):
        c1, c2 = _COEF[f]
        for j in range(28):
            s = np.zeros(30)
            for n in range(28):
                s[n + 2] = (1.0 if n == j else 0.0) + c1 * s[n + 1] + c2 * s[n]
            A[f, :, j] = s[2:]
        for j, init in enumerate(((1.0, 0.0), (0.0, 1.0))):
            s = np.zeros(30)
            s[1], s[0] = init
            for n in range(28):
                s[n + 2] = c1 * s[n + 1] + c2 * s[n]
            H[f, :, j] = s[2:]
    return A, H


_A, _H = _tables()


def decode(raw):
    """PS-ADPCM bytes (whole 16-byte frames, one channel) -> int16 samples.
    The per-frame filtering is done as matrix products; only the two
    samples carried from frame to frame are worked out one frame at a time."""
    fr = np.frombuffer(raw, np.uint8)
    fr = fr[:len(fr) // 16 * 16].reshape(-1, 16)
    n = len(fr)
    if not n:
        return np.zeros(0, np.int16)
    shift = (fr[:, 0] & 0x0F).astype(np.int64)
    shift = np.where(shift > 12, 9, shift)
    filt = np.minimum(fr[:, 0] >> 4, 4)
    b = fr[:, 2:].astype(np.int64)
    nib = np.empty((n, 28), np.int64)
    nib[:, 0::2] = b & 0x0F
    nib[:, 1::2] = b >> 4
    nib = np.where(nib >= 8, nib - 16, nib)
    res = (nib << 12).astype(np.float64) / (1 << shift)[:, None]
    Z = np.einsum("nij,nj->ni", _A[filt], res)
    Hf = _H[filt]
    e1, e2 = Z[:, 27].tolist(), Z[:, 26].tolist()
    p1, p2 = Hf[:, 27, 0].tolist(), Hf[:, 27, 1].tolist()
    q1, q2 = Hf[:, 26, 0].tolist(), Hf[:, 26, 1].tolist()
    sa, sb = [0.0] * n, [0.0] * n
    a = b_ = 0.0
    for k in range(n):
        sa[k], sb[k] = a, b_
        a, b_ = e1[k] + p1[k] * a + p2[k] * b_, e2[k] + q1[k] * a + q2[k] * b_
    out = Z + Hf[:, :, 0] * np.array(sa)[:, None] + Hf[:, :, 1] * np.array(sb)[:, None]
    return np.clip(np.rint(out.ravel()), -32768, 32767).astype(np.int16)


# ----------------------------------------------------------------------------
# Sounds
# ----------------------------------------------------------------------------
class Sound:
    """One playable sound. kind: "music", "voice" or "sound"."""
    __slots__ = ("kind", "name", "group", "rel", "path", "offset", "size", "rate", "channels",
                 "loop", "note", "_pcm", "speaker", "text", "scene")

    def __init__(self, kind, name, group, rel, path, offset, size, rate, channels=1, loop=None, note=""):
        self.kind, self.name, self.group, self.rel = kind, name, group, rel
        self.path, self.offset, self.size = path, offset, size
        self.rate, self.channels = rate, channels
        self.loop = loop              # (start, end) in samples, or None
        self.note = note
        self._pcm = None
        self.speaker = ""             # voices: who says it (when the script names a face)
        self.text = ""                # voices: the line, from the game's subtitles
        self.scene = None             # voices: story script (D_SCE entry) that plays it

    @property
    def frames(self):
        return self.size // 16 // self.channels

    @property
    def samples(self):
        return self.frames * 28

    @property
    def duration(self):
        return self.samples / float(self.rate)

    def raw(self):
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            return f.read(self.size)

    def pcm(self):
        """(samples, channels) int16."""
        raw = self.raw()
        if self.channels == 1:
            return decode(raw)[:, None]
        fr = np.frombuffer(raw, np.uint8)
        fr = fr[:len(fr) // (16 * self.channels) * 16 * self.channels]
        fr = fr.reshape(-1, self.channels, 16)
        return np.stack([decode(fr[:, c].tobytes()) for c in range(self.channels)], 1)


def wav_bytes(pcm, rate, loop=None):
    """A .wav file (16-bit PCM) in memory; loop -> a "smpl" chunk."""
    b = io.BytesIO()
    w = wave.open(b, "wb")
    w.setnchannels(pcm.shape[1])
    w.setsampwidth(2)
    w.setframerate(int(rate))
    w.writeframes(np.ascontiguousarray(pcm, "<i2").tobytes())
    w.close()
    data = bytearray(b.getvalue())
    if loop:
        s, e = loop
        smpl = struct.pack("<9I", 0, 0, int(round(1e9 / rate)), 60, 0, 0, 0, 1, 0)
        smpl += struct.pack("<6I", 0, 0, int(s), int(e) - 1, 0, 0)
        data += b"smpl" + struct.pack("<I", len(smpl)) + smpl
        struct.pack_into("<I", data, 4, len(data) - 8)
    return bytes(data)


def write_wav(path, sound, pcm=None):
    pcm = sound.pcm() if pcm is None else pcm
    with open(path, "wb") as f:
        f.write(wav_bytes(pcm, sound.rate, sound.loop))
    return path


# ----------------------------------------------------------------------------
# Scanning
# ----------------------------------------------------------------------------
def _frames(path, offset, size):
    with open(path, "rb") as f:
        f.seek(offset)
        d = f.read(size)
    return np.frombuffer(d[:len(d) // 16 * 16], np.uint8).reshape(-1, 16)


def scan_music(archives):
    arc = archives.get(MUSIC_ARCHIVE)
    out = []
    if arc is None:
        return out
    for e in arc.entries:
        fr = _frames(arc.path, e.offset, e.size)
        if len(fr) < 4:
            continue
        flags = fr[:, 1]
        ends = np.nonzero(flags & 1)[0]
        last = int(ends[0]) if len(ends) else len(fr) - 1
        last |= 1                                     # end on the right channel's frame
        starts = np.nonzero(flags & 4)[0]
        size = (last + 1) * 16
        loop = None
        if len(starts) and starts[0] < last - 3:     # jingles "loop" on their silent last frame
            loop = (int(starts[0]) // 2 * 28, (last + 1) // 2 * 28)
        out.append(Sound("music", f"BGM {e.index:02d}", "D_AUDIO", f"D_AUDIO/{e.index:03d}", arc.path,
                         e.offset, size, MUSIC_RATE, 2, loop,
                         f"loops from {loop[0] / MUSIC_RATE:.1f} s" if loop else "plays once"))
    return out


def scan_voices(root, stop=lambda: False):
    """Voice clips of VOICE.BIN: every clip starts on a 2048-byte boundary
    with a silent frame and ends at a frame flagged 1."""
    path = _find(root, VOICE_FILE)
    if path is None:
        return []
    fr = np.memmap(path, np.uint8, "r")
    fr = fr[:len(fr) // 16 * 16].reshape(-1, 16)
    ends = np.nonzero(np.asarray(fr[:, 1]) == 1)[0]          # (a flag-7 frame follows each)
    out = []
    pos = 0
    for k, e in enumerate(ends):
        if stop() or pos >= len(fr):
            break
        if e < pos:
            continue
        start = pos + 1 if not fr[pos].any() else pos      # skip the silent lead-in frame
        size = (int(e) + 1 - start) * 16
        if size > 0:
            out.append(Sound("voice", f"VOICE {len(out):04d}", "VOICE", f"VOICE/{len(out):04d}", path,
                             start * 16, size, VOICE_RATE, 1))
        nxt = (int(e) + 1) * 16
        nxt = (nxt + 0x7FF) // 0x800 * 0x800                # next 2048-byte boundary
        pos = nxt // 16
    return out


def _hd_samples(h):
    """[(offset in BD, sample rate, loop flag)] from a .HD sound bank header."""
    if h[:8] != b"IECSsreV" or h[0x10:0x18] != b"IECSdaeH":
        return None
    _hs, bsize, _prog, _sset, _smpl, vagi = struct.unpack_from("<6I", h, 0x1C)
    if vagi + 16 > len(h) or h[vagi:vagi + 8] != b"IECSigaV":
        return None
    nmax = struct.unpack_from("<I", h, vagi + 12)[0]
    offs = struct.unpack_from(f"<{nmax + 1}I", h, vagi + 16)
    out = []
    for o in offs:
        off, rate, loop, _x = struct.unpack_from("<IHBB", h, vagi + o)
        out.append((off, rate, loop))
    return out, bsize


def scan_sounds(archives):
    """Every sample of every sound bank in D_SE."""
    from cotf_core import pack_items
    arc = archives.get(SE_ARCHIVE)
    out = []
    if arc is None:
        return out
    for e in arc.entries:
        try:
            d = e.read()
        except Exception:                       # noqa: BLE001
            continue
        items = pack_items(d)
        for n, (k, o, s) in enumerate(items):
            info = _hd_samples(d[o:o + s])
            if info is None or n + 1 >= len(items):
                continue
            samples, bsize = info
            _k2, bo, bs = items[n + 1]                      # the body follows its header
            if bs < bsize or d[bo:bo + 8] == b"IECSsreV":
                continue
            body = np.frombuffer(d[bo:bo + bsize], np.uint8)
            fr = body[:len(body) // 16 * 16].reshape(-1, 16)
            starts = sorted({off for off, _r, _l in samples})
            for i, (off, rate, loop) in enumerate(samples):
                # the sample runs to its end flag (or the next sample)
                nxt = next((x for x in starts if x > off), len(fr) * 16)
                f0, f1 = off // 16, nxt // 16
                endf = np.nonzero(fr[f0:f1, 1] & 1)[0]
                last = f0 + int(endf[0]) if len(endf) else f1 - 1
                lp = None
                if loop:
                    ls = np.nonzero(fr[f0:last + 1, 1] & 4)[0]
                    lp = (int(ls[0]) * 28 if len(ls) else 0, (last + 1 - f0) * 28)
                out.append(Sound("sound", f"SE {e.index:03d}-{i:02d}", f"D_SE {e.index:03d}",
                                 f"D_SE/{e.index:03d}", arc.path, e.offset + bo + off,
                                 (last + 1 - f0) * 16, rate or 22050, 1, lp,
                                 "loops" if lp else ""))
            break                                           # the second header is a copy
    return out


def _find(root, name):
    p = os.path.join(root, name)
    if os.path.isfile(p):
        return p
    try:
        hit = [x for x in os.listdir(root) if x.lower() == name.lower()]
    except OSError:
        hit = []
    return os.path.join(root, hit[0]) if hit else None


def scan_all(root, archives=None, stop=lambda: False):
    """(music, voices, sound effects)."""
    if archives is None:
        from cotf_core import load_archives
        archives = load_archives(root)
    return scan_music(archives), scan_voices(root, stop), scan_sounds(archives)


# ----------------------------------------------------------------------------
# Voice lines
# ----------------------------------------------------------------------------
EXE_VOICE_BASES = 0x1291C2          # 71 x u16: first clip of each voice group
EXE_VOICE_TABLE = 0x129250          # per clip: u32 (frames + 2) << 12 | flags, u32 sector
SCRIPT_ARCHIVE = "D_SCE.BIN"
TEXT_ARCHIVE = "D_MESS.BIN"
FIRST_SCENE_TEXT = 16               # script k uses message file 16 + k


def voice_groups(root):
    """Group bases (list) from the executable, or None."""
    from cotf_core import find_exe
    exe = find_exe(root)
    if not exe:
        return None
    with open(exe, "rb") as f:
        d = f.read()
    if len(d) < EXE_VOICE_TABLE + 8:
        return None
    bases = list(struct.unpack_from("<71H", d, EXE_VOICE_BASES))
    n = bases[65]
    if bases[0] != 0 or any(b > c for b, c in zip(bases[:65], bases[1:66])) or not 0 < n < 100000:
        return None
    secs = struct.unpack_from(f"<{2 * n}I", d, EXE_VOICE_TABLE)[1::2]
    if secs[0] != 0 or any(b <= a for a, b in zip(secs, secs[1:])):
        return None
    return bases[:66]


def _messages(d):
    """Message k of a D_MESS entry (b"" if missing)."""
    if len(d) < 4:
        return lambda k: b""
    n = struct.unpack_from("<H", d, 0)[0] // 2

    def get(k):
        if k >= n:
            return b""
        o = 2 * k + struct.unpack_from("<H", d, 2 * k)[0]
        e = o
        while e < len(d) and d[e] not in (0, 0x1F):
            e += 1
        return d[o:e]
    return get


def clean_text(b):
    """Subtitle bytes -> one line of text."""
    t = b.replace(b"\x1d", b" ").decode("cp1252", "replace")
    t = "".join(ch for ch in t if ch >= " ")
    return " ".join(t.split())


def label_voices(archives, voices, root=None):
    """Fill in .text, .speaker and .scene of the voice clips from the story
    scripts. A clip used by several scripts takes the line whose length best
    fits the clip (the scripts' subtitle files paginate shared lines a little
    differently). Returns how many clips got a line."""
    import re
    from cotf_core import BTUNIT_SLOTS, read_unit_names
    scripts = archives.get(SCRIPT_ARCHIVE)
    texts = archives.get(TEXT_ARCHIVE)
    bases = voice_groups(root) if root else None
    if scripts is None or texts is None or bases is None or bases[65] != len(voices):
        return 0
    names = read_unit_names(archives)

    def who(code):
        slot = BTUNIT_SLOTS.get(code & 0x7F)
        if not isinstance(slot, tuple) or slot[0] >= len(names):
            return ""
        en, jp = names[slot[0]]
        return "" if en in ("Empty", "Dummy") else (en or jp)
    msg_files = {e.index: e for e in texts.entries}
    cand = {}
    for ent in scripts.entries:
        try:
            d = ent.read()
        except Exception:                    # noqa: BLE001
            continue
        me = msg_files.get(FIRST_SCENE_TEXT + ent.index)
        if me is None:
            continue
        get = _messages(me.read())
        for m in re.finditer(rb"\x90[\x0a\x0b](.)(.)", d, re.S):
            p = m.start()
            idx, grp = m.group(1)[0], m.group(2)[0]
            if grp >= 65 or bases[grp] + idx >= bases[grp + 1]:
                continue
            q = d.find(b"\x31\x02\x00", p + 4, p + 80)
            if q < 0 or q + 5 > len(d):
                continue
            w = struct.unpack_from("<H", d, q + 3)[0]
            if w & 0x3F != 0x0E:
                continue
            t = clean_text(get(w >> 6))
            if not t:
                continue
            sp = re.search(rb"\xb0\x2a(.)\x19", d[p + 4:q], re.S)
            cand.setdefault(bases[grp] + idx, []).append((t, who(sp.group(1)[0]) if sp else "", ent.index))
    n = 0
    for v, cs in cand.items():
        s = voices[v]
        # 0.09 s per character of English subtitle is typical of these clips
        t, sp, sc = min(cs, key=lambda c: abs(np.log(max(s.duration, 0.3) / max(0.09 * len(c[0]), 0.3))))
        if not sp:
            sp = next((c[1] for c in cs if c[0] == t and c[1]), "")
        s.text, s.speaker, s.scene = t, sp, sc
        n += 1
    return n


def write_dialogue_csv(path, voices):
    """A list of voice clips and their lines (UTF-8 CSV, opens in Excel)."""
    import csv
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "clip", "seconds", "chapter", "speaker", "line"])
        for s in voices:
            w.writerow([s.name.replace(" ", "_") + ".wav", s.name, f"{s.duration:.2f}",
                        "" if s.scene is None else s.scene, s.speaker, s.text])
    return path

