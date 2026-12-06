"""
cotf_anim.py - animations of Transformers: Call of the Future (PS2)

Animations ("clips") live in D_ANI.BIN. Entries 000-005 are packs of the
moves every battle unit shares (bound to the joints by name: tnu_001 ...
tnu_027 are the same body parts on every character); entries 224+ are packs
that hold one unit's own clips (special attacks, transformations) together
with the extra models those use. D_EVEANI holds camera paths only.

A clip uses the model container (one node called "camera", no geometry):

    +0x00  u16 1, 0, 0, 0, 0, 1      (nodes, materials, textures, ...)
    +0x0C  u32 node_list, material_list, texture_list, palette_list, 0
    +0x20  u16 track count, u16 frame count
    +0x24  u32 track base (x5, all the same)
    +0x38  u32 key data base
    +0x40  u32 track offset (from the track base) per track

    track (20 bytes): u16 0, u16 node index in the model it was made for,
                      u16 channel count, u16 flags (0x8000 | bit0 rotation,
                      bit1 translation, bit2 scale), char[8] node name,
                      u32 key data offset (from the key data base)
    channel: u8 id, u8 kind, u16 key count, u32 0, then the keys
             id 1 rotation (kind 2): u32 frame, f32 x, y, z, w  (quaternion)
             id 7/8/9 translation x/y/z, 10/11/12 scale x/y/z (kind 0):
                      u32 frame, f32 value

Channel values replace the node's stored rotation / translation / scale
(node +0xC0 quaternion, +0xD0 scale, +0xDC translation; the local
row-vector matrix is diag(scale) . M(q) with translation in the last row,
M(q) being the usual column-vector matrix of q); channels a clip
doesn't have keep the node's own values. Keys are interpolated linearly
(rotations: shortest-path slerp). Frames run from 0 (or the first key) to
frame count - 1; the game plays them at 60 per second: it runs at 30
frames per second (its vblank handler draws every other field) and advances
an animation by a step of 2.0 clip frames per game frame (0x14CB90 sets the
step to 1.0 or 2.0 with the frame mode; the game picks 2.0); slow-motion
moments scale the step by 0.5 or 0.25.
"""

import hashlib
import re
import struct

import numpy as np

FPS = 60
CLIP_SIG = b"\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x01\x00"
ANIM_ARCHIVE = "D_ANI.BIN"
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])      # the game's root Y/Z flip (see cotf_core.Model)
MIN_SCALE = 1e-5


class Track:
    __slots__ = ("nid", "name", "flags", "rot", "pos", "scl")

    def __init__(self, nid, name, flags):
        self.nid, self.name, self.flags = nid, name, flags
        self.rot = None              # (frames[n], quats[n, 4] xyzw)
        self.pos = [None, None, None]  # per axis: (frames[n], values[n])
        self.scl = [None, None, None]


class Clip:
    """One animation. `source` is (archive entry, pack slot)."""

    def __init__(self, data, off, source=("", 0, 0)):
        c = memoryview(data)[off:]
        if bytes(c[:12]) != CLIP_SIG:
            raise ValueError("not an animation")
        self.source = source
        ntr, self.nframes = struct.unpack_from("<HH", c, 0x20)
        base = struct.unpack_from("<I", c, 0x24)[0]
        keys = struct.unpack_from("<I", c, 0x38)[0]
        if not 0 < ntr < 2000 or not 0 < self.nframes < 100000:
            raise ValueError("bad animation header")
        self.tracks = []
        self.copies = []             # sources of identical clips elsewhere
        first = None
        end = 0x40 + 4 * ntr
        for t in struct.unpack_from(f"<{ntr}I", c, 0x40):
            r = base + t
            _z, nid, nch, flags = struct.unpack_from("<HHHH", c, r)
            name = bytes(c[r + 8:r + 16]).split(b"\0")[0].decode("latin1")
            o = keys + struct.unpack_from("<I", c, r + 16)[0]
            end = max(end, r + 20)
            tr = Track(nid, name, flags)
            for _ in range(nch):
                cid, kind, cnt, _pad = struct.unpack_from("<BBHI", c, o)
                o += 8
                if kind == 2:
                    a = np.frombuffer(c, np.dtype([("f", "<u4"), ("v", "<f4", 4)]), cnt, o)
                    o += 20 * cnt
                    q = a["v"].astype(np.float64)
                    n = np.linalg.norm(q, axis=1, keepdims=True)
                    q = np.where(n > 1e-8, q / np.where(n > 1e-8, n, 1), [0, 0, 0, 1])
                    # make neighbouring keys take the short way round
                    for k in range(1, len(q)):
                        if np.dot(q[k], q[k - 1]) < 0:
                            q[k] = -q[k]
                    val = (a["f"].astype(np.float64), q)
                else:
                    a = np.frombuffer(c, np.dtype([("f", "<u4"), ("v", "<f4")]), cnt, o)
                    o += 8 * cnt
                    val = (a["f"].astype(np.float64), a["v"].astype(np.float64))
                if cnt == 0:
                    continue
                f0 = float(val[0][0])
                first = f0 if first is None else min(first, f0)
                if cid == 1 and kind == 2:
                    tr.rot = val
                elif 7 <= cid <= 9 and kind == 0:
                    tr.pos[cid - 7] = val
                elif 10 <= cid <= 12 and kind == 0:
                    tr.scl[cid - 10] = val
            end = max(end, o)
            self.tracks.append(tr)
        self.digest = hashlib.sha1(bytes(c[:end])).digest()
        self.start = 0.0 if not first else 1.0          # Maya-style clips start at frame 1
        self.end = float(max(self.nframes - 1, self.start))
        self.frames = int(self.end - self.start) + 1
        self.duration = (self.end - self.start) / FPS

    @property
    def name(self):
        arc, entry, slot = self.source
        return f"ani{entry:03d}_{slot:03d}"

    @property
    def group(self):
        arc, entry, _slot = self.source
        return f"{arc} {entry:03d}"

    @property
    def groups(self):
        """This clip's archive entry and those of its copies."""
        return {self.group} | {f"{a} {e:03d}" for a, e, _s in self.copies}


def clips_in(data, arc="D_ANI", entry=0):
    """Clips in a D_ANI entry (a pack, or a single clip)."""
    out = []
    if data[:12] == CLIP_SIG:
        return [Clip(data, 0, (arc, entry, 0))]
    if len(data) < 8:
        return out
    h = struct.unpack_from("<I", data, 0)[0]
    if h < 4 or h % 4 or h > 0x2000 or h >= len(data):
        return out
    for k, v in enumerate(struct.unpack_from(f"<{h // 4}I", data, 0)):
        o = 4 * k + v
        if v and o + 0x60 <= len(data) and data[o:o + 12] == CLIP_SIG:
            try:
                out.append(Clip(data, o, (arc, entry, k)))
            except (ValueError, struct.error):
                pass
    return out


def scan_clips(archives, stop=lambda: False):
    """Every clip in D_ANI.BIN, once: copies of a clip (several packs repeat
    the same data) are listed in the first one's `copies`."""
    arc = archives.get(ANIM_ARCHIVE)
    out = []
    seen = {}
    if arc is None:
        return out
    for e in arc.entries:
        if stop():
            break
        if not e.size:
            continue
        try:
            found = clips_in(e.read(), arc.stem, e.index)
        except Exception:                 # noqa: BLE001
            continue
        for c in found:
            if c.digest in seen:
                seen[c.digest].copies.append(c.source)
            else:
                seen[c.digest] = c
                out.append(c)
    return out


# ----------------------------------------------------------------------------
# Binding clips to models
# ----------------------------------------------------------------------------
class Binding:
    """How a clip's tracks map to a model's nodes."""
    __slots__ = ("clip", "joints", "own", "score", "kind", "pack", "tscale")

    def __init__(self, clip, joints, own, score):
        self.clip, self.joints, self.own, self.score = clip, joints, own, score
        self.kind = 0 if own else 2
        self.pack = clip.source[1]
        self.tscale = 1.0            # the game's size factor for keyed translations


_GENERIC = re.compile(r"^(tnu_.*|camera)$")       # joint names many characters share


def _clean(name):
    """A real joint name (some names in the files are overwritten with junk)."""
    return bool(name) and all(32 < ord(c) < 127 for c in name)


def bind(model, clip, force=False):
    """Binding (track -> node index list) or None if the clip doesn't fit.

    A clip counts as made for this model ("own") when its tracks' node
    indices point at nodes of the same names, or - for the battle and story
    versions of a character, whose nodes can be in a different order - when
    every one of its names, including at least five that aren't the joint
    names many characters share (tnu_...), is in the model. Tracks whose stored name
    was overwritten with junk are bound by node index when the indices fit;
    everything else is bound by name."""
    names = model.names
    nn = len(names)
    by_name = {}
    for i, n in enumerate(names):
        by_name.setdefault(n, []).append(i)
    tr = [t for t in clip.tracks if t.name or t.nid]
    if not tr:
        return None
    named = [t for t in tr if _clean(t.name)]
    junk = [t for t in tr if not _clean(t.name)]
    same = sum(1 for t in named if t.nid < nn and names[t.nid] == t.name)
    own_nid = len(named) >= 3 and same >= 0.95 * len(named)
    found = sum(1 for t in named if t.name in by_name)
    specific = sum(1 for t in named if t.name in by_name and not _GENERIC.match(t.name))
    own_name = bool(named) and found == len(named) and specific >= 5 and clip.source[1] not in SHARED_ENTRIES
    own = own_nid or own_name
    joints = []
    for t in named:
        cand = by_name.get(t.name, [])
        if cand:
            joints.append((t, t.nid if t.nid in cand else cand[0]))
        elif own_nid and t.nid < nn:
            joints.append((t, t.nid))
    if own_nid:
        joints += [(t, t.nid) for t in junk if t.nid < nn]
    need = len(named) + (len(junk) if own_nid else 0)
    if not joints or (not force and (not need or len(joints) < 0.9 * need or (len(joints) < 4 and not own))):
        return None
    if len(joints) <= 1 and all(names[j] == "camera" or j == 0 for _t, j in joints):
        return None                      # camera-only clip
    return Binding(clip, joints, own or force, len(joints) / len(tr))


SHARED_ENTRIES = range(0, 6)          # D_ANI 000-005: battle movesets

# How the game picks a battle unit's animations (SLPM_654.07, 0x1B1F80 ff.):
#   - D_ANI 000 is loaded once for everybody: the battle moveset;
#   - a few big or unusual units load their own moveset instead (0x1B2EA0);
#   - every unit loads D_ANI 224 + its unit number, if there is one: its
#     transformation, special attacks and, for some, its alternate-mode moves
#     (0x1B2F20 puts pack slot k into the unit's animation slot k).
UNIT_PACK_BASE = 224
MOVESETS = {13: 1, 39: 2, 37: 3, 75: 4, 88: 4, 105: 4, 109: 4, 79: 5}
MOVESET_USERS = {0: "shared by most units", 1: "Arcee's", 2: "Trypticon's",
                 3: "Sharkticon's", 4: "Computron, Raiden, Predaking, Abominus", 5: "Skylynx's"}
# The game scales the keyed translations of a unit in robot mode by the unit's
# size, |tnu_001 -> tnu_027| (root to hip) / 18.9, the hip height the moves
# were made for (0x1BB410 sets it, 0x1B4AF0 applies it); these units (vehicles
# and creatures, listed in a table at 0x269070) use 1.0.
REF_HIP = 18.9
NO_SIZE_SCALE = {22, 23, 55, 59, 60, 61, 62, 63, 124, 126, 127}


def unit_of(ref):
    """Battle unit number of a model (cotf_core.ModelRef or its rel string
    such as 'D_BTUNIT/006' or 'D_MODEL/038'), or None."""
    rel = ref if isinstance(ref, str) else getattr(ref, "rel", "")
    m = re.match(r"^(D_BTUNIT|D_MODEL|D_ANI)/(\d+)", rel or "")
    if not m:
        return None
    arc, n = m.group(1), int(m.group(2))
    if arc == "D_BTUNIT":
        return n if 1 <= n < 224 else None
    if arc == "D_MODEL":
        return n - 32 if n > 32 else None          # story versions: D_MODEL n = unit n - 32
    return n - UNIT_PACK_BASE if n >= UNIT_PACK_BASE else None   # props in a unit's pack


def moveset_of(unit):
    """D_ANI entry of a unit's battle moveset."""
    return MOVESETS.get(unit, 0)


def _entries(clip):
    return {clip.source[1]} | {e for _a, e, _s in clip.copies}


def size_scale(model, unit=None):
    """The game's size factor for a unit (see REF_HIP)."""
    if unit in NO_SIZE_SCALE:
        return 1.0
    names = list(model.names)
    if "tnu_001" not in names or "tnu_027" not in names:
        return 1.0
    W = np.asarray(model.world)
    h = float(np.linalg.norm(W[names.index("tnu_027"), 3, :3] - W[names.index("tnu_001"), 3, :3]))
    return h / REF_HIP if h > 1e-3 else 1.0


def kind_of(b):
    """0 this unit's own clip (D_ANI 224 + unit), 1 its battle moveset
    (D_ANI 000, or 001-005 for a few units), 2 another unit's clip that
    fits by joint names (the game doesn't play it on this model)."""
    return b.kind


def group_label(b, unit_name=None):
    """List heading for a binding; unit_name(unit) -> name, optional."""
    if b.kind == 1:
        e = b.pack
        return f"D_ANI {e:03d}  ·  battle moves ({MOVESET_USERS.get(e, '')})"
    if b.kind == 0:
        return f"D_ANI {b.pack:03d}  ·  this unit's own clips"
    e = b.pack
    who = ""
    if e >= UNIT_PACK_BASE:
        who = (unit_name(e - UNIT_PACK_BASE) if unit_name else "") or f"unit {e - UNIT_PACK_BASE}"
        who = f"{who}'s, "
    return f"D_ANI {e:03d}  ·  {who}fits by joint names"


KIND_NAMES = ("this unit's own clips", "battle moves", "another unit's clips (fit by joint names)")


def _hip_branch(model):
    """Nodes below the hip (the legs and body), for the ground check."""
    names = list(model.names)
    if "tnu_027" not in names:
        return list(range(len(names)))
    par = list(model.parents)
    keep = {names.index("tnu_027")}
    grew = True
    while grew:
        grew = False
        for i, p in enumerate(par):
            if p in keep and i not in keep:
                keep.add(i)
                grew = True
    return sorted(keep)


def _pick_scale(model, b, s, nodes, rest_low):
    """1.0 or the unit's size factor for a clip whose mode isn't known
    (robot-mode clips are scaled in the game, transformations and alternate-
    mode clips are not): the one that keeps the lowest point of the body
    nearest the bind pose's."""
    if not any(any(v is not None for v in t.pos) for t, _j in b.joints):
        return 1.0
    fr = np.linspace(0, b.clip.frames - 1, min(b.clip.frames, 16))
    err = []
    for ts in (1.0, s):
        b.tscale = ts
        W = pose_frames(model, b, fr)
        err.append(abs(float(W[:, nodes, 3, 1].min()) - rest_low))
    return 1.0 if err[0] <= err[1] else s


def matching(model, clips, unit=None):
    """[Binding] of the clips that fit `model` (unit: its battle unit
    number, see unit_of): its own clips first, then its battle moveset,
    then other units' clips whose joints all exist in the model."""
    out = []
    if not len(model.parents):
        return out
    own_pack = UNIT_PACK_BASE + unit if unit is not None else None
    # vehicles and creatures (no robot mode) have no battle moveset
    moves = None if unit in NO_SIZE_SCALE else moveset_of(unit) if unit is not None else 0
    for c in clips:
        ent = _entries(c)
        b = bind(model, c, force=own_pack in ent)
        if b is None:
            continue
        if own_pack is not None and own_pack in ent:
            b.kind, b.pack = 0, own_pack
        elif moves in ent:
            b.kind, b.pack = 1, moves
        elif unit is None and b.own and not (ent & set(SHARED_ENTRIES)):
            b.kind, b.pack = 0, c.source[1]
        else:
            if ent & set(SHARED_ENTRIES) or b.score < 0.999:
                continue                 # not another unit's moveset; other clips only if every track fits
            b.kind, b.pack = 2, c.source[1]
        out.append(b)
    if unit is None:                     # clips in a pack with one of the model's own
        own_groups = set()
        for b in out:
            if b.kind == 0:
                own_groups |= b.clip.groups
        for b in out:
            if b.kind == 2 and b.clip.groups & own_groups:
                b.kind = 0
    s = size_scale(model, unit)
    if abs(s - 1.0) > 0.02:
        nodes = _hip_branch(model)
        rest_low = float(np.asarray(model.world)[nodes, 3, 1].min())
        for b in out:
            b.tscale = s if b.kind == 1 else _pick_scale(model, b, s, nodes, rest_low)
    out.sort(key=lambda b: (b.kind, b.pack, b.clip.source[1], b.clip.source[2]))
    return out


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def _quat_rows(q):
    """Row-vector rotation block of a game quaternion. The game puts the
    usual (column-vector) matrix of q straight into its row-vector local
    matrix, so in column terms the node turns by the conjugate of q."""
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat_quat(Rt):
    """Game quaternion (xyzw) of a row-vector rotation block (inverse of
    _quat_rows)."""
    R = Rt
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        k = 2.0 * np.sqrt(tr + 1.0)
        q = [(R[2, 1] - R[1, 2]) / k, (R[0, 2] - R[2, 0]) / k, (R[1, 0] - R[0, 1]) / k, 0.25 * k]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        k = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [0.25 * k, (R[0, 1] + R[1, 0]) / k, (R[0, 2] + R[2, 0]) / k, (R[2, 1] - R[1, 2]) / k]
    elif R[1, 1] > R[2, 2]:
        k = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 1] + R[1, 0]) / k, 0.25 * k, (R[1, 2] + R[2, 1]) / k, (R[0, 2] - R[2, 0]) / k]
    else:
        k = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[0, 2] + R[2, 0]) / k, (R[1, 2] + R[2, 1]) / k, 0.25 * k, (R[1, 0] - R[0, 1]) / k]
    q = np.array(q)
    return q / (np.linalg.norm(q) or 1.0)


def node_trs(model):
    """(quat, scale, translation) per node, from its local matrix (rows =
    scale x rotation, last row = translation); the stored quaternion is used
    where a scale of 0 hides the rotation."""
    cached = getattr(model, "_anim_trs", None)
    if cached is not None:
        return cached
    out = []
    for i, L in enumerate(model.local):
        M = L[:3, :3]
        s = np.linalg.norm(M, axis=1)
        t = L[3, :3].copy()
        if s.min() > 1e-6:
            Rt = M / s[:, None]
            if np.linalg.det(Rt) < 0:
                s[0], Rt[0] = -s[0], -Rt[0]
            q = _mat_quat(Rt)
        else:
            b = model.node_off[i]
            q = np.array(struct.unpack_from("<4f", model.data, b + 0xC0), np.float64)
            q = q / (np.linalg.norm(q) or 1.0)
        out.append((q, s, t))
    model._anim_trs = out
    return out


def _order(model):
    """Nodes parents-first, with each node's parent (-1 for roots)."""
    cached = getattr(model, "_anim_order", None)
    if cached is not None:
        return cached
    nn = len(model.parents)
    par = [p if (0 <= p < nn and p != i) else -1 for i, p in enumerate(model.parents)]
    order, state = [], [0] * nn
    for i in range(nn):
        stack = [i]
        while stack:
            k = stack[-1]
            if state[k] == 2:
                stack.pop()
                continue
            p = par[k]
            if p >= 0 and state[p] == 0:
                state[k] = 1
                stack.append(p)
                continue
            if p >= 0 and state[p] == 1:        # a cycle: treat this node as a root
                par[k] = -1
            state[k] = 2
            order.append(k)
            stack.pop()
    model._anim_order = (order, par)
    return model._anim_order


def _base_locals(model, min_scale):
    """The nodes' own local matrices; with min_scale, nodes scaled to ~0
    (hidden parts) get that tiny scale instead, keeping them invertible."""
    key = ("_anim_base", min_scale)
    cached = getattr(model, "_anim_base", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    L = np.array(model.local, np.float64).reshape(-1, 4, 4)
    if min_scale:
        for i, (q, sc, t) in enumerate(node_trs(model)):
            if np.abs(sc).min() < min_scale:
                sc = np.where(np.abs(sc) < min_scale, np.where(sc < 0, -min_scale, min_scale), sc)
                L[i] = np.eye(4)
                L[i, :3, :3] = _quat_rows(q) * sc[:, None]
                L[i, 3, :3] = t
    model._anim_base = (key, L)
    return L


def _sample(val, f):
    """Linear interpolation of scalar keys at frames f (held past the ends)."""
    fr, v = val
    return np.interp(f, fr, v)


def _slerp(val, f):
    """Quaternion keys at frames f (shortest-path slerp, held past the ends)."""
    fr, q = val
    if len(fr) == 1:
        return np.repeat(q[:1], len(f), 0)
    k = np.clip(np.searchsorted(fr, f, side="right") - 1, 0, len(fr) - 2)
    a, b = fr[k], fr[k + 1]
    u = np.clip((f - a) / np.where(b > a, b - a, 1.0), 0.0, 1.0)[:, None]
    q0, q1 = q[k], q[k + 1]
    d = np.clip(np.einsum("ni,ni->n", q0, q1), -1.0, 1.0)[:, None]
    th = np.arccos(d)
    sn = np.sin(th)
    near = sn < 1e-4
    w0 = np.where(near, 1 - u, np.sin((1 - u) * th) / np.where(near, 1, sn))
    w1 = np.where(near, u, np.sin(u * th) / np.where(near, 1, sn))
    r = w0 * q0 + w1 * q1
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def _rows_batch(q):
    """Row-vector rotation blocks (n, 3, 3) of game quaternions (n, 4)."""
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def local_matrices(model, binding, frames, min_scale=0.0, unhide=False):
    """Local row-vector matrices, shape (frames, nodes, 4, 4), at clip frames
    `frames` (counted from clip.start). Nodes the clip doesn't animate keep
    their own matrix. min_scale > 0 keeps scales away from 0 (for exporters
    that need invertible matrices); unhide: scales of ~0 become 1 (where a
    hidden part sits when it is shown)."""
    f = binding.clip.start + np.atleast_1d(np.asarray(frames, np.float64))
    nf = len(f)
    base = np.array(model.local_bind, np.float64).reshape(-1, 4, 4) if unhide else _base_locals(model, min_scale)
    L = np.repeat(base[None], nf, 0)
    trs = node_trs(model)
    for t, j in binding.joints:
        if t.rot is None and not any(v is not None for v in t.pos + t.scl):
            continue
        q, s, p = trs[j]
        Q = _slerp(t.rot, f) if t.rot is not None else np.repeat(q[None], nf, 0)
        S = np.stack([_sample(t.scl[k], f) if t.scl[k] is not None else np.full(nf, s[k]) for k in range(3)], 1)
        P = np.stack([_sample(t.pos[k], f) if t.pos[k] is not None else np.full(nf, p[k]) for k in range(3)], 1)
        if binding.tscale != 1.0 and any(v is not None for v in t.pos):
            P = P * binding.tscale
        if unhide:
            S = np.where(np.abs(S) < 1e-3, 1.0, S)
        elif min_scale:
            S = np.where(np.abs(S) < min_scale, np.where(S < 0, -min_scale, min_scale), S)
        M = np.zeros((nf, 4, 4))
        M[:, :3, :3] = _rows_batch(Q) * S[:, :, None]
        M[:, 3, :3] = P
        M[:, 3, 3] = 1.0
        L[:, j] = M
    return L


def world_matrices(model, local):
    """World row-vector matrices (with the game's Y/Z flip undone, like
    Model.world) from local matrices of shape (frames, nodes, 4, 4)."""
    order, par = _order(model)
    W = np.empty_like(local)
    for k in order:
        p = par[k]
        W[:, k] = local[:, k] if p < 0 else local[:, k] @ W[:, p]
    return W @ FLIP


def pose_frames(model, binding, frames, min_scale=0.0):
    """World matrices (frames, nodes, 4, 4) at clip frames `frames`."""
    return world_matrices(model, local_matrices(model, binding, frames, min_scale))


def pose(model, binding, frame, min_scale=0.0):
    """World matrices (nodes, 4, 4) at one (fractional) clip frame."""
    return pose_frames(model, binding, [frame], min_scale)[0]


# ----------------------------------------------------------------------------
# Robot and vehicle modes
# ----------------------------------------------------------------------------
def transformation(model, bindings, unit):
    """The binding of the unit's transformation (robot -> vehicle/alternate
    mode), or None: slot 0 of its own pack (D_ANI 224 + unit), when that clip
    fits the model (90% of its tracks) and ends far from the robot (bind)
    pose and starts close to it. Combiners,
    Trypticon and Skylynx keep other sequences there; plain vehicles and
    creatures have no robot mode; many later units have no clip at all."""
    if unit is None:
        return None
    pack = UNIT_PACK_BASE + unit
    for b in bindings:
        if b.kind != 0 or not any(e == pack and s == 0 for _a, e, s in [b.clip.source] + list(b.clip.copies)):
            continue
        if b.score < 0.9:            # made for another model (clones, stand-ins borrow other units' clips)
            return None
        W0 = np.asarray(model.world)
        ext = float(np.ptp(W0[:, 3, :3], 0).max()) or 1.0
        P = pose_frames(model, b, [0, b.clip.frames - 1])
        d0 = np.abs(P[0, :, 3, :3] - W0[:, 3, :3]).max() / ext
        d1 = np.abs(P[1, :, 3, :3] - W0[:, 3, :3]).max() / ext
        return b if d1 > 0.2 and d1 > 2 * d0 else None
    return None


def posed_model(model, binding, frame):
    """A copy of `model` whose own pose (its bind pose, for export) is the
    clip's pose at `frame` - e.g. the vehicle mode at the end of the
    transformation. Parts the pose scales to ~0 are hidden like the game's
    hidden parts; animations exported with it are still evaluated on the
    original model (posed.anim_source)."""
    import copy
    Lp = local_matrices(model, binding, [frame])[0]
    # the same pose with hidden parts at scale 1 (where they belong when shown)
    Lu = local_matrices(model, binding, [frame], unhide=True)[0]
    m = copy.copy(model)
    for k in ("_anim_trs", "_anim_base", "_anim_order"):
        if k in m.__dict__:
            del m.__dict__[k]
    m.anim_source = getattr(model, "anim_source", model)
    m.local = [Lp[i] for i in range(len(Lp))]
    W = world_matrices(model, Lp[None])[0]
    WB = world_matrices(model, Lu[None])[0]
    m.world = [W[i] for i in range(len(W))]
    m.hidden = {i for i in range(len(Lp)) if np.linalg.norm(Lp[i, :3, :3], axis=1).min() < 1e-3}
    m.local_bind = [Lu[i] for i in range(len(Lu))]
    m.world_bind = [WB[i] for i in range(len(WB))]
    under, grew = set(m.hidden), True
    while grew:
        grew = False
        for i, p in enumerate(m.parents):
            if p in under and i not in under:
                under.add(i)
                grew = True
    m.hidden_tree = under
    surfs = []
    for s in model.surfaces:
        s2 = copy.copy(s)
        M = W[s.joint]
        P = np.c_[s.local_pos.astype(np.float64), np.ones(len(s.local_pos))] @ M
        s2.pos = P[:, :3].astype(np.float32)
        N = s.local_nrm.astype(np.float64) @ M[:3, :3]
        ln = np.linalg.norm(N, axis=1, keepdims=True)
        s2.nrm = (N / np.where(ln > 1e-8, ln, 1)).astype(np.float32)
        surfs.append(s2)
    m.surfaces = surfs
    return m
