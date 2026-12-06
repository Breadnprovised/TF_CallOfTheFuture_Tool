"""Core library for Transformers: Call of the Future (PS2, SLPM-65407).

Reads the game's packed data files (D_*.BIN) through the entry tables stored
in the executable, decompresses entries, and parses models, model textures
and 2D images. See FORMAT.md for the file-format notes.

No GUI code here: the viewers and the extractor all use this module.
"""

import os
import struct
import threading
import zlib

import numpy as np

# ----------------------------------------------------------------------------
# Compression: an LZ77 variant with an MSB-first control bit stream
# (decoder at 0x150f10 in SLPM_654.07)
# ----------------------------------------------------------------------------


def decompress(src, pos=0, limit=None):
    """Decompress one stream starting at src[pos]. Stops at the end marker or,
    if limit is given, once at least `limit` bytes have been produced (a
    stream cut short then returns what it has)."""
    out = bytearray()
    try:
        return _decompress(src, pos, limit, out)
    except IndexError:
        if limit is None:
            raise ValueError("compressed stream ends early")
        return bytes(out)


def _decompress(src, pos, limit, out):
    cnt = 0
    flags = 0
    n = len(src)
    while True:
        if limit is not None and len(out) >= limit:
            return bytes(out)
        # --- control bit
        if cnt == 0:
            if pos >= n:
                raise ValueError("compressed stream ends early")
            flags = src[pos]
            pos += 1
            cnt = 8
            if flags == 0xFF:              # fast path: 8 literals
                out += src[pos:pos + 8]
                pos += 8
                cnt = 0
                continue
        cnt -= 1
        if (flags >> cnt) & 1:             # literal
            out.append(src[pos])
            pos += 1
            continue
        if cnt == 0:
            flags = src[pos]
            pos += 1
            cnt = 8
        cnt -= 1
        if (flags >> cnt) & 1:             # long copy: 13-bit distance, 3-bit length
            w = (src[pos] << 8) | src[pos + 1]
            pos += 2
            dist = 0x2000 - (w >> 3)
            ln = w & 7
            if ln:
                ln += 2
            else:
                ln = src[pos]
                pos += 1
                if ln == 0:
                    return bytes(out)      # end marker
                ln += 1
        else:                              # short copy: 2-bit length, 8-bit distance
            b = 0
            for _ in range(2):
                if cnt == 0:
                    flags = src[pos]
                    pos += 1
                    cnt = 8
                cnt -= 1
                b = (b << 1) | ((flags >> cnt) & 1)
            ln = b + 2
            dist = 0x100 - src[pos]
            pos += 1
        p = len(out) - dist
        if p < 0:
            raise ValueError("bad back-reference in compressed stream")
        if dist >= ln:
            out += out[p:p + ln]
        else:
            for k in range(ln):
                out.append(out[p + k])


# ----------------------------------------------------------------------------
# Archives (D_*.BIN) and their entry tables in the executable
# ----------------------------------------------------------------------------
EXE_NAMES = ("SLPM_654.07",)
ELF_BASE = 0xFFF00          # virtual address - file offset of the loaded segment
N_FILES = 36                # entries in the executable's file list


def find_exe(root):
    for n in EXE_NAMES:
        p = os.path.join(root, n)
        if os.path.isfile(p):
            return p
    for n in sorted(os.listdir(root)):
        if n.upper().startswith(("SLPM_", "SLPS_", "SCPS_")) and os.path.isfile(os.path.join(root, n)):
            return os.path.join(root, n)
    return None


def find_game_root(path):
    """The folder holding the executable and D_*.BIN files: the given folder,
    one of its sub-folders, or its parent."""
    path = os.path.abspath(path)
    if os.path.isfile(path):
        path = os.path.dirname(path)
    cands = [path, os.path.dirname(path)]
    try:
        cands += [os.path.join(path, d) for d in sorted(os.listdir(path))
                  if os.path.isdir(os.path.join(path, d))]
    except OSError:
        pass
    for c in cands:
        try:
            if find_exe(c) and os.path.isfile(os.path.join(c, "D_MODEL.BIN")):
                return c
        except OSError:
            continue
    return None


class Entry:
    __slots__ = ("archive", "index", "offset", "size", "compressed", "usize")

    def __init__(self, archive, index, offset, size, compressed, usize):
        self.archive, self.index, self.offset = archive, index, offset
        self.size, self.compressed, self.usize = size, compressed, usize

    def raw(self):
        return self.archive.read_raw(self.offset, self.size)

    def read(self, limit=None):
        return self.archive.read_entry(self, limit)


class Archive:
    def __init__(self, name, path, entries):
        self.name = name                    # e.g. "D_MODEL.BIN" or "JP/D_SYS.BIN"
        self.path = path
        self.entries = entries              # non-empty entries only
        self._cache = {}
        self._lock = threading.Lock()

    @property
    def stem(self):
        return os.path.splitext(self.name)[0]

    def read_raw(self, off, size):
        with open(self.path, "rb") as f:
            f.seek(off)
            return f.read(size)

    def read_entry(self, e, limit=None):
        with self._lock:
            if limit is None and e.index in self._cache:
                return self._cache[e.index]
        raw = self.read_raw(e.offset, e.size)
        data = decompress(raw, 0, limit) if e.compressed else raw
        if limit is None:
            with self._lock:
                self._cache[e.index] = data
                while len(self._cache) > 24:
                    self._cache.pop(next(iter(self._cache)))
        return data


def load_archives(root):
    """Read the per-file entry tables from the executable.
    Returns {archive name: Archive}."""
    exe = find_exe(root)
    if exe is None:
        raise FileNotFoundError("SLPM_654.07 (the game executable) is not in this folder")
    e = open(exe, "rb").read()
    u32 = lambda o: struct.unpack_from("<I", e, o)[0]
    s = e.find(b"D_MAP.BIN\0")
    names_at = e.find(struct.pack("<I", s + ELF_BASE)) if s >= 0 else -1
    if s < 0 or names_at < 0:
        raise ValueError(f"{os.path.basename(exe)}: file table not found (unsupported game version?)")
    out = {}
    for i in range(N_FILES):
        np_, tp, sp = (u32(names_at + 4 * (k * N_FILES + i)) for k in range(3))
        if tp == 0xFFFFFFFF or np_ < ELF_BASE:
            continue
        no = np_ - ELF_BASE
        name = e[no:e.index(b"\0", no)].decode("latin1").replace("\\", "/")
        if not name:
            continue
        path = os.path.join(root, *name.split("/"))
        if not os.path.isfile(path):
            # case-insensitive match (copied discs sometimes change case)
            d, b = os.path.split(path)
            try:
                hit = [x for x in os.listdir(d) if x.lower() == b.lower()]
            except OSError:
                hit = []
            if not hit:
                continue
            path = os.path.join(d, hit[0])
        fsize = os.path.getsize(path)
        ents = []
        k = 0
        to = tp - ELF_BASE
        while k < 8192:
            a = u32(to + 4 * k)
            if (a & 0x7FFFFFFF) >= fsize:
                break
            b = u32(to + 4 * k + 4) & 0x7FFFFFFF
            size = min(b, fsize) - (a & 0x7FFFFFFF)
            comp = bool(a >> 31)
            usize = u32(sp - ELF_BASE + 4 * k) if (comp and sp != 0xFFFFFFFF) else None
            if size > 0:
                ents.append(Entry(None, k, a & 0x7FFFFFFF, size, comp, usize))
            k += 1
        arc = Archive(name, path, ents)
        for en in ents:
            en.archive = arc
        out[name] = arc
    return out


# ----------------------------------------------------------------------------
# Pixels
# ----------------------------------------------------------------------------
def unpack_indices(data, w, h, bpp):
    a = np.frombuffer(data, np.uint8)
    if bpp == 4:
        need = (w * h + 1) // 2
        a = np.pad(a[:need], (0, max(0, need - len(a[:need]))))
        idx = np.empty(need * 2, np.uint8)
        idx[0::2] = a & 15
        idx[1::2] = a >> 4
        return idx[:w * h].reshape(h, w)
    need = w * h
    a = np.pad(a[:need], (0, max(0, need - len(a[:need]))))
    return a.reshape(h, w)


def unswizzle_clut(pal):
    """PS2 CSM1 order for 256-colour palettes: swap entries 8-15 with 16-23 in
    every block of 32."""
    if len(pal) != 256:
        return pal
    p = pal.reshape(8, 4, 8, -1).copy()
    p[:, [1, 2]] = p[:, [2, 1]]
    return p.reshape(256, -1)


def pal32(raw):
    """RGBA8888 palette with PS2 alpha (0x80 = opaque) -> uint8 RGBA."""
    p = np.frombuffer(raw, np.uint8).reshape(-1, 4).copy()
    p[:, 3] = np.minimum(255, p[:, 3].astype(np.int32) * 2)
    return p


def pal16(raw):
    """RGB555 (+1 bit alpha) palette -> uint8 RGBA. Colour 0x0000 is
    transparent; everything else is opaque (callers mark colour keys)."""
    c = np.frombuffer(raw, "<u2").astype(np.uint32)
    p = np.empty((len(c), 4), np.uint8)
    p[:, 0] = ((c & 31) * 255 // 31)
    p[:, 1] = (((c >> 5) & 31) * 255 // 31)
    p[:, 2] = (((c >> 10) & 31) * 255 // 31)
    p[:, 3] = np.where(c == 0, 0, 255)
    return p


GREY16 = np.array([[i * 17, i * 17, i * 17, 255] for i in range(16)], np.uint8)
GREY256 = np.array([[i, i, i, 255] for i in range(256)], np.uint8)



# ----------------------------------------------------------------------------
# GS memory swizzling: some textures are stored as 32-bit (PSMCT32) blocks but
# sampled as 4-bit (PSMT4) or 8-bit (PSMT8) textures. Emulate the upload and
# the read-back through GS local memory.
# ----------------------------------------------------------------------------
_BLOCK32 = np.array([0, 1, 4, 5, 16, 17, 20, 21, 2, 3, 6, 7, 18, 19, 22, 23,
                     8, 9, 12, 13, 24, 25, 28, 29, 10, 11, 14, 15, 26, 27, 30, 31])
_COLW32 = np.array([0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15])
_BLOCK4 = np.array([0, 2, 8, 10, 1, 3, 9, 11, 4, 6, 12, 14, 5, 7, 13, 15,
                    16, 18, 24, 26, 17, 19, 25, 27, 20, 22, 28, 30, 21, 23, 29, 31])
_CW_A = [0, 1, 4, 5, 8, 9, 12, 13]
_CW_B = [2, 3, 6, 7, 10, 11, 14, 15]
_CW_C = [8, 9, 12, 13, 0, 1, 4, 5]
_CW_D = [10, 11, 14, 15, 2, 3, 6, 7]
_COLW4 = np.array([(_CW_A * 4 + _CW_B * 4 + _CW_C * 4 + _CW_D * 4),
                   (_CW_C * 4 + _CW_D * 4 + _CW_A * 4 + _CW_B * 4)])
_COLB4 = np.array(([0] * 8 + [2] * 8 + [4] * 8 + [6] * 8) * 2 + ([1] * 8 + [3] * 8 + [5] * 8 + [7] * 8) * 2)
_COLW8 = np.array([(_CW_A * 2 + _CW_B * 2 + _CW_C * 2 + _CW_D * 2),
                   (_CW_C * 2 + _CW_D * 2 + _CW_A * 2 + _CW_B * 2)])
_COLB8 = np.array(([0] * 8 + [2] * 8) * 2 + ([1] * 8 + [3] * 8) * 2)


def _addr32(w, h, dbw):
    y, x = np.mgrid[0:h, 0:w]
    page = x // 64 + (y // 32) * dbw
    px, py = x % 64, y % 32
    block = _BLOCK32[px // 8 + (py // 8) * 8]
    bx, by = px % 8, py % 8
    col = by // 2
    cw = _COLW32[bx + (by % 2) * 8]
    return page * 2048 + block * 64 + col * 16 + cw


def _addr_idx(w, h, psm, pw):
    """Word address and byte-in-word / nibble code for every pixel of a w x h
    PSMT4 (psm 20) or PSMT8 (psm 19) image with `pw` pages per row."""
    y, x = np.mgrid[0:h, 0:w]
    if psm == 20:
        page = x // 128 + (y // 128) * pw
        px, py = x % 128, y % 128
        block = _BLOCK4[px // 32 + (py // 16) * 4]
        bx, by = px % 32, py % 16
        col = by // 4
        k = bx + (by % 4) * 32
        cw = _COLW4[col & 1, k]
        cb = _COLB4[k]
    else:
        page = x // 128 + (y // 64) * pw
        px, py = x % 128, y % 64
        block = _BLOCK32[px // 16 + (py // 16) * 8]
        bx, by = px % 16, py % 16
        col = by // 4
        k = bx + (by % 4) * 16
        cw = _COLW8[col & 1, k]
        cb = _COLB8[k]
    return page * 2048 + block * 64 + col * 16 + cw, cb


class VRAM:
    """Just enough of the GS's 4 MB local memory to resolve textures that
    are uploaded in one pixel format and sampled in another."""
    WORDS = 1 << 20

    def __init__(self):
        self.mem = np.zeros(self.WORDS, np.uint32)

    def write(self, tbp, w, h, bpp, raw):
        base = tbp * 64
        if bpp == 32:
            words = np.frombuffer(raw.ljust(4 * w * h, b"\0")[:4 * w * h], "<u4")
            addr = (base + _addr32(w, h, max(1, (w + 63) // 64)).ravel()) % self.WORDS
            self.mem[addr] = words
            return
        psm = 20 if bpp == 4 else 19
        idx = unpack_indices(raw, w, h, bpp).ravel().astype(np.uint32)
        addr, cb = _addr_idx(w, h, psm, max(1, (w + 127) // 128))
        addr = ((base + addr.ravel()) % self.WORDS).astype(np.int64)
        cb = cb.ravel()
        mb = self.mem.view(np.uint8)
        if psm == 20:
            bi = addr * 4 + (cb >> 1)
            lo = (cb & 1) == 0
            mb[bi[lo]] = (mb[bi[lo]] & 0xF0) | idx[lo].astype(np.uint8)
            hi = ~lo
            mb[bi[hi]] = (mb[bi[hi]] & 0x0F) | (idx[hi].astype(np.uint8) << 4)
        else:
            mb[addr * 4 + cb] = idx.astype(np.uint8)

    def read(self, tbp, psm, tw, th, tbw):
        """Index array (th, tw) for a PSMT4/PSMT8 texture at tbp."""
        addr, cb = _addr_idx(tw, th, psm, max(1, tbw // 2))
        word = self.mem[(tbp * 64 + addr) % self.WORDS]
        if psm == 20:
            byte = (word >> ((cb >> 1) * 8).astype(np.uint32)) & 0xFF
            return np.where(cb & 1, byte >> 4, byte & 15).astype(np.uint8)
        return ((word >> (cb * 8).astype(np.uint32)) & 0xFF).astype(np.uint8)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class ModelHeader:
    __slots__ = ("counts", "offs")

    def __init__(self, data):
        self.counts = struct.unpack_from("<6H", data, 0)
        self.offs = struct.unpack_from("<5I", data, 12)

    @property
    def nodes(self):
        return self.counts[0]

    @property
    def materials(self):
        return self.counts[1]

    @property
    def textures(self):
        return self.counts[2]


def looks_like_model(data, size=None):
    """Cheap check on the first 64 bytes of an entry."""
    if len(data) < 0x20:
        return False
    c = struct.unpack_from("<6H", data, 0)
    o = struct.unpack_from("<5I", data, 12)
    size = size or 1 << 30
    return (0 < c[0] < 4000 and 0 < c[1] < 4000 and c[2] < 512 and 0x40 <= o[0] < 0x4000
            and o[0] % 4 == 0 and o[0] < o[1] <= size and o[1] <= o[3] <= size and o[1] <= o[2] <= size
            and o[4] == 0)


class Texture:
    """A texture stored in a model file (or texture set)."""
    __slots__ = ("index", "off", "w", "h", "bpp", "compressed", "tbp", "name", "source", "sdata", "view")

    def __init__(self, index, off, w, h, bpp, compressed, tbp, source=None, sdata=None):
        self.index, self.off, self.w, self.h = index, off, w, h
        self.bpp, self.compressed, self.tbp = bpp, compressed, tbp
        self.name = f"tex{index:02d}"
        self.source = source          # None: stored in the model; else e.g. "D_BTUNIT/000"
        self.sdata = sdata            # the bytes it lives in when not in the model
        self.view = None              # (psm, tbw): read back from emulated GS memory

    @property
    def fmt(self):
        return {32: "RGBA32", 24: "RGB24", 16: "RGBA16"}.get(self.bpp, f"{self.bpp}-bit indexed")


class Surface:
    """One draw packet: a triangle list attached rigidly to one node."""
    __slots__ = ("index", "joint", "pos", "nrm", "uv", "col", "tris", "material", "mat_name",
                 "tex", "pal", "blend", "texrefs", "local_pos", "local_nrm")


class Model:
    """Parsed model. Vertex positions are in model space (bind pose), Y up."""

    def __init__(self, data, name="", shared=None):
        """shared: list of (label, data, [Texture]) texture sets the game keeps
        in video memory alongside this model (looked up by TBP when the
        model's own textures don't have it)."""
        self.name = name
        self.data = data
        self.shared = shared or []
        self.warnings = []
        h = ModelHeader(data)
        self.header = h
        c, o = h.counts, h.offs
        if not looks_like_model(data, len(data)):
            raise ValueError("not a model")
        # ---- textures and palettes
        self.textures = []
        for k in range(c[2]):
            off, w, hh, bpp, comp, _pad, tbp = struct.unpack_from("<IHHBBHI", data, o[2] + 16 * k)
            self.textures.append(Texture(k, off, w, hh, bpp, comp, tbp))
        self.pal_base = c[4]
        self.palettes = {}            # CBP -> uint8 RGBA (16 or 256 colours)
        self._read_palettes(data, o[3], o[2], c[4])
        # ---- nodes
        nn = c[0]
        ptrs = struct.unpack_from(f"<{nn}I", data, o[0])
        self.node_off = list(ptrs)
        self.parents, self.names, self.flags, self.local = [], [], [], []
        npk = []
        pool = 0
        for b in ptrs:
            par, n = struct.unpack_from("<hH", data, b + 0xE8)
            fl = struct.unpack_from("<I", data, b + 0xEC)[0]
            self.parents.append(par if 0 <= par < nn else -1)
            self.flags.append(fl)
            self.local.append(np.array(struct.unpack_from("<16f", data, b + 0x40), np.float64).reshape(4, 4))
            npk.append(n)
            pool = max(pool, b + 0x140 + 0x30 * n)
        self.pool = pool
        self.names = self._node_names()
        # world matrices (row vectors: v_world = v @ W)
        W = [None] * nn

        def world(i, depth=0):
            if W[i] is None:
                p = self.parents[i]
                if p < 0 or p == i or depth > 256:
                    W[i] = self.local[i]
                else:
                    W[i] = self.local[i] @ world(p, depth + 1)
            return W[i]
        for i in range(nn):
            world(i)
        # the game's root flips Y and Z for its camera; undo that so Y is up
        flip = np.diag([1.0, -1.0, -1.0, 1.0])
        self.world = [w @ flip for w in W]
        # parts the game hides by scaling a node to ~0 (e.g. Optimus Prime's
        # folded trailer under "tnu_cnt"): a bind pose with those nodes at
        # scale 1 puts them where they belong (used by the skeleton export)
        self.hidden = {i for i in range(nn) if np.linalg.norm(self.local[i][:3, :3], axis=1).min() < 1e-3}
        if self.hidden:
            self.local_bind = [self._unhidden_local(i) if i in self.hidden else self.local[i] for i in range(nn)]
            WB = [None] * nn

            def wbind(i, depth=0):
                if WB[i] is None:
                    p = self.parents[i]
                    WB[i] = self.local_bind[i] if (p < 0 or p == i or depth > 256) else \
                        self.local_bind[i] @ wbind(p, depth + 1)
                return WB[i]
            self.world_bind = [wbind(i) @ flip for i in range(nn)]
        else:
            self.local_bind = self.local
            self.world_bind = self.world
        under = set(self.hidden)
        changed = bool(under)
        while changed:
            changed = False
            for i, p in enumerate(self.parents):
                if p in under and i not in under:
                    under.add(i)
                    changed = True
        self.hidden_tree = under
        # ---- materials -> (texture, palette)
        self.mats = []
        self._views = {}
        self._vmem = None
        # the model's own textures and the shared set live in separate areas of
        # video memory in the game; keep them apart
        self._own_by_tbp = {t.tbp: t for t in self.textures}
        self._shared_by_tbp = {}
        for lbl, sdata, stex in self.shared:
            for t in stex:
                self._shared_by_tbp.setdefault(t.tbp, t)
        tex_by_tbp = dict(self._shared_by_tbp)
        tex_by_tbp.update(self._own_by_tbp)
        for k in range(c[1]):
            mo = o[1] + 20 * k
            if mo + 20 > len(data):
                self.mats.append((None, None, "", 0))
                continue
            gs = struct.unpack_from("<I", data, mo + 8)[0]
            mname = data[mo + 12: mo + 20].split(b"\0")[0].decode("latin1", "replace")
            tex = pal = None
            tex0 = None
            alpha = 0
            if 0 < gs < len(data) - 16:
                nloop = struct.unpack_from("<Q", data, gs)[0] & 0x7FFF
                for j in range(min(nloop, 16)):
                    val, reg = struct.unpack_from("<QQ", data, gs + 16 + 16 * j)
                    if reg & 0xFF in (0x06, 0x07):
                        tex0 = val
                    elif reg & 0xFF in (0x42, 0x43):
                        alpha = val
            if tex0 is not None:
                tbp = tex0 & 0x3FFF
                cbp = (tex0 >> 37) & 0x3FFF
                tex = self._texture_for(tex0, tex_by_tbp)
                if tex is None and tbp:
                    self.warnings.append(f"texture at TBP {tbp:#x} not found")
                if tex is not None and tex.bpp in (4, 8):
                    pal = cbp if cbp in self.palettes else None
                    if pal is None:
                        self._missing_pal = getattr(self, "_missing_pal", {})
                        self._missing_pal[k] = cbp
            self.mats.append((tex, pal, mname, alpha))
        # ---- surfaces
        self.surfaces = []
        for i, b in enumerate(ptrs):
            for k in range(npk[i]):
                p = b + 0x140 + 0x30 * k
                try:
                    s = self._packet(data, p, i, len(self.surfaces))
                except (struct.error, ValueError, IndexError) as ex:
                    self.warnings.append(f"node {i} packet {k}: {ex}")
                    continue
                if s is not None:
                    self.surfaces.append(s)
        self._borrow_palettes()

    def _borrow_palettes(self):
        """A few models (Hardhead, Blitzwing #2, Motormaster, one prop) have
        materials asking for the palette right after their last one - one the
        game files don't contain (the conversion seems to have dropped each
        model's last palette; on a PS2 those faces show whatever is in video
        memory there). Those textures are plain grunge maps that take their
        colour from the palette, so borrow the palette that covers the most
        triangles on the same part (then its parent, then its siblings)."""
        missing = getattr(self, "_missing_pal", {})
        if not missing:
            return
        from collections import Counter
        by_joint = {}
        for s in self.surfaces:
            if isinstance(s.pal, int):
                by_joint.setdefault(s.joint, Counter())[s.pal] += len(s.tris)
        notes = {}
        for s in self.surfaces:
            if s.material not in missing or s.pal is not None:
                continue
            j = s.joint
            par = self.parents[j] if 0 <= j < len(self.parents) else -1
            sib = Counter()
            for jj, c in by_joint.items():
                if jj != j and 0 <= jj < len(self.parents) and self.parents[jj] == par:
                    sib.update(c)
            pick = None
            for c in (by_joint.get(j), by_joint.get(par), sib):
                if c:
                    pick = c.most_common(1)[0][0]
                    break
            if pick is None and self.palettes:
                pick = max(self.palettes)            # the last one there is
            s.pal = pick
            want = missing[s.material]
            notes[want] = notes.get(want, set()) | ({pick} if pick is not None else set())
        n = len({c for c in self.palettes})
        for want, got in sorted(notes.items()):
            used = ", ".join(f"{g:#x}" for g in sorted(got)) or "none"
            self.warnings.append(f"palette {want:#x} is missing from the game files (the model stores {n}); "
                                 f"borrowed {used} from the same part")

    # ------------------------------------------------------------------
    def _unhidden_local(self, i):
        """Local matrix of a hidden node (scale ~0 on some axis) with those
        axes at scale 1, from the node's stored rotation, scale and
        translation."""
        b = self.node_off[i]
        sc = np.array([v if abs(v) > 1e-3 else 1.0 for v in struct.unpack_from("<3f", self.data, b + 0xD0)])
        x, y, z, w = struct.unpack_from("<4f", self.data, b + 0xC0)
        n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
        x, y, z, w = x / n, y / n, z / n, w / n
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        L = np.eye(4)
        L[:3, :3] = R * sc[:, None]              # the game uses M(q) as is in its row-vector matrix
        L[3, :3] = self.local[i][3, :3]
        return L

    def bind_geometry(self, s):
        """(positions, normals) of a surface in the bind pose with hidden
        parts unhidden; the same as s.pos / s.nrm for everything else."""
        if s.joint not in self.hidden_tree:
            return s.pos, s.nrm
        W = self.world_bind[s.joint]
        P = np.c_[s.local_pos.astype(np.float64), np.ones(len(s.local_pos))] @ W
        N = s.local_nrm.astype(np.float64) @ W[:3, :3]
        ln = np.linalg.norm(N, axis=1, keepdims=True)
        return P[:, :3].astype(np.float32), (N / np.where(ln > 1e-8, ln, 1)).astype(np.float32)

    def _texture_for(self, tex0, tex_by_tbp):
        """The texture a TEX0 register samples:
        1. the model's own texture stored at that TBP in that format and size,
           or the shared set's (battle units) - the shared set has its own
           place in video memory; its two large textures win, otherwise the
           model's own does (checked against the story-mode twins);
        3. else a 'view' read back from emulated GS memory holding the
           model's own uploads (4-bit data uploaded as 32-bit pixels, or a
           texture made of several uploads)."""
        tbp = tex0 & 0x3FFF
        tbw = (tex0 >> 14) & 0x3F
        psm = (tex0 >> 20) & 0x3F
        tw = 1 << min((tex0 >> 26) & 0xF, 11)
        th = 1 << min((tex0 >> 30) & 0xF, 11)
        want = {20: 4, 19: 8}.get(psm)

        def exact(t):
            return t is not None and (want is None or (t.bpp == want and (t.w, t.h) == (tw, th)))
        own = self._own_by_tbp.get(tbp)
        sh = self._shared_by_tbp.get(tbp)
        # the shared set's large "metal" textures (256 wide: TBP 0x30, 0x70)
        # win over a unit's own copy; for the small ones the unit's own wins
        # (both checked against the story-mode twins)
        if exact(sh) and (sh.w >= 256 or not exact(own)):
            return sh
        if exact(own):
            return own
        if want is None:
            return own or sh
        if own is None and not self._covers(tbp):
            if sh is None:
                return None
            area = "shared"
        else:
            area = "own"
        key = (area, tbp, psm, tw, th, tbw)
        v = self._views.get(key)
        if v is None:
            base = own if own is not None else (sh if area == "shared" else None)
            v = Texture(len(self._views), -1, tw, th, want, 0, tbp)
            v.view = (psm, tbw, area)
            v.name = (base.name if base is not None else f"vram{tbp:04x}") + f"_{tw}x{th}"
            v.source = sh.source if area == "shared" and sh is not None else None
            self._views[key] = v
        return v

    def _covers(self, tbp):
        """Is block `tbp` inside one of the model's own uploads?"""
        for t in self.textures:
            nblk = max(1, (t.w * t.h * t.bpp // 8 + 255) // 256)
            if t.tbp <= tbp < t.tbp + nblk:
                return True
        return False

    def _vram(self, area="own"):
        if self._vmem is None:
            self._vmem = {}
        if area not in self._vmem:
            V = VRAM()
            if area == "shared":
                for lbl, sdata, stex in self.shared:
                    for t in stex:
                        V.write(t.tbp, t.w, t.h, t.bpp, texture_bytes(sdata, t))
            else:
                for t in self.textures:
                    V.write(t.tbp, t.w, t.h, t.bpp, texture_bytes(self.data, t))
            self._vmem[area] = V
        return self._vmem[area]

    def _read_palettes(self, d, lo, hi, cbp):
        """Palette list at `lo`: records (u32 offset, u16 kind, u16 count),
        ended by a zero offset. The colour data (RGBA8888, alpha 0x80 =
        opaque) runs contiguously up to `hi` (the texture table) in 64-byte
        16-colour chunks. kind >> 8 = number of 1 KB 256-colour CLUTs at the
        start of a record (4 CBP units each); `count` 16-colour CLUTs (1 unit
        each) follow.
        Builds self.palettes: CBP -> first chunk index."""
        recs = []
        k = 0
        while lo + 8 * k + 8 <= len(d) and k < 64:
            off, kind, n = struct.unpack_from("<IHH", d, lo + 8 * k)
            if off == 0 or off >= len(d) or (recs and off <= recs[-1][0]):
                break
            recs.append((off, kind, n))
            k += 1
        self.pal_chunks = []
        if not recs:
            return
        start = recs[0][0]
        end = min(hi, len(d))
        for q in range(start, end - 63, 64):
            self.pal_chunks.append(pal32(d[q:q + 64]))
        nch = len(self.pal_chunks)
        # kind's high byte = number of 256-colour CLUTs at the start of the
        # record (1 KB = 4 CBP units each); then `count` 16-colour CLUTs
        u = 0
        for off, kind, n in recs:
            j = (off - start) // 64
            for _big in range(kind >> 8):
                if j + 16 > nch:
                    break
                for t in range(4):
                    self.palettes.setdefault(cbp + u + t, j + 4 * t)
                u += 4
                j += 16
            for t in range(n):
                if j < nch:
                    self.palettes.setdefault(cbp + u, j)
                u += 1
                j += 1

    def get_palette(self, cbp, ncol):
        """RGBA palette for a CLUT at `cbp` with 16 or 256 colours."""
        j = self.palettes.get(cbp)
        if j is None:
            return None
        if ncol == 16:
            return self.pal_chunks[j]
        parts = self.pal_chunks[j:j + 16]
        if len(parts) < 16:
            parts = parts + [GREY16] * (16 - len(parts))
        return unswizzle_clut(np.concatenate(parts))

    def _node_names(self):
        """Node names. Some are overwritten in the file; a child's
        'parent name' field still holds them, so use that when possible."""
        d = self.data
        raw = []
        pnames = {}
        for i, b in enumerate(self.node_off):
            nm = d[b + 0x100:b + 0x110].split(b"\0")[0]
            pn = d[b + 0xF0:b + 0x100].split(b"\0")[0]
            raw.append(nm)
            p = self.parents[i]
            if p >= 0 and pn and _clean(pn):
                pnames.setdefault(p, pn)
        out = []
        for i, nm in enumerate(raw):
            if _clean(nm):
                out.append(nm.decode("ascii"))
            elif i in pnames:
                out.append(pnames[i].decode("ascii"))
            else:
                out.append(f"node{i:03d}")
        return out

    def _packet(self, d, p, node, si):
        tag_lo = struct.unpack_from("<Q", d, p)[0]
        prim = (tag_lo >> 47) & 0x7FF
        offs = struct.unpack_from("<4I", d, p + 16)
        ncol, matid, cnt = struct.unpack_from("<HHI", d, p + 32)
        if cnt == 0 or cnt > 200000:
            return None
        base = self.pool

        limit = self.header.offs[1]

        def arr(off, n, default=None):
            a = base + off
            if a < 0 or a + 16 * n > limit:
                if default is None:
                    raise ValueError("vertex data out of range")
                return np.tile(np.array(default, np.float32), (n, 1))
            return np.frombuffer(d, "<f4", 4 * n, a).reshape(n, 4)
        pos = arr(offs[0], cnt)
        nrm = arr(offs[1], cnt, (0, 0, 0, 0))
        col = arr(offs[2], cnt if ncol != 1 else 1, (128, 128, 128, 128))
        stq = arr(offs[3], cnt, (0, 0, 1, 0))
        s = Surface()
        s.index = si
        s.joint = node
        W = self.world[node]
        P = np.c_[pos[:, :3].astype(np.float64), np.ones(cnt)] @ W
        s.local_pos = pos[:, :3].astype(np.float32)
        s.local_nrm = nrm[:, :3].astype(np.float32)
        s.pos = P[:, :3].astype(np.float32)
        N = nrm[:, :3].astype(np.float64) @ W[:3, :3]
        ln = np.linalg.norm(N, axis=1, keepdims=True)
        s.nrm = (N / np.where(ln > 1e-8, ln, 1)).astype(np.float32)
        q = stq[:, 2:3].astype(np.float64)
        q = np.where(np.abs(q) > 1e-8, q, 1.0)
        uv = stq[:, :2] / q
        s.uv = np.where(np.isfinite(uv) & (np.abs(uv) < 1e6), uv, 0.0).astype(np.float32)   # junk STQ
        c = np.clip(col.astype(np.float64) * 2, 0, 255).astype(np.uint8)
        if len(c) == 1:
            c = np.repeat(c, cnt, axis=0)
        s.col = c
        prim_type = prim & 7
        idx = np.arange(cnt, dtype=np.uint32)
        if prim_type == 3:                       # triangle list
            s.tris = idx[:cnt - cnt % 3].reshape(-1, 3)
        elif prim_type == 4:                     # strip
            t = [(k, k + 1, k + 2) if k % 2 == 0 else (k + 1, k, k + 2) for k in range(cnt - 2)]
            s.tris = np.array(t, np.uint32).reshape(-1, 3)
        elif prim_type == 5:                     # fan
            s.tris = np.array([(0, k, k + 1) for k in range(1, cnt - 1)], np.uint32).reshape(-1, 3)
        else:
            s.tris = np.zeros((0, 3), np.uint32)
        # drop degenerate triangles
        if len(s.tris):
            t = s.tris
            lp = s.local_pos                     # local: hidden (scaled ~0) parts keep their faces
            a, b, c3 = lp[t[:, 0]], lp[t[:, 1]], lp[t[:, 2]]
            area = np.linalg.norm(np.cross(b - a, c3 - a), axis=1)
            s.tris = t[area > 1e-12]
        s.material = matid
        tex, pal, mname, _alpha = self.mats[matid] if matid < len(self.mats) else (None, None, "", 0)
        s.mat_name = mname
        s.tex = tex
        s.pal = pal
        s.blend = bool(prim & 0x40)
        s.texrefs = [tex.index] if tex is not None else []
        return s

    # ------------------------------------------------------------------
    def texture_rgba(self, tex, pal=None):
        """Decode one of this model's textures with palette `pal` (index into
        self.palettes; None = first palette used by any material, or grey)."""
        if tex.view is not None:
            idx = self._vram(tex.view[2]).read(tex.tbp, tex.view[0], tex.w, tex.h, tex.view[1])
        else:
            d = self.data if tex.sdata is None else tex.sdata
            raw = texture_bytes(d, tex)
            if tex.bpp not in (4, 8):
                return direct_rgba(raw, tex.w, tex.h, tex.bpp)
            idx = unpack_indices(raw, tex.w, tex.h, tex.bpp)
        if pal is None:
            pal = self.default_palette(tex)
        need = 16 if tex.bpp == 4 else 256
        P = self.get_palette(pal, need) if pal is not None else None
        if P is None:
            P = GREY16 if tex.bpp == 4 else GREY256
        return P[idx]

    def default_palette(self, tex):
        for t, p, _n, _a in self.mats:
            if t is tex and p is not None:
                return p
        return next(iter(self.palettes), None)

    @property
    def all_textures(self):
        """Stored textures plus the GS-memory views materials sample. A
        stored upload that no material samples as it is, but that a view
        reads (e.g. 8-bit pixels uploaded as a 32-bit image), is only raw
        data and is left out: the view is the real texture."""
        used = {id(t) for t, _p, _n, _a in self.mats if t is not None}
        views = [v for v in self._views.values() if v.view[2] == "own"]

        def blocks(t):
            return t.tbp, t.tbp + max(1, (t.w * t.h * t.bpp // 8 + 255) // 256)
        out = []
        for t in self.textures:
            if id(t) not in used:
                a0, a1 = blocks(t)
                if any(b0 < a1 and a0 < b1 for b0, b1 in map(blocks, views)):
                    continue
            out.append(t)
        return out + list(self._views.values())

    def palettes_for(self, tex):
        """Palette indices used with this texture by the model's materials."""
        out = []
        for t, p, _n, _a in self.mats:
            if t is tex and p is not None and p not in out:
                out.append(p)
        return out or [next(iter(self.palettes), None)]

    # ------------------------------------------------------------------
    def enclosing_surfaces(self):
        """Sky domes and similar shells: surfaces that span most of the model
        and whose front faces (counter-clockwise, the game's convention) point
        inward. Returns {surface index: True}."""
        out = {}
        if len(self.surfaces) < 2:
            return out
        lo, hi = self.bounds()
        ext = np.maximum(hi - lo, 1e-6)
        for s in self.surfaces:
            if len(s.tris) < 8:
                continue
            slo, shi = s.pos.min(0), s.pos.max(0)
            if ((shi - slo)[[0, 2]] < 0.6 * ext[[0, 2]]).any():
                continue
            c = (slo + shi) / 2
            t = s.tris
            a, b, d = s.pos[t[:, 0]], s.pos[t[:, 1]], s.pos[t[:, 2]]
            n = np.cross(b - a, d - a)
            toward = ((c - (a + b + d) / 3) * n).sum(1)
            frac = (toward > 0).mean()
            if frac > 0.85:                      # front faces (CCW) look inward
                out[s.index] = True
        return out

    def bounds_without(self, skip):
        ss = [s for s in self.surfaces if s.index not in skip and len(s.pos)]
        if not ss:
            return self.bounds()
        return np.min([s.pos.min(0) for s in ss], axis=0), np.max([s.pos.max(0) for s in ss], axis=0)

    @property
    def joints(self):
        return list(range(len(self.parents)))

    def joint_positions(self):
        return np.array([w[3, :3] for w in self.world], np.float32).reshape(-1, 3)

    def bounds(self):
        if not self.surfaces:
            J = self.joint_positions()
            if len(J):
                return J.min(0), J.max(0)
            return np.zeros(3), np.ones(3)
        lo = np.min([s.pos.min(0) for s in self.surfaces if len(s.pos)], axis=0)
        hi = np.max([s.pos.max(0) for s in self.surfaces if len(s.pos)], axis=0)
        return lo, hi

    @property
    def vertex_count(self):
        return sum(len(s.pos) for s in self.surfaces)

    @property
    def triangle_count(self):
        return sum(len(s.tris) for s in self.surfaces)

    def best_name(self):
        """A readable label: the most common joint-name prefix, else the
        first mesh node name."""
        from collections import Counter
        pre = Counter()
        for n in self.names:
            if "_" in n and not n.startswith("node"):
                pre[n.split("_")[0]] += 1
        if pre:
            p, k = pre.most_common(1)[0]
            if k >= 3:
                return p
        for s in self.surfaces:
            n = self.names[s.joint]
            if not n.startswith("node"):
                return n
        return ""


def _fname(n):
    return "".join(c if c.isalnum() else "_" for c in n).strip("_").replace("__", "_")


def _pals_bytes(pals, i):
    return pals[i].tobytes() if i < len(pals) else b""


def _sig(d, off, n, extra=b""):
    """Identity of n bytes of pixel data (+ palette bytes), for spotting copies."""
    return (zlib.crc32(d[off:off + n]), zlib.crc32(extra))


def _maybe_pack(head):
    if len(head) < 8:
        return False
    h, first = struct.unpack_from("<II", head, 0)
    return 8 <= h <= 0x2000 and h % 4 == 0 and (first > h or first == 0)


def _clean(b):
    return bool(b) and all(32 < c < 127 for c in b)


# ----------------------------------------------------------------------------
# 2D images: "Q_" (one 8-bit image) and "q_" (sprite sheet, 4-bit)
# ----------------------------------------------------------------------------
class Image2D:
    """One picture inside a Q_/q_ container."""
    __slots__ = ("index", "w", "h", "bpp", "off", "pal", "name")

    def __init__(self, index, w, h, bpp, off, pal):
        self.index, self.w, self.h, self.bpp, self.off, self.pal = index, w, h, bpp, off, pal
        self.name = f"img{index:02d}"


def parse_images(data):
    """Return (list of Image2D, list of RGBA palettes) or None."""
    if len(data) < 0x18 or data[:2] not in (b"Q_", b"q_"):
        return None
    n = struct.unpack_from("<H", data, 2)[0]
    if not 0 < n < 1024 or 4 + 16 * n + 4 > len(data):
        return None
    if data[:2] == b"Q_":
        off, flags, w, h, _z, ncol = struct.unpack_from("<IIHHII", data, 4)
        if not (0 < w <= 2048 and 0 < h <= 2048 and ncol in (16, 256)):
            return None
        raw = data[0x18:0x18 + 2 * ncol]
        pal = pal16(raw)
        # entry 0 is the colour key when it is a pure key colour (green, magenta...)
        c0 = struct.unpack_from("<H", raw, 0)[0] & 0x7FFF
        ch = [(c0 >> k) & 31 for k in (0, 5, 10)]
        if all(v in (0, 31) for v in ch) and 0 < sum(ch) < 93:
            pal[0, 3] = 0
        bpp = 8 if ncol == 256 else 4             # palettes here are stored in linear order
        return [Image2D(0, w, h, bpp, off, 0)], [pal]
    recs = []
    for i in range(n):
        off, pidx, fl, w, h, cx, cy = struct.unpack_from("<IHHHHHH", data, 4 + 16 * i)
        recs.append((off, pidx & 0xFF, w, h))
    po = 4 + 16 * n
    ncol = struct.unpack_from("<I", data, po)[0]
    if not 0 < ncol <= 4096:
        return None
    raw = data[po + 4: po + 4 + 2 * ncol]
    allp = pal16(raw)
    allp[0::16, 3] = 0                     # sprite sheets: entry 0 of each palette is the key
    pals = [allp[k:k + 16] for k in range(0, len(allp), 16)]
    imgs = []
    for i, (off, pi, w, h) in enumerate(recs):
        if not (0 < w <= 2048 and 0 < h <= 2048) or off >= len(data):
            continue
        imgs.append(Image2D(i, w, h, 4, off, pi if pi < len(pals) else 0))
    return imgs, pals


def image_rgba(data, img, pals):
    raw = data[img.off: img.off + (img.w * img.h * img.bpp + 7) // 8]
    idx = unpack_indices(raw, img.w, img.h, img.bpp)
    P = pals[img.pal] if img.pal < len(pals) else (GREY16 if img.bpp == 4 else GREY256)
    need = 16 if img.bpp == 4 else 256
    if len(P) < need:
        P = np.concatenate([P, np.zeros((need - len(P), 4), np.uint8)])
    return P[idx]


def texture_bytes(d, tex):
    n = tex.w * tex.h * tex.bpp // 8
    if tex.compressed:
        return decompress(d, tex.off, n)[:n]
    return d[tex.off:tex.off + n]


def direct_rgba(raw, w, h, bpp):
    """Unpaletted PS2 pixels (PSMCT32 / 24 / 16) -> uint8 RGBA."""
    n = w * h
    if bpp == 32:
        a = np.frombuffer(raw.ljust(4 * n, b"\0"), np.uint8, 4 * n).reshape(n, 4).copy()
        a[:, 3] = np.minimum(255, a[:, 3].astype(np.int32) * 2)
    elif bpp == 24:
        a = np.full((n, 4), 255, np.uint8)
        a[:, :3] = np.frombuffer(raw.ljust(3 * n, b"\0"), np.uint8, 3 * n).reshape(n, 3)
    else:
        a = pal16(raw.ljust(2 * n, b"\0")[:2 * n])
    return a.reshape(h, w, 4)


def parse_texset(data):
    """D_BTUNIT texture set: u32 count, 16-byte texture records, then the
    data (16-byte aligned). Has no palettes of its own: the battle-unit
    models that use these textures supply them (shown in greyscale here)."""
    if len(data) < 20:
        return None
    n = struct.unpack_from("<I", data, 0)[0]
    if not 0 < n < 64:
        return None
    out = []
    base = (4 + 16 * n + 15) & ~15          # data starts 16-byte aligned
    for k in range(n):
        off, w, h, bpp, comp, _p, tbp = struct.unpack_from("<IHHBBHI", data, 4 + 16 * k)
        if bpp not in (4, 8, 16, 24, 32) or not (0 < w <= 1024 and 0 < h <= 1024) or base + off >= len(data):
            return None
        out.append(Texture(k, base + off, w, h, bpp, comp, tbp))
    return out


def texset_rgba(data, tex):
    raw = texture_bytes(data, tex)
    if tex.bpp not in (4, 8):
        return direct_rgba(raw, tex.w, tex.h, tex.bpp)
    idx = unpack_indices(raw, tex.w, tex.h, tex.bpp)
    return (GREY16 if tex.bpp == 4 else GREY256)[idx]


# ----------------------------------------------------------------------------
# Game index: every model and texture in the folder
# ----------------------------------------------------------------------------
MODEL_ARCHIVES = ("D_MODEL.BIN", "D_BTUNIT.BIN", "D_BITM.BIN", "D_MAP.BIN", "D_EVEANI.BIN", "D_ANI.BIN")
IMAGE_ARCHIVES = ("D_FACE.BIN", "D_CUTIN.BIN", "D_SYS.BIN", "D_RMAP.BIN", "D_BG.BIN",
                  "JP/D_FACE.BIN", "JP/D_SYS.BIN")

ARCHIVE_INFO = {
    "D_MODEL": "story-mode models",
    "D_BTUNIT": "battle units",
    "D_BITM": "bitmap models",
    "D_MAP": "maps",
    "D_EVEANI": "event models",
    "D_ANI": "animations and special-attack models",
    "D_FACE": "face portraits",
    "D_CUTIN": "cut-in pictures",
    "D_SYS": "system / menu graphics",
    "D_RMAP": "radar map graphics",
    "D_BG": "backgrounds",
}


def pack_offsets(d):
    """{slot: offset} of a pack's sub-files, or None if `d` is not a pack.
    A pack starts with a table of u32s, one per slot; a non-zero value is
    the distance from that table entry to the sub-file (so slot k's file is
    at 4*k + value), zero is an empty slot. The first value is the table
    size (slot 0 follows the table)."""
    if len(d) < 16:
        return None
    h = struct.unpack_from("<I", d, 0)[0]
    if h < 8 or h % 4 or h > 0x2000 or h >= len(d):
        return None
    vals = struct.unpack_from(f"<{h // 4}I", d, 0)
    offs = {k: 4 * k + v for k, v in enumerate(vals) if v and 4 * k + v != len(d)}   # (empty last slot)
    starts = list(offs.values())
    if not starts or any(b <= a for a, b in zip(starts, starts[1:])) or starts[-1] >= len(d):
        return None
    return offs


def pack_items(d):
    """[(slot, offset, size)] of a pack's sub-files."""
    offs = pack_offsets(d)
    if not offs:
        return []
    items = list(offs.items())
    ends = [o for _k, o in items[1:]] + [len(d)]
    return [(k, a, e - a) for (k, a), e in zip(items, ends)]


# ----------------------------------------------------------------------------
# Unit names. The game's unit list (D_MESS entry 3, English; JP/D_MESS entry 3,
# Japanese names) is in "unit number" order. Battle units (D_BTUNIT) follow
# that order with extra entries inserted (second forms, stand-ins for empty
# slots, vehicles, creatures, weapons); story-mode characters are
# D_MODEL entry = D_BTUNIT entry + 32 (same models). Worked out by matching
# the models' geometry and looking at every one of them.
# ----------------------------------------------------------------------------
def _btunit_slots():
    m = {}
    for k in range(1, 12):
        m[k] = (k, 1)
    m[12] = (11, 2)
    for k in range(13, 22):
        m[k] = (k - 1, 1)                       # 21 = "Empty" slot
    m[22], m[23] = "vehicle (jeep)", "vehicle (jet)"
    for k in range(24, 28):
        m[k] = (k - 3, 1)
    m[28], m[29], m[30], m[31] = (25, 1), (25, 2), (26, 1), (26, 2)
    for k in range(32, 36):
        m[k] = (k - 5, 1)
    m[36] = (30, 2)
    for k in range(37, 44):
        m[k] = (k - 6, 1)
    m[44], m[45], m[46], m[47] = (37, 2), (38, 1), (38, 2), (39, 1)
    for k in range(48, 52):
        m[k] = (39, k - 46)
    m[52] = (21, 2)                              # second Megatron
    m[53] = (40, 1)
    m[54], m[55] = "vehicle (ambulance)", "creature"
    m[56] = (41, 1)                              # "Empty" slot
    m[57], m[58] = (21, 3), (1, 2)               # more Megatron / Optimus copies
    m[59], m[60], m[61], m[62], m[63] = "creature", "vehicle (tank)", "creature", "creature (bat)", "creature"
    for k in range(64, 123):
        m[k] = (k - 22, 1)
    m[124], m[125], m[126], m[127] = "creature", "vehicle (jet)", "vehicle (tank)", "creature"
    for k in range(128, 137):
        m[k] = "weapon"
    return m


BTUNIT_SLOTS = _btunit_slots()
DMODEL_OFFSET = 32                               # D_MODEL n = D_BTUNIT n - 32


def _pretty(n):
    n = n.replace(":", "-")
    out = ""
    for i, ch in enumerate(n):
        if i and ch.isupper() and (n[i - 1].islower() or (i + 1 < len(n) and n[i + 1].islower()
                                                            and n[i - 1].isupper())):
            out += " "
        out += ch
    return out


def read_unit_names(archives):
    """[(english, japanese)] by unit number, from the game's text files."""
    def names(arc_name):
        arc = archives.get(arc_name)
        if arc is None:
            return []
        e = next((x for x in arc.entries if x.index == 3), None)
        if e is None:
            return []
        d = e.read()
        i = d.find(b"Dummy\x1f")
        if i < 0:
            return []
        out = []
        for part in d[i:].split(b"\x1f"):
            t = part.split(b"\0")[0].decode("latin1")
            if not t or len(t) > 32 or not all(32 <= ord(c) < 127 for c in t):
                break
            out.append(t)
        return out
    try:
        en, jp = names("D_MESS.BIN"), names("JP/D_MESS.BIN")
    except Exception:                            # noqa: BLE001
        return []
    n = max(len(en), len(jp))
    return [(_pretty(en[k]) if k < len(en) else "", _pretty(jp[k]) if k < len(jp) else "") for k in range(n)]


def unit_label(names, slot):
    """Display name for a BTUNIT_SLOTS value."""
    if isinstance(slot, str):
        return slot
    k, var = slot
    if k >= len(names):
        return f"unit {k}"
    en, jp = names[k]
    if en == "Empty":
        return "empty slot (stand-in)"
    nm = en or jp
    if jp and en and jp.replace(" ", "").lower() != en.replace(" ", "").lower():
        nm += f" ({jp})"
    return nm + (f" #{var}" if var > 1 else "")


class ModelRef:
    """A model entry in an archive, or a model inside a pack entry (not
    parsed until needed)."""
    __slots__ = ("entry", "name", "rel", "id", "index", "sub")

    def __init__(self, entry, name, index=None, sub=None):
        self.entry = entry
        self.name = name
        self.sub = sub                       # (pack item, offset, size) or None
        self.rel = f"{entry.archive.stem}/{entry.index:03d}" + (f".{sub[0]}" if sub else "")
        self.id = entry.index
        self.index = index

    def read(self):
        d = self.entry.read()
        if self.sub:
            return d[self.sub[1]:]            # offsets inside are relative to the item
        return d

    def load(self):
        shared = self.index.shared_for(self.entry) if self.index is not None else None
        return Model(self.read(), self.name, shared)


class TexRef:
    """One texture (with one palette) the texture viewer can list.
    kind: 'model' | 'image' | 'texset'."""
    __slots__ = ("entry", "kind", "sub", "pal", "w", "h", "bpp", "name", "rel", "note", "item", "dkey")

    def __init__(self, entry, kind, sub, pal, w, h, bpp, name, note="", item=None):
        self.entry, self.kind, self.sub, self.pal = entry, kind, sub, pal
        self.w, self.h, self.bpp = w, h, bpp
        self.name = name
        self.item = item                       # (pack item, offset, size) or None
        self.dkey = None                       # cheap content signature for "hide duplicates"
        self.rel = f"{entry.archive.stem}/{entry.index:03d}" + (f".{self.item[0]}" if self.item else "")
        self.note = note

    def data(self):
        d = self.entry.read()
        if self.item:
            return d[self.item[1]:]
        return d

    @property
    def fmt(self):
        return f"{self.bpp}-bit indexed"

    def rgba(self, model_cache=None, index=None):
        data = self.data()
        if self.kind == "model":
            k = self.rel
            m = model_cache.get(k) if model_cache is not None else None
            if m is None:
                m = Model(data, "", index.shared_for(self.entry) if index is not None else None)
                if model_cache is not None:
                    model_cache[k] = m
                    while len(model_cache) > 8:
                        model_cache.pop(next(iter(model_cache)))
            return m.texture_rgba(m.all_textures[self.sub], self.pal)
        if self.kind == "image":
            imgs, pals = parse_images(data)
            img = next(i for i in imgs if i.index == self.sub)
            return image_rgba(data, img, pals)
        ts = parse_texset(data)
        return texset_rgba(data, ts[self.sub])


class GameIndex:
    def __init__(self, root):
        self.root = find_game_root(root) or root
        self.archives = load_archives(self.root)
        self.models = []
        self.textures = []
        self.skipped = []
        self._shared = {}
        self.unit_names = read_unit_names(self.archives)

    def character_name(self, entry):
        """The character a D_BTUNIT / D_MODEL entry holds, or ''."""
        if not self.unit_names:
            return ""
        k = entry.index
        if entry.archive.stem == "D_MODEL":
            k -= DMODEL_OFFSET
            if k < 1:
                return ""
        elif entry.archive.stem != "D_BTUNIT":
            return ""
        slot = BTUNIT_SLOTS.get(k)
        return unit_label(self.unit_names, slot) if slot is not None else ""

    def label(self, entry, sub=None):
        base = f"{entry.archive.stem} {entry.index:03d}" + (f".{sub}" if sub is not None else "")
        nm = self.character_name(entry) if sub is None else ""
        return base + (f" · {nm}" if nm else "")

    def _model_textures(self, e, data, tag, sub):
        m = Model(data, "", self.shared_for(e))
        for k, t in enumerate(m.all_textures):
            if t.source and t.view is None:
                continue                      # listed once, under its own entry
            pals = m.palettes_for(t)
            for p in pals:
                nm = f"{tag}_{t.name}" + (f"_p{p:03x}" if len(pals) > 1 and p is not None else "")
                r = TexRef(e, "model", k, p, t.w, t.h, t.bpp, nm,
                           "GS memory view" if t.view else "", item=sub)
                # copies: compare the decoded pixels (the stored data of
                # identical textures can differ: compression, unused
                # palette entries; views are built from several uploads)
                try:
                    r.dkey = ("rgba", zlib.crc32(m.texture_rgba(t, p).tobytes()))
                except Exception:                # noqa: BLE001
                    r.dkey = None
                self.textures.append(r)

    def shared_for(self, entry):
        """Texture sets that sit in video memory next to models of this
        archive: battle units use the palette-less set(s) in D_BTUNIT."""
        arc = entry.archive
        if arc.stem != "D_BTUNIT":
            return []
        if arc.name not in self._shared:
            sets = []
            for e in arc.entries:
                try:
                    head = e.read(limit=0x40) if e.compressed else arc.read_raw(e.offset, 0x40)
                    if looks_like_model(head, e.usize or e.size):
                        continue
                    data = e.read()
                    ts = parse_texset(data)
                except Exception:            # noqa: BLE001
                    continue
                if ts:
                    lbl = f"{arc.stem}/{e.index:03d}"
                    for t in ts:
                        t.source, t.sdata = lbl, data
                    sets.append((lbl, data, ts))
            self._shared[arc.name] = sets
        return self._shared[arc.name]

    def model_entries(self):
        return [e for n in MODEL_ARCHIVES if n in self.archives for e in self.archives[n].entries]

    def image_entries(self):
        return [e for n in IMAGE_ARCHIVES if n in self.archives for e in self.archives[n].entries]

    def scan_models(self, progress=None, stop=lambda: False):
        """Find model entries (header check only). Calls progress(done, total)."""
        ents = self.model_entries() + [e for n in ("D_SYS.BIN",) if n in self.archives
                                       for e in self.archives[n].entries]
        for k, e in enumerate(ents):
            if stop():
                break
            try:
                head = e.read(limit=0x40) if e.compressed else e.archive.read_raw(e.offset, 0x40)
                if looks_like_model(head, e.usize or e.size):
                    self.models.append(ModelRef(e, self.label(e), self))
                elif _maybe_pack(head):
                    d = e.read()
                    for item, off, size in pack_items(d):
                        if looks_like_model(d[off:off + 0x40], size):
                            self.models.append(ModelRef(e, self.label(e, item), self,
                                                        (item, off, size)))
            except Exception as ex:          # noqa: BLE001
                self.skipped.append((f"{e.archive.stem}/{e.index:03d}", str(ex)))
            if progress:
                progress(k + 1, len(ents))
        return self.models

    def scan_textures(self, progress=None, stop=lambda: False, include_models=True):
        """List every texture: 2D images first, then model textures (one row
        per palette a model uses with a texture)."""
        ents = self.image_entries() + (self.model_entries() if include_models else [])
        for k, e in enumerate(ents):
            if stop():
                break
            try:
                self._scan_tex_entry(e)
            except Exception as ex:          # noqa: BLE001
                self.skipped.append((f"{e.archive.stem}/{e.index:03d}", str(ex)))
            if progress:
                progress(k + 1, len(ents))
        return self.textures

    def texture_entries(self):
        return self.image_entries() + self.model_entries()

    def scan_texture_entry(self, e):
        """List the textures of one archive entry; returns the new TexRefs."""
        n = len(self.textures)
        self._scan_tex_entry(e)
        return self.textures[n:]

    def _scan_tex_entry(self, e):
        head = e.read(limit=0x40) if e.compressed else e.archive.read_raw(e.offset, 0x40)
        stem = e.archive.stem
        if e.archive.stem == "D_BTUNIT" and not looks_like_model(head, e.usize or e.size):
            data = e.read()
            ts = parse_texset(data)
            if ts:
                for t in ts:
                    self.textures.append(TexRef(e, "texset", t.index, None, t.w, t.h, t.bpp,
                                                f"{stem}_{e.index:03d}_{t.name}",
                                                "shared battle texture: no palette of its own (greyscale)"))
                return
        if _maybe_pack(head) and not looks_like_model(head, e.usize or e.size):
            d = e.read()
            for item, off, size in pack_items(d):
                sub = d[off:off + size]
                tag = f"{stem}_{e.index:03d}.{item}"
                if sub[:2] in (b"Q_", b"q_"):
                    r = parse_images(sub)
                    for im in (r[0] if r else []):
                        nm = tag + (f"_{im.index:02d}" if len(r[0]) > 1 else "")
                        t = TexRef(e, "image", im.index, im.pal, im.w, im.h, im.bpp, nm, item=(item, off, size))
                        t.dkey = _sig(sub, im.off, im.w * im.h * im.bpp // 8, _pals_bytes(r[1], im.pal))
                        self.textures.append(t)
                elif looks_like_model(sub[:0x40], size):
                    self._model_textures(e, d[off:], tag, (item, off, size))
            return
        if head[:2] in (b"Q_", b"q_"):
            data = e.read()
            r = parse_images(data)
            if not r:
                return
            imgs, _pals = r
            for im in imgs:
                nm = f"{stem}_{e.index:03d}" + (f"_{im.index:02d}" if len(imgs) > 1 else "")
                t = TexRef(e, "image", im.index, im.pal, im.w, im.h, im.bpp, nm)
                t.dkey = _sig(data, im.off, im.w * im.h * im.bpp // 8, _pals_bytes(r[1], im.pal))
                self.textures.append(t)
            return
        if looks_like_model(head, e.usize or e.size):
            cn = self.character_name(e)
            tag = f"{stem}_{e.index:03d}" + ("_" + _fname(cn) if cn else "")
            self._model_textures(e, e.read(), tag, None)
            return
