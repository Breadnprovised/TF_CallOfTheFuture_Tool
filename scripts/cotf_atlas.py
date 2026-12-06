"""Texture atlas for exports ("Convert to Texture Atlas").

Puts every texture a model uses into one image and rewrites the UVs:

  - Nothing is resized: every texel is copied 1:1.
  - Only the part of a texture the model actually uses is copied (plus a
    border), so partly used textures take less room.
  - Textures that decode to the same pixels are stored once.
  - Repeating textures (UVs outside 0..1, as the game's samplers repeat):
    with remove_tiling (the default) faces that span more than one repeat
    are cut along the repeat lines, so each texture is stored once; the cut
    lines are placed where they cross the fewest faces. Without it, each
    triangle is moved by whole repeats so that the area a texture needs is
    as small as possible and what still spans more than one repeat is baked
    into the atlas as repeated copies. Either way the model looks the same.
    Pieces of one texture share a block unless separate blocks take less
    room.
  - The border around each block (4 texels) repeats the texture the way
    the game's sampler does, so filtering and mipmaps don't bleed in from
    neighbours. For power-of-two atlases a thinner border (2, 1 or none)
    is used when that gets the atlas into a smaller size.
  - Size (see pack): power-of-two sides (default), optionally square, or
    the smallest possible. Blocks are packed with MaxRects (a block may be
    laid sideways, stored transposed with its UVs swapped to match),
    trying a few orders.

build(model, pieces) works on welded pieces [(surface, pos, nrm, uv, col,
tris)] and returns (rgba image, new pieces, {piece index: has_alpha}).
"""

import hashlib

import numpy as np

PAD = 4                 # border, in texels
MAX_BLOCK = 4096        # repeats are baked up to this many texels per block side
MAX_SIDE = 16384        # atlas side limit


def _shifts(lo, hi):
    """Integer shift per triangle (per axis) that packs the triangles'
    [lo, hi] ranges into the smallest common range modulo 1."""
    if not len(lo):
        return np.zeros(0)
    frac = lo - np.floor(lo)
    cands = np.unique(np.round(np.concatenate([[0.0], np.quantile(frac, np.linspace(0, 1, 33))]), 6))
    best = None
    for c in cands:
        sh = np.floor(lo - c)                # lo - sh in [c, c + 1)
        ext = (hi - sh).max() - (lo - sh).min()
        if best is None or ext < best[0] - 1e-9:
            best = (ext, sh)
    return best[1]


def _maxrects(sizes, width, rotate=True):
    """MaxRects packing (bottom-left, then best short side) in a strip
    `width` wide. Returns ([(x, y, turned)], height) or None."""
    free = [(0, 0, width, 1 << 30)]
    out = []
    for w, h in sizes:
        best = None
        for fx, fy, fw, fh in free:
            for tw, th, turned in ((w, h, False), (h, w, True)) if rotate and w != h else ((w, h, False),):
                if tw <= fw and th <= fh:
                    k = (fy + th, fx, min(fw - tw, fh - th))
                    if best is None or k < best[0]:
                        best = (k, fx, fy, tw, th, turned)
        if best is None:
            return None
        _k, x, y, w2, h2, turned = best
        out.append((x, y, turned))
        nf = []
        for fx, fy, fw, fh in free:
            if x >= fx + fw or x + w2 <= fx or y >= fy + fh or y + h2 <= fy:
                nf.append((fx, fy, fw, fh))
                continue
            if x > fx:
                nf.append((fx, fy, x - fx, fh))
            if x + w2 < fx + fw:
                nf.append((x + w2, fy, fx + fw - x - w2, fh))
            if y > fy:
                nf.append((fx, fy, fw, y - fy))
            if y + h2 < fy + fh:
                nf.append((fx, y + h2, fw, fy + fh - y - h2))
        nf = list(set(nf))
        free = [a for a in nf if not any(a != b and b[0] <= a[0] and b[1] <= a[1] and
                                         a[0] + a[2] <= b[0] + b[2] and a[1] + a[3] <= b[1] + b[3]
                                         for b in nf)]
    used = 0
    for (x, y, turned), (w, h) in zip(out, sizes):
        used = max(used, y + (w if turned else h))
    return out, used


ORDERS = (lambda z: lambda i: (-max(z[i]), -min(z[i])),          # longest side first
          lambda z: lambda i: (-z[i][0] * z[i][1],),             # biggest first
          lambda z: lambda i: (-z[i][1], -z[i][0]),              # tallest first
          lambda z: lambda i: (-z[i][0], -z[i][1]))              # widest first


def _pot(n):
    p = 4
    while p < n:
        p *= 2
    return p


def _try(sizes, W, Hmax=1 << 30):
    """Best of the packing orders in a strip W wide: (pos, used height,
    used width) or None."""
    best = None
    for mk in ORDERS:
        order = sorted(range(len(sizes)), key=mk(sizes))
        ordered = [sizes[i] for i in order]
        r = _maxrects(ordered, W)
        if r is None or r[1] > Hmax:
            continue
        pos = [None] * len(sizes)
        for i, p in zip(order, r[0]):
            pos[i] = p
        Wu = max(x + (h if t else w) for (x, _y, t), (w, h) in zip(pos, sizes))
        if best is None or r[1] * Wu < best[1] * best[2]:
            best = (pos, r[1], Wu)
    return best


def pack(sizes, pot=True, square=False):
    """Place blocks [(w, h)] in one atlas. Returns ([(x, y, turned)], W, H);
    a turned block is stored transposed.
      pot and square: the smallest power-of-two square they fit in;
      pot: power-of-two sides (not necessarily equal), smallest area;
      neither: the smallest area, sides rounded up to 4."""
    area = sum(w * h for w, h in sizes)
    wmin = max(min(w, h) for w, h in sizes)        # every block fits one way or the other
    if pot and square:
        n = _pot(max(wmin, int(np.ceil(np.sqrt(area)))))
        while n <= MAX_SIDE:
            r = _try(sizes, n, n)
            if r is not None:
                return r[0], n, n
            n *= 2
        raise ValueError(f"texture atlas would be larger than {MAX_SIDE}x{MAX_SIDE}")
    if pot:
        best = None
        W = _pot(wmin)
        while W <= MAX_SIDE:
            r = _try(sizes, W)
            if r is not None:
                H = _pot(r[1])
                if H <= MAX_SIDE:
                    key = (W * H, max(W, H) / min(W, H))   # smallest, then squarest
                    if best is None or key < best[0]:
                        best = (key, r[0], W, H)
            W *= 2
        if best is None:
            raise ValueError(f"texture atlas would be larger than {MAX_SIDE}x{MAX_SIDE}")
        return best[1], best[2], best[3]
    side = max(max(w, h) for w, h in sizes)
    lo = max(wmin, int(np.sqrt(area) * 0.7))
    hi = max(lo, int(np.sqrt(area) * 2.0), side) + 4
    best = None
    for W in sorted({lo + (hi - lo) * k // 40 for k in range(41)} | {side}):
        r = _try(sizes, (W + 3) // 4 * 4)
        if r is None:
            continue
        Wu, H = (r[2] + 3) // 4 * 4, (r[1] + 3) // 4 * 4
        if max(Wu, H) > MAX_SIDE:
            continue
        key = Wu * H * (max(Wu, H) / min(Wu, H)) ** 0.05         # smallest (ties: squarer)
        if best is None or key < best[0]:
            best = (key, r[0], Wu, H)
    if best is None:
        raise ValueError(f"texture atlas would be larger than {MAX_SIDE}x{MAX_SIDE}")
    return best[1], best[2], best[3]


# ---------------------------------------------------------------- tiling --
def _cut(lo, hi):
    """Where to cut repeats on one axis for a set of triangles' [lo, hi]
    ranges: c such that lines c + k cross as few triangles as possible and
    the pieces, moved by whole repeats into [c, c + 1), need the least room.
    Returns c."""
    frac = lo - np.floor(lo)
    cands = np.unique(np.concatenate([[0.0], np.round(np.quantile(frac, np.linspace(0, 1, 65)), 9)]))
    best = None
    for c in cands:
        a = np.floor(lo - c + 1e-7)
        cross = np.ceil(hi - c - 1e-7) - a > 1
        n = int(cross.sum())
        ext = 1.0 if n else float((hi - a).max() - c)
        k = (ext, n, c != 0.0)
        if best is None or k < best[0]:
            best = (k, c)
    return best[1]


def _clip(poly, axis, L):
    """Split a convex polygon (list of attribute vectors) by the line
    attr[axis] = L into the part below and the part above."""
    below, above = [], []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da, db = a[axis] - L, b[axis] - L
        if da <= 0:
            below.append(a)
        if da >= 0:
            above.append(a)
        if (da < 0 < db) or (db < 0 < da):
            t = da / (da - db)
            m = a + (b - a) * t
            m[axis] = L
            below.append(m)
            above.append(m)
    return below, above


UV = 6                      # attribute layout: pos 0-2, normal 3-5, uv 6-7, colour 8-11


def untile(piece, cu, cv):
    """Cut a piece's triangles along the lines u = cu + k and v = cv + k, so
    each triangle covers one repeat of its texture. Returns the piece."""
    s, pos, nrm, uv, col, tris = piece
    t = uv[tris].astype(np.float64)
    lo, hi = t.min(1), t.max(1)
    cross = np.zeros(len(tris), bool)
    for ax, c in ((0, cu), (1, cv)):
        cross |= np.ceil(hi[:, ax] - c - 1e-7) - np.floor(lo[:, ax] - c + 1e-7) > 1
    if not cross.any():
        return piece
    A = np.concatenate([pos, nrm, uv, col], 1).astype(np.float64)
    keep = tris[~cross]
    extra, new_tris = [], []
    base = len(A)
    for tri in tris[cross]:
        polys = [[A[j].copy() for j in tri]]
        for ax, c in ((0, cu), (1, cv)):
            vals = [v[UV + ax] for v in polys[0]] if len(polys) == 1 else \
                   [v[UV + ax] for p in polys for v in p]
            k0, k1 = int(np.floor(min(vals) - c + 1e-7)), int(np.ceil(max(vals) - c - 1e-7))
            for k in range(k0 + 1, k1):
                L = c + k
                nxt = []
                for p in polys:
                    for part in _clip(p, UV + ax, L):
                        if len(part) >= 3:
                            nxt.append(part)
                polys = nxt
        for p in polys:
            idx = []
            for v in p:
                extra.append(v)
                idx.append(base + len(extra) - 1)
            for i in range(1, len(idx) - 1):
                tu = np.array([p[0][UV:UV + 2], p[i][UV:UV + 2], p[i + 1][UV:UV + 2]])
                ar = abs((tu[1, 0] - tu[0, 0]) * (tu[2, 1] - tu[0, 1]) - (tu[2, 0] - tu[0, 0]) * (tu[1, 1] - tu[0, 1]))
                ap = np.linalg.norm(np.cross(p[i][:3] - p[0][:3], p[i + 1][:3] - p[0][:3]))
                if ar > 1e-12 or ap > 1e-9:          # drop only slivers with no area at all
                    new_tris.append((idx[0], idx[i], idx[i + 1]))
    if extra:
        A = np.concatenate([A, np.array(extra)], 0)
    T = np.concatenate([keep, np.array(new_tris, np.int64).reshape(-1, 3)], 0) if new_tris else keep
    n3 = A[:, 3:6]
    n3 = n3 / np.maximum(np.linalg.norm(n3, axis=1, keepdims=True), 1e-12)
    colr = np.clip(np.round(A[:, 8:12]), 0, 255)
    return (s, A[:, :3].astype(pos.dtype), n3.astype(nrm.dtype), A[:, UV:UV + 2].astype(uv.dtype),
            colr.astype(col.dtype), T.astype(tris.dtype))


def build(model, pieces, tex_key, pad=PAD, remove_tiling=True, pot=True, square=False):
    """See the module docstring. tex_key(surface) -> key of its texture
    (None: untextured, left as it is). remove_tiling: cut faces that repeat
    a texture (see untile) instead of baking the repeats; pot / square: the
    atlas size (see pack)."""
    pieces = list(pieces)
    # 1. images, grouped by identical pixels
    groups = {}                  # content -> {"rgba", "pieces": [i], ...}
    piece_group = {}
    cache = {}
    for i, (s, *_rest) in enumerate(pieces):
        k = tex_key(s)
        if k is None:
            continue
        if k not in cache:
            rgba = np.ascontiguousarray(model.texture_rgba(s.tex, s.pal))
            cache[k] = ((rgba.shape, hashlib.sha1(rgba.tobytes()).digest()), rgba)
        content, rgba = cache[k]
        g = groups.setdefault(content, {"rgba": rgba, "pieces": []})
        g["pieces"].append(i)
        piece_group[i] = content
    if not groups:
        return None, pieces, {}
    build.split = 0
    if remove_tiling:
        for g in groups.values():
            t = np.concatenate([pieces[i][3][pieces[i][5]].astype(np.float64) for i in g["pieces"]])
            lo, hi = t.min(1), t.max(1)
            cu, cv = _cut(lo[:, 0], hi[:, 0]), _cut(lo[:, 1], hi[:, 1])
            for i in g["pieces"]:
                n0 = len(pieces[i][5])
                pieces[i] = untile(pieces[i], cu, cv)
                build.split += len(pieces[i][5]) - n0

    # 2. blocks: the texels each set of pieces needs, after moving every
    #    triangle by whole repeats; pieces of one image share a block unless
    #    that would take more room than separate blocks (one piece repeating
    #    sideways, another one downwards)
    def fit(items, w, h):
        tu = np.concatenate([t for _i, t in items])
        lo, hi = tu.min(1), tu.max(1)
        sh = np.stack([_shifts(lo[:, a], hi[:, a]) for a in (0, 1)], 1)
        tu = tu - sh[:, None, :]
        umin = tu.reshape(-1, 2).min(0)
        lim = np.array([max(1.0, MAX_BLOCK / w), max(1.0, MAX_BLOCK / h)])
        tu = np.minimum(tu, umin + lim)            # clamp extreme repeats (none in the game)
        umin, umax = tu.reshape(-1, 2).min(0), tu.reshape(-1, 2).max(0)
        x0 = int(np.floor(umin[0] * w + 1e-6)) - pad
        y0 = int(np.floor(umin[1] * h + 1e-6)) - pad
        x1 = int(np.ceil(umax[0] * w - 1e-6)) + pad
        y1 = int(np.ceil(umax[1] * h - 1e-6)) + pad
        return dict(items=items, tu=tu, x0=x0, y0=y0, bw=max(1, x1 - x0), bh=max(1, y1 - y0))

    blocks = []
    for content, g in groups.items():
        h, w = g["rgba"].shape[:2]
        alpha_ = bool((g["rgba"][..., 3] < 250).any())
        singles = [fit([(i, pieces[i][3][pieces[i][5]].astype(np.float64))], w, h) for i in g["pieces"]]
        singles.sort(key=lambda b: -b["bw"] * b["bh"])
        mine = []
        for b in singles:
            best = None
            for k, c in enumerate(mine):
                u = fit(c["items"] + b["items"], w, h)
                save = c["bw"] * c["bh"] + b["bw"] * b["bh"] - u["bw"] * u["bh"]
                if save >= 0 and (best is None or save > best[0]):
                    best = (save, k, u)
            if best is None:
                mine.append(b)
            else:
                mine[best[1]] = best[2]
        for b in mine:
            b.update(rgba=g["rgba"], alpha=alpha_, w=w, h=h)
            blocks.append(b)

    # 3. pack
    # the border: the full one, unless a thinner one fits a smaller square
    # (four 256x256 textures fit 512x512 only without a border)
    tries = {}
    for bp in (sorted({pad, 2, 1, 0}, reverse=True) if pot else [pad]):
        if bp > pad:
            continue
        d = pad - bp
        try:
            tries[bp] = pack([(b["bw"] - 2 * d, b["bh"] - 2 * d) for b in blocks], pot, square)
        except ValueError:
            pass
    if not tries:
        raise ValueError(f"texture atlas would be larger than {MAX_SIDE}x{MAX_SIDE}")
    smallest = min(t[1] * t[2] for t in tries.values())
    border = max(bp for bp, t in tries.items() if t[1] * t[2] == smallest)
    pos, W, H = tries[border]
    d = pad - border
    for b in blocks:
        b["x0"] += d
        b["y0"] += d
        b["bw"] -= 2 * d
        b["bh"] -= 2 * d
    atlas = np.zeros((H, W, 4), np.uint8)
    new_uv, piece_block = {}, {}
    for b, (X, Y, turned) in zip(blocks, pos):
        b["X"], b["Y"], b["turned"] = X, Y, turned
        src, w, h = b["rgba"], b["w"], b["h"]
        ys = (b["y0"] + np.arange(b["bh"])) % h          # the game's samplers repeat
        xs = (b["x0"] + np.arange(b["bw"])) % w
        blk = src[ys[:, None], xs[None, :]]
        if turned:                                       # stored transposed: u runs down, v across
            atlas[Y:Y + b["bw"], X:X + b["bh"]] = blk.transpose(1, 0, 2)
        else:
            atlas[Y:Y + b["bh"], X:X + b["bw"]] = blk
        o = 0
        for i, t in b["items"]:
            new_uv[i] = b["tu"][o:o + len(t)]
            piece_block[i] = b
            o += len(t)

    # 4. new UVs; a vertex used by triangles moved by different repeats is split
    out, alpha = [], {}
    for i, pc in enumerate(pieces):
        if i not in piece_group:
            out.append(pc)
            continue
        s, pos3, nrm, uv, col, tris = pc
        g = piece_block[i]
        tu, w, h = new_uv[i], g["w"], g["h"]
        bx, by = tu[..., 0] * w - g["x0"], tu[..., 1] * h - g["y0"]     # texel position in the block
        if g["turned"]:
            bx, by = by, bx
        U = (g["X"] + bx) / W
        V = (g["Y"] + by) / H
        cu = np.stack([U, V], -1).reshape(-1, 2).astype(np.float32)
        vid = tris.reshape(-1)
        key = np.concatenate([vid[:, None].astype(np.float64), cu.astype(np.float64)], 1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        first = np.zeros(len(uniq), np.int64)
        first[inv[::-1]] = np.arange(len(inv))[::-1]
        src = vid[first]
        out.append((s, pos3[src], nrm[src], cu[first], col[src],
                    inv.reshape(-1, 3).astype(np.uint32)))
        alpha[i] = g["alpha"]
    build.border = border                  # for reports
    return atlas, out, alpha
