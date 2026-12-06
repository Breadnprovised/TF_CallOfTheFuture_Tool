"""Model / texture export for Transformers: Call of the Future (PS2).

export_model(ref_or_model, out_dir)     -> path of the .glb (with PNG textures)
export_model(..., fmt="obj")            -> path of the .obj (+ .mtl + PNGs)

The .glb contains the model's pieces (surfaces) - merged into one mesh with a
primitive per material, or each as its own mesh - and, with the skeleton,
every model node as a joint (bind pose) plus vertex weights: the game
attaches each piece rigidly to one node, so each vertex follows one bone
with weight 1. The top-level joints carry the turn that stands the model
up (Y up), so no node above the skeleton is rotated. Textures are written as PNG files next to the .glb and
referenced by file name.

With anims (cotf_anim.Binding list) and the skeleton, every clip becomes a
named glTF animation (a Blender action) sampled at the game's 60 frames per
second: translation, rotation and scale of each joint the clip moves.
"""

import json
import os
import re
import struct

import numpy as np

import cotf_atlas
from PIL import Image


def safe(name):
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name)).strip(" .")
    return s or "unnamed"


def _model(obj):
    """Accept a ModelRef (has .load()) or a parsed Model."""
    return obj.load() if hasattr(obj, "load") and not hasattr(obj, "surfaces") else obj


def _tex_key(s):
    if s.tex is None:
        return None
    return (s.tex.source or "", s.tex.name, s.pal)


def _tex_file(base, s):
    t = s.tex
    src = "" if not t.source else safe(t.source.replace("/", "_")) + "_"
    pal = "" if s.pal is None else f"_p{s.pal:03x}"
    return f"{base}_{src}{t.name}{pal}.png"


def write_textures(model, out_dir, base):
    """Decode every texture/palette pair the surfaces use. Returns
    {key: (file name, has_alpha)}."""
    out = {}
    for s in model.surfaces:
        k = _tex_key(s)
        if k is None or k in out:
            continue
        rgba = model.texture_rgba(s.tex, s.pal)
        fn = _tex_file(base, s)
        Image.fromarray(np.ascontiguousarray(rgba), "RGBA").save(os.path.join(out_dir, fn))
        out[k] = (fn, bool((rgba[..., 3] < 250).any()))
    return out


def _weld(pos, nrm, uv, col, tris):
    """Merge identical vertices (the game stores triangle lists unindexed)."""
    key = np.concatenate([pos, nrm, uv, col.astype(np.float32)], axis=1)
    key = np.round(key, 5)
    _u, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    return pos[first], nrm[first], uv[first], col[first], inv[tris].astype(np.uint32)


# ----------------------------------------------------------------------------
# glTF 2.0 binary
# ----------------------------------------------------------------------------
def _decompose(m):
    """Row-vector 4x4 (translation in the last row) -> (T, R quat xyzw, S)."""
    t = m[3, :3].astype(float)
    r = m[:3, :3].astype(float)
    s = np.linalg.norm(r, axis=1)
    s = np.where(s > 1e-12, s, 1.0)
    r = r / s[:, None]
    if np.linalg.det(r) < 0:
        s[0] = -s[0]
        r[0] = -r[0]
    R = r.T                                   # column-vector rotation matrix
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        k = 0.5 / np.sqrt(tr + 1.0)
        q = [(R[2, 1] - R[1, 2]) * k, (R[0, 2] - R[2, 0]) * k, (R[1, 0] - R[0, 1]) * k, 0.25 / k]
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
    q /= np.linalg.norm(q)
    return t, q, s


def _rigid(M):
    """Nearest rotation + translation (column convention, 4x4)."""
    U, _S, Vt = np.linalg.svd(M[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] = -U[:, -1]
        R = U @ Vt
    out = np.eye(4)
    out[:3, :3] = R
    out[:3, 3] = M[:3, 3]
    return out


def _trs_matrix(t, q, s):
    x, y, z, w = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * s[None, :]
    M[:3, 3] = t
    return M                                   # column-vector convention


class _Buf:
    def __init__(self):
        self.data = bytearray()
        self.views, self.accessors = [], []

    def add(self, arr, comp, typ, target=None, minmax=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        while len(self.data) % 4:
            self.data.append(0)
        off = len(self.data)
        self.data += arr.tobytes()
        v = {"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes}
        if target:
            v["target"] = target
        self.views.append(v)
        n = arr.shape[0]
        a = {"bufferView": len(self.views) - 1, "componentType": comp, "count": int(n), "type": typ}
        if normalized:
            a["normalized"] = True
        if minmax:
            flat = arr.reshape(n, -1)
            a["min"] = [float(x) for x in flat.min(0)]
            a["max"] = [float(x) for x in flat.max(0)]
        self.accessors.append(a)
        return len(self.accessors) - 1


def _fix_normals(pos, nrm, tris):
    """Unit normals for every vertex: missing ones (zero length) get the
    normal of the faces that use them."""
    nrm = nrm.astype(np.float32).copy()
    ln = np.linalg.norm(nrm, axis=1)
    bad = np.abs(ln - 1) > 0.01
    if bad.any() and len(tris):
        a, b, c = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
        fn = np.cross(b - a, c - a)
        acc = np.zeros_like(pos, dtype=np.float64)
        for k in range(3):
            np.add.at(acc, tris[:, k], fn)
        nrm[bad] = acc[bad]
        ln = np.linalg.norm(nrm, axis=1)
    bad = ln < 1e-8
    nrm[bad] = (0.0, 1.0, 0.0)
    ln[bad] = 1.0
    return (nrm / ln[:, None]).astype(np.float32)


def _polar(A):
    """Batch of 3x3 (column convention) -> (rotation, per-axis scale)."""
    U, _S, Vt = np.linalg.svd(A)
    R = U @ Vt
    neg = np.linalg.det(R) < 0
    if neg.any():
        U[neg, :, -1] *= -1
        R = U @ Vt
    sc = np.einsum("nji,nji->ni", R, A)          # diag(R^T A)
    return R, sc


def _quats(R):
    """Batch of 3x3 rotation matrices -> quaternions (xyzw)."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    cand = np.stack([1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22,
                     1 + m00 + m11 + m22], 1)          # 4 x^2, 4 y^2, 4 z^2, 4 w^2
    big = cand.argmax(1)
    k = 2.0 * np.sqrt(np.maximum(cand[np.arange(len(R)), big], 1e-12))
    xy, yx = R[:, 0, 1], R[:, 1, 0]
    xz, zx = R[:, 0, 2], R[:, 2, 0]
    yz, zy = R[:, 1, 2], R[:, 2, 1]
    q = np.empty((len(R), 4))
    rows = [np.stack([0.25 * k, (xy + yx) / k, (xz + zx) / k, (zy - yz) / k], 1),
            np.stack([(xy + yx) / k, 0.25 * k, (yz + zy) / k, (xz - zx) / k], 1),
            np.stack([(xz + zx) / k, (yz + zy) / k, 0.25 * k, (yx - xy) / k], 1),
            np.stack([(zy - yz) / k, (xz - zx) / k, (yx - xy) / k, 0.25 * k], 1)]
    for c in range(4):
        sel = big == c
        q[sel] = rows[c][sel]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _animations(model, anims, Rw, parents_gl, rest, B):
    """glTF animations from clip bindings. The bones' bind matrices (Rw) are
    rigid while the game's nodes may scale; every frame each bone gets the
    game node's motion relative to the bind pose (pose x bind^-1) applied to
    its own bind matrix, and the bone's local TRS comes from that.

    A joint/property that any clip moves is keyed in every clip (with one
    key where it stands still), so switching animations in Blender, which
    leaves unkeyed bones where the last action put them, never mixes poses."""
    from cotf_anim import FPS, pose_frames
    nn = len(Rw)
    Rw = np.asarray(Rw)
    ib_rw = np.linalg.inv(np.array([w.T for w in model.world_bind])) @ Rw
    par = np.array(parents_gl)
    has_p = par >= 0
    rest_t, rest_q, rest_s = rest
    paths = ("translation", "rotation", "scale")
    clips = []                    # per clip: name, nf, {(joint, path): values (n, k) float32}
    used = set()
    for b in anims:
        clip = b.clip
        nf = max(1, clip.frames)
        # clips are evaluated on the original model (a posed copy, such as
        # the vehicle mode, only changes the bind pose)
        W = pose_frames(getattr(model, "anim_source", model), b, np.arange(nf), min_scale=1e-5)
        G = np.swapaxes(W, 2, 3) @ ib_rw                              # W^T . bind^-T . Rw
        L = G.copy()
        if has_p.any():
            L[:, has_p] = np.linalg.inv(G[:, par[has_p]]) @ G[:, has_p]
        R, sc = _polar(L[:, :, :3, :3].reshape(-1, 3, 3))
        T, S = L[:, :, :3, 3], sc.reshape(nf, nn, 3)
        Q = _quats(R).reshape(nf, nn, 4)
        for f in range(1, nf):                                        # keep each track continuous
            flip = np.einsum("ni,ni->n", Q[f], Q[f - 1]) < 0
            Q[f, flip] = -Q[f, flip]
        ch = {}
        for j in range(nn):
            tol_t = 1e-4 * max(1.0, float(np.abs(rest_t[j]).max()))
            for path, V, rv, tol in (("translation", T[:, j], rest_t[j], tol_t),
                                     ("rotation", Q[:, j], rest_q[j], 1e-5),
                                     ("scale", S[:, j], rest_s[j], 1e-5)):
                if path == "rotation":
                    moved = min(np.abs(V - rv).max(), np.abs(V + rv).max()) > tol
                else:
                    moved = np.abs(V - rv).max() > tol
                varies = np.abs(V - V[0]).max() > tol
                if moved or varies:
                    used.add((j, path))
                ch[(j, path)] = V.astype(np.float32) if varies else V[:1].astype(np.float32)
        clips.append((clip.name, nf, ch))
    if not used and anims:                     # still poses only: key the root joints
        used = {(j, "rotation") for j in range(nn) if par[j] < 0}
    out = []
    t0 = None
    for name, nf, ch in clips:
        times = B.add((np.arange(nf) / FPS).astype(np.float32), 5126, "SCALAR", minmax=True)
        channels, samplers = [], []
        for j, path in sorted(used, key=lambda k: (k[0], paths.index(k[1]))):
            V = ch[(j, path)]
            if len(V) == 1:
                if t0 is None:
                    t0 = B.add(np.zeros(1, np.float32), 5126, "SCALAR", minmax=True)
                inp = t0
            else:
                inp = times
            samplers.append({"input": inp, "output": B.add(V, 5126, "VEC4" if path == "rotation" else "VEC3"),
                             "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1, "target": {"node": j, "path": path}})
        if channels:
            out.append({"name": name, "channels": channels, "samplers": samplers})
    return out


def _atlas_file(base):
    return f"{base}_atlas.png"


ATLAS_DEFAULTS = {"remove_tiling": True, "pot": True, "square": False}


def _atlas_opts(atlas):
    """atlas: False/None (off), True (defaults) or a dict of cotf_atlas.build
    options: remove_tiling, pot, square."""
    if not atlas:
        return None
    o = dict(ATLAS_DEFAULTS)
    if isinstance(atlas, dict):
        o.update({k: bool(v) for k, v in atlas.items() if k in o})
    if not o["pot"]:
        o["square"] = False                 # square needs power-of-two sides
    return o


def _apply_atlas(model, pieces, out_dir, base, opts):
    """Convert to Texture Atlas: write <base>_atlas.png and return the pieces
    with new UVs, and the texture key to use per surface."""
    img, pieces, alpha = cotf_atlas.build(model, pieces, _tex_key, **opts)
    if img is None:
        return pieces, {}, {}
    fn = _atlas_file(base)
    Image.fromarray(img, "RGBA").save(os.path.join(out_dir, fn))
    keys, files = {}, {}
    for i, pc in enumerate(pieces):
        if i in alpha:
            k = ("atlas", alpha[i])
            keys[id(pc[0])] = k
            files[k] = (fn, alpha[i])
    return pieces, keys, files


def export_glb(model, out_dir, base, merge=True, skeleton=True, anims=None, atlas=False, tex_base=None):
    """merge: one mesh for the whole model (a primitive per material) instead
    of one mesh per piece. skeleton: joints, skin and vertex weights.
    anims: clips (cotf_anim.Binding) to add as animations (needs skeleton).
    atlas: all textures in one image (see cotf_atlas), UVs adjusted: False,
    True (default options) or {"remove_tiling", "pot", "square"}."""
    atlas = _atlas_opts(atlas)
    os.makedirs(out_dir, exist_ok=True)
    tex_base = tex_base or base             # texture file names (shared by the robot/vehicle files)
    texfiles = {} if atlas else write_textures(model, out_dir, tex_base)
    atlas_key = {}
    nn = len(model.parents) if skeleton else 0
    B = _Buf()
    gl_nodes = []
    roots = []
    children = [[] for _ in range(nn)]
    if nn:
        for i, p in enumerate(model.parents):
            (children[p] if 0 <= p < nn and p != i else roots).append(i)
        # guard against cycles: anything not reachable from a root becomes a root
        seen = set()
        stack = list(roots)
        while stack:
            i = stack.pop()
            if i in seen:
                continue
            seen.add(i)
            stack.extend(children[i])
        for i in range(nn):
            if i not in seen:
                roots.append(i)
                children = [[c for c in ch if c != i] for ch in children]
        rootset = set(roots)
        # Bones get rotation and position only. Scale (the game uses
        # non-uniform scale on some nodes) stays baked into the vertices,
        # which are stored in the bind pose: Blender can't keep non-uniform
        # scale in a bone's rest pose, and parts would shift when skinned.
        # The game's Y/Z flip is in the top-level bones, so nothing above the
        # skeleton is rotated and the mesh is upright in edit mode too.
        # Parts the game hides by scaling a node to ~0 are stored unhidden
        # in the bind pose; that node's bone keeps a tiny scale as its pose,
        # so they stay hidden until the bone is scaled back to 1.
        Rw = [_rigid(model.world_bind[i].T) for i in range(nn)]
        parents_gl = [-1] * nn
        for i in range(nn):
            for c in children[i]:
                parents_gl[c] = i
        rest_t, rest_q, rest_s = np.zeros((nn, 3)), np.zeros((nn, 4)), np.ones((nn, 3))
        for i in range(nn):
            p = model.parents[i]
            L = Rw[i] if i in rootset or not (0 <= p < nn) else np.linalg.inv(Rw[p]) @ Rw[i]
            t, q, _sc = _decompose(L.T)
            rest_t[i], rest_q[i] = t, q
            nd = {"name": f"{i:03d}_{model.names[i]}", "translation": [float(x) for x in t],
                  "rotation": [float(x) for x in q]}
            if i in model.hidden:
                nd["scale"] = [1e-5, 1e-5, 1e-5]
                rest_s[i] = 1e-5
            if children[i]:
                nd["children"] = children[i]
            gl_nodes.append(nd)
        ibm = np.array([np.linalg.inv(Rw[i]).T for i in range(nn)], np.float32)
        # a common, unrotated parent for the joints (glTF wants one root per
        # skin; it carries no transform, so the armature stays upright)
        gl_nodes.append({"name": "root", "children": list(roots)})
        roots = [len(gl_nodes) - 1]
        skin = {"joints": list(range(nn)), "inverseBindMatrices": B.add(ibm.reshape(nn, 16), 5126, "MAT4")}

    # materials
    materials, mat_index = [], {}
    images, textures, tex_index = [], [], {}

    def tkey(s):
        return atlas_key.get(id(s), None) if atlas else _tex_key(s)

    def mkey(s):
        k = tkey(s)
        if atlas and k is not None:       # one material per way of drawing
            return (k, s.blend if k[1] else False)
        return (k, s.blend)

    def material_for(s):
        k = mkey(s)
        if k in mat_index:
            return mat_index[k]
        if atlas and k[0] is not None:
            name = "atlas" + ("" if not k[0][1] else "_blend" if k[1] else "_cutout")
        else:
            name = (s.mat_name or f"mat{s.material}") + ("" if s.tex is None else f"_{s.tex.name}")
        m = {"name": name,
             "doubleSided": True,
             "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}}
        tk = tkey(s)
        if tk is not None and tk in texfiles:
            fn, has_alpha = texfiles[tk]
            if fn not in tex_index:
                images.append({"uri": fn})
                textures.append({"source": len(images) - 1, "sampler": 0})
                tex_index[fn] = len(textures) - 1
            m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_index[fn]}
            if has_alpha:
                m["alphaMode"] = "BLEND" if s.blend else "MASK"
                if not s.blend:
                    m["alphaCutoff"] = 0.35
        materials.append(m)
        mat_index[k] = len(materials) - 1
        return mat_index[k]

    # pieces (surfaces), welded
    pieces = []
    for s in model.surfaces:
        if not len(s.tris):
            continue
        if nn:
            p0, n0 = model.bind_geometry(s)
        elif s.joint in model.hidden_tree:
            continue                             # hidden in the normal pose: collapsed to a point
        else:
            p0, n0 = s.pos, s.nrm
        pos, nrm, uv, col, tris = _weld(p0, n0, s.uv, s.col, s.tris)
        pieces.append((s, pos.astype(np.float32), _fix_normals(pos, nrm, tris), uv.astype(np.float32),
                       col.astype(np.uint8), tris.astype(np.uint32)))
    if atlas:
        pieces, atlas_key, texfiles = _apply_atlas(model, pieces, out_dir, tex_base, atlas)

    def primitive(group):
        """One primitive from pieces sharing a material."""
        P, N, U, Cl, J, I = [], [], [], [], [], []
        off = 0
        for s, pos, nrm, uv, col, tris in group:
            P.append(pos), N.append(nrm), U.append(uv), Cl.append(col)
            J.append(np.full(len(pos), s.joint, np.uint16))
            I.append(tris + off)
            off += len(pos)
        pos, col, idx = np.concatenate(P), np.concatenate(Cl), np.concatenate(I).reshape(-1)
        attrs = {"POSITION": B.add(pos, 5126, "VEC3", 34962, minmax=True),
                 "NORMAL": B.add(np.concatenate(N), 5126, "VEC3", 34962),
                 "TEXCOORD_0": B.add(np.concatenate(U), 5126, "VEC2", 34962)}
        if (col != 255).any():
            attrs["COLOR_0"] = B.add(col, 5121, "VEC4", 34962, normalized=True)
        if nn:
            jt = np.zeros((len(pos), 4), np.uint16)
            jt[:, 0] = np.concatenate(J)
            wt = np.zeros((len(pos), 4), np.float32)
            wt[:, 0] = 1.0
            attrs["JOINTS_0"] = B.add(jt, 5123, "VEC4", 34962)
            attrs["WEIGHTS_0"] = B.add(wt, 5126, "VEC4", 34962)
        if len(pos) < 65536:
            ia = B.add(idx.astype(np.uint16), 5123, "SCALAR", 34963)
        else:
            ia = B.add(idx.astype(np.uint32), 5125, "SCALAR", 34963)
        return {"attributes": attrs, "indices": ia, "material": material_for(group[0][0]), "mode": 4}

    meshes, mesh_nodes = [], []

    def add_mesh(name, prims):
        meshes.append({"name": name, "primitives": prims})
        nd = {"name": name, "mesh": len(meshes) - 1}
        if nn:
            nd["skin"] = 0
        gl_nodes.append(nd)
        mesh_nodes.append(len(gl_nodes) - 1)

    if merge and pieces:
        groups = {}
        for pc in pieces:
            groups.setdefault(mkey(pc[0]), []).append(pc)
        add_mesh(base, [primitive(g) for g in groups.values()])
    else:
        for pc in pieces:
            s = pc[0]
            add_mesh(f"surf{s.index:03d}_{model.names[s.joint]}", [primitive([pc])])

    gltf = {
        "asset": {"version": "2.0", "generator": "CotF PS2 Viewer"},
        "scene": 0,
        "scenes": [{"name": base, "nodes": roots + mesh_nodes}],
        "nodes": gl_nodes,
        "buffers": [{"byteLength": 0}],
        "bufferViews": B.views,
        "accessors": B.accessors,
    }
    if not gl_nodes:                             # an empty model without skeleton
        gltf.pop("nodes")
        gltf["scenes"][0].pop("nodes")
    if nn:
        gltf["skins"] = [skin]
        if anims:
            ga = _animations(model, anims, Rw, parents_gl, (rest_t, rest_q, rest_s), B)
            if ga:
                gltf["animations"] = ga
    if meshes:
        gltf["meshes"] = meshes
    if materials:
        gltf["materials"] = materials
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]
    while len(B.data) % 4:
        B.data.append(0)
    gltf["buffers"][0]["byteLength"] = len(B.data)
    if not B.data:                               # nothing to store (no triangles, no skeleton)
        for k in ("buffers", "bufferViews", "accessors"):
            gltf.pop(k)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    while len(js) % 4:
        js += b" "
    path = os.path.join(out_dir, base + ".glb")
    with open(path, "wb") as f:
        binlen = 8 + len(B.data) if B.data else 0
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + binlen))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        if B.data:
            f.write(struct.pack("<II", len(B.data), 0x004E4942) + bytes(B.data))
    return path


# ----------------------------------------------------------------------------
# Wavefront OBJ (no skeleton)
# ----------------------------------------------------------------------------
def export_obj(model, out_dir, base, merge=True, atlas=False, tex_base=None):
    atlas = _atlas_opts(atlas)
    os.makedirs(out_dir, exist_ok=True)
    pieces = []
    for s in model.surfaces:
        if len(s.tris):
            pieces.append((s, *_weld(s.pos, s.nrm, s.uv, s.col, s.tris)))
    if atlas:
        pieces, akey, texfiles = _apply_atlas(model, pieces, out_dir, tex_base or base, atlas)

        def tkey(s):
            return akey.get(id(s))
    else:
        texfiles = write_textures(model, out_dir, tex_base or base)
        tkey = _tex_key
    mtl_names = {}
    mtl = []
    for s, *_rest in pieces:
        k = tkey(s)
        if k in mtl_names:
            continue
        if atlas and k is not None:
            nm = "atlas" + ("_alpha" if k[1] else "")
        else:
            nm = f"m{len(mtl_names):03d}" + ("" if s.tex is None else f"_{s.tex.name}")
        mtl_names[k] = nm
        mtl.append(f"newmtl {nm}\nKd 1 1 1\nKa 0 0 0\nKs 0 0 0\nd 1\nillum 1")
        if k is not None and k in texfiles:
            mtl.append(f"map_Kd {texfiles[k][0]}")
            if texfiles[k][1]:
                mtl.append(f"map_d {texfiles[k][0]}")
        mtl.append("")
    with open(os.path.join(out_dir, base + ".mtl"), "w") as f:
        f.write("\n".join(mtl))
    path = os.path.join(out_dir, base + ".obj")
    with open(path, "w") as f:
        f.write(f"# {base} - Transformers: Call of the Future (PS2)\nmtllib {base}.mtl\n")
        vo = 1
        for s, pos, nrm, uv, col, tris in pieces:
            if not merge:
                f.write(f"o surf{s.index:03d}_{model.names[s.joint]}\n")
            elif vo == 1:
                f.write(f"o {base}\n")
            f.write(f"usemtl {mtl_names[tkey(s)]}\n")
            c = col[:, :3].astype(np.float32) / 255
            f.write("".join(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {q[0]:.4f} {q[1]:.4f} {q[2]:.4f}\n"
                            for p, q in zip(pos, c)))
            f.write("".join(f"vt {t[0]:.6f} {1 - t[1]:.6f}\n" for t in uv))
            f.write("".join(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}\n" for n in nrm))
            f.write("".join(f"f {a + vo}/{a + vo}/{a + vo} {b + vo}/{b + vo}/{b + vo} {c3 + vo}/{c3 + vo}/{c3 + vo}\n"
                            for a, b, c3 in tris))
            vo += len(pos)
    return path


def export_model(obj, out_dir, fmt="glb", base=None, merge=True, skeleton=True, anims=None, atlas=False,
                 vehicle=None):
    """merge: Merge Pieces (one mesh for the whole model); atlas: Convert to
    Texture Atlas (one texture, UVs adjusted); skeleton: Export
    Skeleton (bones and weights); anims: Export Animations (cotf_anim.Binding
    list, glTF with skeleton only). OBJ has no skeleton.
    vehicle: the unit's transformation (cotf_anim.transformation) to export
    the robot and vehicle modes as two models, <base>_Robot and
    <base>_Vehicle (the end pose of the transformation), sharing the texture
    files; the animations go with the robot model. Returns the path of the
    (robot) model; export_model.paths lists every model file written."""
    m = _model(obj)
    base = safe(base or getattr(obj, "name", None) or m.name or "model")
    one = export_obj if fmt == "obj" else None

    def write(model, name, a):
        if one:
            return export_obj(model, out_dir, name, merge, atlas, tex_base=base)
        return export_glb(model, out_dir, name, merge, skeleton, a if skeleton else None, atlas, tex_base=base)
    if vehicle is None:
        path = write(m, base, anims)
        export_model.paths = [path]
        return path
    from cotf_anim import posed_model
    car = posed_model(m, vehicle, vehicle.clip.frames - 1)
    path = write(m, base + "_Robot", anims)
    export_model.paths = [path, write(car, base + "_Vehicle", None)]
    return path
