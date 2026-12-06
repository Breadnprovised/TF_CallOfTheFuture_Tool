#!/usr/bin/env python3
"""
cotf_extract.py - batch extractor for Transformers: Call of the Future (PS2)

    python3 cotf_extract.py [options] OUT_DIR GAME_FOLDER
    python3 cotf_extract.py --list GAME_FOLDER

GAME_FOLDER is the extracted disc (SLPM_654.07 and the D_*.BIN files).

Writes
    OUT_DIR/<archive>/models/<model>/<model>.glb   (+ its PNG textures)
    OUT_DIR/<archive>/textures/<entry>/<texture>.png
    OUT_DIR/audio/{D_AUDIO,VOICE,D_SE/<bank>}/<sound>.wav   (with --audio)

Options
    --obj             write Wavefront OBJ + MTL instead of .glb (no skeleton)
    --separate        every piece as its own mesh (default: merged into one)
    --split-modes     characters that can transform: the robot and vehicle
                      modes as two models, <name>_Robot and <name>_Vehicle
    --atlas           all of a model's textures in one image (<name>_atlas.png),
                      UVs adjusted (Convert to Texture Atlas); with it:
      --atlas-keep-tiling  bake repeating textures in as copies instead of
                      cutting the faces (Remove Tiling off)
      --atlas-any-size  smallest possible atlas instead of power-of-two sides
                      (Power of 2 Resolution off)
      --atlas-square    square power-of-two atlas (1:1)
    --no-skeleton     leave out the bones and weights (and animations)
    --animations WHICH  animations added to each .glb (D_ANI.BIN clips that fit
                      the model): own (default; the unit's own clips, D_ANI
                      224 + unit: transformation, special attacks), moves
                      (also its battle moveset, D_ANI 000 or 001-005), all
                      (also other units' clips that fit by joint names), none
    --models-only     skip the texture export
    --textures-only   skip the model export
    --audio           also export the music, voices and sound effects as
                      .wav (about 1.5 GB)
    --audio-only      export only the audio
    --filter TEXT     only entries whose name contains TEXT (e.g. D_MODEL/033)
    --list            print what is in every archive and exit
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PIL import Image  # noqa: E402

from cotf_core import GameIndex, find_game_root, ARCHIVE_INFO  # noqa: E402
from cotf_export import export_model, safe  # noqa: E402
import cotf_anim  # noqa: E402
import cotf_audio  # noqa: E402


def model_base(ref, model):
    """D_MODEL_033_Optimus_Prime_Convoy, D_MAP_064.0_h, ..."""
    nm = ref.name.split(" · ", 1)[1] if " · " in ref.name else model.best_name()
    nm = nm.replace(" (", "_").replace(")", "").replace("#", "").replace(" ", "_")
    return safe(ref.rel.replace("/", "_") + (f"_{nm}" if nm else ""))


def main():
    ap = argparse.ArgumentParser(description="Export the models and textures of Transformers: "
                                             "Call of the Future (PS2).")
    ap.add_argument("paths", nargs="+", help="OUT_DIR GAME_FOLDER  (or just GAME_FOLDER with --list)")
    ap.add_argument("--obj", action="store_true", help="OBJ + MTL instead of glTF binary (.glb)")
    ap.add_argument("--separate", action="store_true", help="one mesh per piece instead of one merged mesh")
    ap.add_argument("--split-modes", action="store_true",
                    help="export robot and vehicle modes as separate models")
    ap.add_argument("--atlas", action="store_true", help="put each model's textures into one texture atlas")
    ap.add_argument("--atlas-keep-tiling", action="store_true",
                    help="atlas: bake repeating textures in instead of cutting faces")
    ap.add_argument("--atlas-any-size", action="store_true",
                    help="atlas: smallest size instead of power-of-two sides")
    ap.add_argument("--atlas-square", action="store_true", help="atlas: square power-of-two")
    ap.add_argument("--no-skeleton", action="store_true", help="leave out the bones and weights")
    ap.add_argument("--animations", choices=("own", "moves", "all", "none"), default="own",
                    help="animations in each .glb: own (the unit's own clips, default), "
                         "moves (also its battle moveset), all, none")
    ap.add_argument("--models-only", action="store_true")
    ap.add_argument("--textures-only", action="store_true")
    ap.add_argument("--audio", action="store_true", help="also export music, voices, sound effects (.wav)")
    ap.add_argument("--audio-only", action="store_true", help="export only the audio (.wav)")
    ap.add_argument("--filter", default="", help="only entries whose name contains this text")
    ap.add_argument("--list", action="store_true", help="list the contents and exit")
    a = ap.parse_args()

    if a.list:
        game = a.paths[-1]
        out = None
    else:
        if len(a.paths) != 2:
            ap.error("give OUT_DIR and GAME_FOLDER")
        out, game = a.paths
    if a.audio_only:
        a.audio = a.models_only = a.textures_only = True
    root = find_game_root(game)
    if root is None:
        sys.exit(f"{game}: no SLPM_654.07 + D_MODEL.BIN found here (pick the extracted disc folder)")
    index = GameIndex(root)
    flt = a.filter.lower()

    t0 = time.time()
    models = [] if (a.audio_only and not a.list) else [r for r in index.scan_models() if flt in r.rel.lower()]
    textures = []
    if a.list or not a.models_only:
        for e in index.texture_entries():
            rel = f"{e.archive.stem}/{e.index:03d}"
            if flt and flt not in rel.lower():
                continue
            try:
                textures += index.scan_texture_entry(e)
            except Exception as ex:          # noqa: BLE001
                print(f"skipped {rel}: {ex}", file=sys.stderr)

    if a.list:
        by_arc = {}
        for r in models:
            by_arc.setdefault(r.entry.archive.stem, [[], []])[0].append(r)
        for t in textures:
            by_arc.setdefault(t.entry.archive.stem, [[], []])[1].append(t)
        for arc in sorted(by_arc):
            ms, ts = by_arc[arc]
            what = ARCHIVE_INFO.get(arc, "")
            print(f"{arc}.BIN" + (f"  ({what})" if what else "") + f": {len(ms)} models, {len(ts)} textures")
            for r in ms:
                try:
                    m = r.load()
                    nm = r.name.split(" · ", 1)[1] if " · " in r.name else m.best_name()
                    print(f"  model   {r.rel:<16} {nm[:34]:<34} {len(m.surfaces):4d} surfaces "
                          f"{m.triangle_count:6d} tris {len(m.parents):4d} joints {len(m.textures):3d} textures")
                except Exception as ex:      # noqa: BLE001
                    print(f"  model   {r.rel:<16} error: {ex}")
            for t in ts:
                print(f"  texture {t.rel:<16} {t.name:<34} {t.w}x{t.h} {t.fmt}"
                      + (f"  palette {t.pal:#x}" if isinstance(t.pal, int) and t.kind == "model" else "")
                      + (f"  ({t.note})" if t.note else ""))
        print(f"{len(models)} models, {len(textures)} textures")
        mus, voc, se = cotf_audio.scan_all(root, index.archives)
        print(f"audio: {len(mus)} music tracks (D_AUDIO), {len(voc)} voice clips (VOICE.BIN), "
              f"{len(se)} sound-effect samples (D_SE)")
        return

    nm = nt = 0
    fails = []
    clips = []
    want_anims = not a.obj and not a.no_skeleton and a.animations != "none"
    if not a.textures_only and (want_anims or a.split_modes):
        clips = cotf_anim.scan_clips(index.archives)
    nsplit = 0
    nanim = 0
    if not a.textures_only:
        for k, r in enumerate(models):
            try:
                m = r.load()
                base = model_base(r, m)
                d = os.path.join(out, r.entry.archive.stem, "models", base)
                unit = cotf_anim.unit_of(r)
                every = cotf_anim.matching(m, clips, unit) if clips else []
                vehicle = cotf_anim.transformation(m, every, unit) if a.split_modes else None
                nsplit += vehicle is not None
                anims = every if want_anims else []
                if a.animations in ("own", "moves"):
                    keep = (0,) if a.animations == "own" else (0, 1)
                    anims = [b for b in anims if cotf_anim.kind_of(b) in keep]
                export_model(m, d, fmt="obj" if a.obj else "glb", base=base,
                             merge=not a.separate, skeleton=not a.no_skeleton, anims=anims, vehicle=vehicle,
                             atlas=a.atlas and {"remove_tiling": not a.atlas_keep_tiling,
                                                "pot": not a.atlas_any_size, "square": a.atlas_square})
                nm += 1
                nanim += len(anims)
            except Exception as ex:          # noqa: BLE001
                fails.append(f"{r.rel}: {ex}")
            print(f"\rmodels {k + 1}/{len(models)}", end="", flush=True)
        print()
    if not a.models_only:
        cache = {}
        for k, t in enumerate(textures):
            try:
                d = os.path.join(out, t.entry.archive.stem, "textures", t.rel.split("/", 1)[1])
                os.makedirs(d, exist_ok=True)
                Image.fromarray(t.rgba(cache, index), "RGBA").save(os.path.join(d, safe(t.name) + ".png"))
                nt += 1
            except Exception as ex:          # noqa: BLE001
                fails.append(f"{t.name}: {ex}")
            if k % 20 == 0 or k + 1 == len(textures):
                print(f"\rtextures {k + 1}/{len(textures)}", end="", flush=True)
        print()
    na = 0
    if a.audio:
        mus, voc, se = cotf_audio.scan_all(root, index.archives)
        try:
            cotf_audio.label_voices(index.archives, voc, root)
        except Exception as ex:              # noqa: BLE001
            fails.append(f"voice lines: {ex}")
        sounds = [s for s in mus + voc + se
                  if flt in s.rel.lower() or flt in s.name.lower()]
        seen = set()
        spoken = []
        for k, s in enumerate(sounds):
            raw = s.raw()
            body = raw[:len(raw) // 16 * 16]
            if not any(body[i + 2:i + 16].strip(b"\0") for i in range(0, len(body), 16)):
                continue                              # silent placeholder clip
            key = (s.kind, s.rate, hash(raw))
            if key in seen:
                continue                              # byte-identical copy
            seen.add(key)
            try:
                d = os.path.join(out, "audio", *s.group.split(" "))
                os.makedirs(d, exist_ok=True)
                cotf_audio.write_wav(os.path.join(d, safe(s.name.replace(" ", "_")) + ".wav"), s)
                na += 1
                if s.kind == "voice" and s.text:
                    spoken.append(s)
            except Exception as ex:          # noqa: BLE001
                fails.append(f"{s.name}: {ex}")
            if k % 20 == 0 or k + 1 == len(sounds):
                print(f"\raudio {k + 1}/{len(sounds)}", end="", flush=True)
        print()
        if spoken:
            cotf_audio.write_dialogue_csv(os.path.join(out, "audio", "VOICE", "dialogue.csv"), spoken)
    print(f"exported {nm} models" + (f" ({nanim} animations)" if nanim else "")
          + (f", {nsplit} split into robot and vehicle modes" if a.split_modes else "")
          + f", {nt} textures" + (f" and {na} sounds" if a.audio else "")
          + f" to {os.path.abspath(out)} in {time.time() - t0:.0f} s")
    for f in fails:
        print("failed:", f, file=sys.stderr)
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
