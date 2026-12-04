# Transformers: Call of the Future (PS2, SLPM-65407) — file format notes

Everything here was worked out from the disc files and the executable
(`SLPM_654.07`, MIPS R5900, loaded at `0x100000`; file offset = address − `0xFFF00`).
All values are little-endian.

## Archives (`D_*.BIN`) and their entry tables

The data files have no headers. Their entry tables live in the executable:

* The string `D_MAP.BIN` is referenced from an array of 36 name pointers
  (file list). Directly after it come 36 **table pointers**, then 36
  **size-table pointers** (`0xFFFFFFFF` = none).
* A table is a `u32` array: entry *k* starts at `table[k] & 0x7FFFFFFF` and
  ends where entry *k+1* starts. The array is padded with the file size.
* Bit 31 set = the entry is **compressed**; the size table then gives the
  unpacked size (all of them check out exactly).

| Archive | Contents |
|---|---|
| `D_MODEL` | story-mode models: characters, props, effects |
| `D_BTUNIT` | battle units (models), shared battle texture set (`000`), two packs of battle effects (`192`, `193`) |
| `D_BITM` | small models |
| `D_MAP` | 2 maps as plain models, 36 as packs (map model + collision/other data) |
| `D_EVEANI` | camera paths for events (clips with one `camera` track; 2 entries are models) |
| `D_ANI` | animations: `000`–`005` battle movesets (`000` for most units), `224 + unit` one pack per unit (its own clips + the models its special attack uses) |
| `D_FACE`, `JP/D_FACE` | portraits (`Q_` images; entries 128+ are packs) |
| `D_CUTIN` | cut-in pictures (`Q_`, 8-bit) |
| `D_SYS`, `JP/D_SYS` | menu / HUD graphics (`q_` sprite sheets, `Q_`), one model pack |
| `D_RMAP` | radar map graphics (`q_`) |
| `D_SCE`, `D_MESS`, `D_MOJI` | script, text, font (not decoded; unit names are read from `D_MESS`) |
| `D_AUDIO` | music: 48 stereo PS-ADPCM streams (see Audio) |
| `D_SE` | sound effects: 193 packs with a Sony sound bank (.HD + .BD) and sometimes .SQ sequences |
| `VOICE.BIN` | voices: in the file list but without an entry table (see Audio) |
| `D_MOVIE` | FMV (PSS: MPEG-2 video + ADPCM audio; not handled) |

## Compression

LZ77 with a control-bit stream read **MSB first** (decoder at `0x150F10`):

```
bit 1                  literal byte
bit 0, bit 1           long copy: w = u16 big-endian; distance = 0x2000 - (w >> 3)
                         length = (w & 7) + 2, or if 0: next byte + 1 (0 = end of stream)
bit 0, bit 0, b1, b0   short copy: length = (b1 b0) + 2; distance = 0x100 - next byte
```
A control byte of `0xFF` read for a new command means "8 literals". The
same codec is used for whole entries and for textures inside models.

## Packs

A table of `u32`s, one per slot. A non-zero value is the distance from that
table entry to the sub-file: slot *k*'s file starts at `4·k + value`. Zero is
an empty slot. The first value is therefore the table size (slot 0 follows
the table). Offsets inside a sub-file are relative to its own start.

## Models

Header (`0x20` bytes):

```
u16 nodes, materials, textures, cbp_end, cbp_base, flag
u32 node_list, material_list, texture_list, palette_list, 0
```
(`0x20..node_list` holds a per-model table of other data in characters.)

### Nodes

`node_list` = `nodes` × `u32` offsets. A node:

| off | |
|---|---|
| `0x00` | 4×4 world matrix (filled in at run time) |
| `0x40` | 4×4 **local** matrix, row vectors (translation in the last row) |
| `0x80` | 4×4 matrix (identity) |
| `0xC0` | rotation quaternion x, y, z, w |
| `0xD0` | scale x, y, z; `0xDC` translation x, y, z |
| `0xE8` | `s16` parent (−1 = root), `u16` packet count |
| `0xEC` | `u32` flags |
| `0xF0` | parent name (16 bytes); `0x100` own name (16 bytes) |
| `0x110` | bounding box min / max |
| `0x140` | packet count × 0x30-byte draw packets |

World = local × parent world. The root of characters rotates 180° about X
(the game's camera is Y-down); the tools undo that so models stand Y-up.
Some own-name fields are overwritten; a child's parent-name field still has
the name.

### Draw packets (0x30 bytes)

```
0x00  GIF tag (PRE: PRIM = triangle list, IIP, TME, optional ABE/FGE;
      NREG 3, REGS ST / RGBAQ / XYZ2)
0x10  u32 offsets of the position, normal, colour and STQ arrays
0x20  u16 colour mode (1 = one colour for all vertices), u16 material,
      u32 vertex count, u32 ?
```
Offsets are relative to the **vertex pool**, which starts right after the
last node's packets and ends at `material_list`. Every array is float
`x, y, z, w` per vertex; colours use 128 = 1.0; UV = (S/Q, T/Q), T = 0 at the
top row of the texture. A missing UV/colour array points past the pool.
Front faces are counter-clockwise.

### Materials

`materials` × 20-byte records: `u16 4, u16 0x40, f32, u32 gs_packet,
char[8] name`. `gs_packet` is a GIF A+D packet with `TEST_1`, `TEX0_1` and
`ALPHA_1`. `TEX0` gives TBP (the texture), CBP (the palette), PSM, TBW and
TW/TH.

### Textures

`textures` × 16-byte records at `texture_list`:
`u32 data offset, u16 w, u16 h, u8 bits (4, 8 or 32), u8 compressed, u16 0,
u32 TBP`. Data is linear (not swizzled), compressed or raw. A material's
texture is the record whose TBP matches.

**Pixel-format tricks.** Many 4-bit textures are uploaded as 32-bit pixels
(e.g. a 64×32 RGBA32 block) and sampled as PSMT4/PSMT8 at another size, and
some `TEX0`s cover several uploads. The tools emulate GS local memory: each
texture is written at its TBP with the PSMCT32 / PSMT4 / PSMT8 swizzle and the
material's view is read back with its own PSM, TBW and size.

Battle units also use the palette-less shared set `D_BTUNIT/000`
(`u32 count`, 16-byte records as above, data 16-byte aligned; the unit
supplies the palette). Its TBPs overlap the units' own, because in the game
it sits in a separate area of video memory. A `TEX0` that matches a shared
texture's TBP, format and size exactly uses it; where a unit's own texture
matches too, the shared set's two large "metal" textures (256 wide, TBP 0x30
and 0x70) win and the unit's own wins for the small ones. Views (format/size
mismatches) are built from the unit's own uploads only. All of this was
checked by comparing the 97 battle units with their identical-geometry
story-mode twins, which store complete textures.

### Palettes

`palette_list`: 8-byte records `u32 offset, u16 kind, u16 count`, ended by a
zero offset. The colour data (RGBA8888, alpha 0x80 = opaque) runs from the
first offset to `texture_list`. Each record starts with `kind >> 8`
256-colour CLUTs (1 KB, four CBP units each) followed by `count` 16-colour
CLUTs (64 bytes, one CBP unit each); CBP numbering starts at `cbp_base`.
256-colour CLUTs are stored in the GS's CSM1 order (entries 8–15 and 16–23 of
every 32 swapped).

## 2D images

**`Q_`** — one 8-bit (or 4-bit) image:
```
"Q_" u16 1, u32 data offset, u32 flags, u16 w, u16 h, u32 0, u32 colours,
colours × u16 RGB555 palette (linear order), pixels
```
**`q_`** — 4-bit sprite sheet:
```
"q_" u16 count, count × { u32 data offset, u8 palette, u8 ?, u16 flags,
u16 w, u16 h, u16 pivot x, u16 pivot y },
u32 colours, colours × u16 RGB555 (16 per palette), pixels
```
Palette entry 0 is the colour key (transparent) in sprite sheets, and in
`Q_` images when it is a pure key colour (green, magenta, …).

## Character names

The model files contain no names. `D_MESS` entry 3 (and `JP/D_MESS` entry 3)
holds the unit list, `0x1F`-separated, in unit-number order ("Dummy",
"OptimusPrime", "Jazz", … 101 units); `D_MESS` entry 6 has the unit profiles
in the same order. `D_BTUNIT` entries follow that order with extra entries
inserted (second forms, copies, stand-ins for the two "Empty" slots,
vehicles, creatures and weapons; the table is `BTUNIT_SLOTS` in
`cotf_core.py`, worked out by matching every model's geometry and appearance).
`D_MODEL` entry *n* holds the story-mode version of `D_BTUNIT` entry *n − 32*
(97 of the 108 pairs are geometrically identical).

## Animations

Clips (in `D_ANI` packs, and the `D_EVEANI` camera paths) use the model
container with one node (`camera`) and no geometry:

```
+0x00  u16 1, 0, 0, 0, 0, 1          nodes, materials, textures, ...
+0x0C  u32 node_list, material_list, texture_list, palette_list, 0
+0x20  u16 tracks, u16 frames
+0x24  u32 track base (×5, all equal)
+0x38  u32 key base
+0x40  tracks × u32 track offset (from the track base)
```
Track, 20 bytes: `u16 0, u16 node index, u16 channel count, u16 flags,
char[8] node name, u32 key offset (from the key base)`. The node index is
the node's index in the model the clip was made for; clips are bound by
name (the shared moves name the body joints `tnu_001`…`tnu_027` that every
character has). Flags = `0x8000 | 1 rotation | 2 translation | 4 scale`.
Some names are overwritten with junk bytes (like some model node names);
their node index still identifies the joint in the model the clip was made
for. The battle (`D_BTUNIT`) and story (`D_MODEL`) versions of a character
can order their nodes differently, so a clip's indices fit only one of
them; names fit both.

Channel: `u8 id, u8 kind, u16 key count, u32 0`, then the keys:

| id | kind | key | meaning |
|---|---|---|---|
| 1 | 2 | `u16 frame, u16 flags, f32 x, y, z, w` | rotation quaternion |
| 7, 8, 9 | 0 | `u16 frame, u16 flags, f32 value` | translation x, y, z |
| 10, 11, 12 | 0 | `u16 frame, u16 flags, f32 value` | scale x, y, z |

The values replace the node's own rotation, translation and scale (node
`+0xC0` quaternion, `+0xD0` scale, `+0xDC` translation; local matrix = scale
× rotation × translation, row vectors); channels a clip lacks keep the
node's values. Note the rotation block: the game puts the *usual*
(column-vector) matrix of the quaternion into its row-vector matrix as it
is, so in column-vector terms a node turns by the quaternion's conjugate.
Reading it the other way round looks right for small turns but sends
transformations and walk cycles the wrong way.

Which clips a unit uses (code at `0x1B1F80`…`0x1B3010`): `D_ANI 000` is
loaded once for everyone; `0x1B2EA0` gives a few units their own moveset
instead — unit 13 Arcee → `001`, 39 Trypticon → `002`, 37 Sharkticon →
`003`, 79 Skylynx → `005`, and the units `0x1B5780` flags as big (75
Computron, 88 Raiden, 105 Predaking, 109 Abominus) → `004`; and every unit
loads `D_ANI 224 + unit` when that entry exists, its slot *k* going to
the unit's animation slot *k* (18 slots, `+0x754`). Clips are applied to
the unit's nodes by track name (the moveset tracks name `tnu_001`…`tnu_027`;
their stored node indices don't match most models).

Size: `0x1BB410` measures each unit's root-to-hip distance (`tnu_001` →
`tnu_027`, through the unit's joint map at `+0x6C4`) and stores
`hip / 18.9` at `+0x67C`; units in a table at `0x269070` (vehicles and
creatures) get 1.0. In robot mode (`+0x641` = 0) the draw callback
`0x1B4AF0` multiplies the translation of every node whose track has
translation keys by that factor; in other modes by 1.0. The movesets'
hip keys sit at 18–18.9, so without it Bumblebee would float ~5 units up
and Computron sink ~26 into the floor. Own clips are in the model's own
space (a transformation starts exactly at the bind pose's hip height) and
play unscaled.

Key details (`0x154D30` scalar channels, `0x1545C0` quaternions): the key
frame is a `u16`, followed by a `u16` of key flags (`0x100`: hold the value,
no interpolation; never set in the files); channel `+4` bit 15 makes a
channel cyclic (also never set). Local matrix = `diag(scale) · R(q)`
(`0x155020` then `0x122290`), translation in the last row.

Keys run from frame 0 or 1 to `frames − 1` and are interpolated linearly
(quaternions: slerp). **Play rate: 60 clip frames per second.** The game
renders at 30 frames per second — its vblank handler (`0x142D80`) counts
vblanks and only presents a frame when `count & mode` is 0, with mode 1 —
and each game frame it adds a global step (`gp−0x7E28`) to an animation's
clock (`+0x21C8`, compared with the clip's frame count copied to `+0x21D4`
from clip `+0x22`). `0x14CB90` sets that step to 1.0 (mode 0, 60 fps) or
2.0 (mode 1, 30 fps); its only caller picks mode 1, so clips advance 2
frames per 1/30 s. Some moments scale the step (×0.5, ×0.25: slow motion)
or set it to 0.5. Scale channels also show and hide parts (Optimus Prime's
trailer goes from scale 0 to 1 while he transforms).

## Audio

Everything is Sony PS-ADPCM: 16-byte frames of 28 samples — byte 0 = shift
(low nibble) and filter (high nibble), byte 1 = flags (1 end, 2 loop/repeat,
4 loop start), 14 bytes of 4-bit residuals. The sound driver is
`IRX/SNDCTLTX.IRX` ("WinkySoundDriver"); it sets up the stream voices with
pitch `0xEB3` (44100 Hz).

**`D_AUDIO`** (entries of the executable's table, uncompressed): one music
track per entry, stereo, the channels interleaved every 16 bytes (frame
*2k* left, *2k+1* right), 44100 Hz. Two silent frames first; the frame pair
flagged 6 is the loop start, the pair flagged 3 the loop end (after it,
zero padding). In three short jingles the loop start is on the last,
silent frame: they play once.

**`VOICE.BIN`** has no table. Each clip starts on a 2048-byte boundary with
a silent frame, runs to a frame flagged 1 and is followed by a frame flagged
7; the rest of the 2048-byte block is zero. 3,454 clips, mono; 220 of them
are silent placeholders and ~280 are byte-identical copies. No sample rate
is stored; 22050 Hz fits the recordings (voice pitch, long-term spectrum
peaking near 350 Hz and falling smoothly to −38 dB at 11 kHz).

*Voice lines.* The executable (SLPM_654.07) groups the clips: 71 `u16`
group bases at file offset `0x1291C2` (base 65 = 3454 = the clip count),
then at `0x129250` one record per clip, `u32 ((frames + 2) << 12 | flags),
u32 sector`. A voice id is `group << 8 | index` → clip `base[group] + index`.
The story scripts (`D_SCE` entry *k*) play a voice with opcode `0x90`
sub-op 10/11: bytes `90 0A idx grp`. The speaker is set before it by
`b0 2a <BTUNIT slot | 0x80> 19 xx` (slot → unit name as for the models),
and the subtitle by `31 02 00` + `u16 w` with `w & 0x3F == 0x0E`: message
`w >> 6` of `D_MESS` entry `16 + k`. A message file is a list of strings
split by `0x1F`; `0x1D` is a line break. Shared scripts (e.g. `D_SCE 045`,
recruit lines) number their messages differently per chapter, so the tools
pick the candidate whose length fits the clip's duration (≈0.09 s per
character; length and duration correlate at 0.78 over 3,175 clips).
Group 64 (95 non-silent clips) is played by battle code, not scripts, and
has no subtitles.

**`D_SE`**: each entry is a pack — slot 0 a Sony .HD sound-bank header,
slot 1 the .BD body (the samples), slot 2 usually a copy of the .HD, then
.SQ sequences (`IECSsreV` + `IECSuqeS`, MIDI-like). The .HD is a chain of
chunks: `IECSsreV` (version), `IECSdaeH` (at +0x0C: header size, body size,
then the offsets of `IECSgorP` programs, `IECStesS` split sets,
`IECSlpmS` samples and `IECSigaV`), and `IECSigaV`: `u32 size, u32 max index`,
then *max+1* offsets to `{u32 offset in .BD, u16 sample rate, u8 loop,
u8 0xFF}`. A sample runs from its offset to its end-flag frame.

