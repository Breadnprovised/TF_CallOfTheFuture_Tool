Transformers: Call of the Future (PS2, SLPM-65407) - Model, Texture & Audio Tools
===================================================================================

Requirements
------------
- Python 3.8 or newer (with tkinter, included in the standard Windows/macOS
  installers).
- Packages:   pip install numpy pillow "pyglet>=2.1"
  (pyglet is needed for the model viewer and for playing sounds in the
  audio viewer.)
- Model viewer only: a graphics card/driver with OpenGL 3.3.
- The game's files copied off the disc (or extracted from the ISO with
  7-Zip, ImgBurn, etc.). Point the tools at the folder that holds
  SLPM_654.07 and the D_*.BIN files. The audio viewer also needs
  D_AUDIO.BIN, VOICE.BIN and D_SE.BIN (the others don't); D_MOVIE.BIN is
  not used.
- Keep the scripts folder next to the .bat files.

Viewers
-------
Double-click a .bat file, or drag the game folder onto it.

  Texture Viewer.bat
      Lists every texture in the game (6,393; 2,620 different pictures with
      duplicates hidden, the default): face portraits, cut-ins, menu
      and radar graphics, and every model texture with each palette it is
      used with. Preview, search, export to PNG.
      Asks for the game folder when it starts if you didn't drag one onto it.

  Model Viewer.bat
      Lists every model (642: characters named from the game's unit list,
      e.g. "Optimus Prime (Convoy)", battle units, effects, special-attack
      props, maps) and shows it textured in 3D (asks for the folder).
      Up/Down = next model, left drag = orbit, right drag = pan, wheel = zoom.
      H = key list, I = surface inspector, S = skeleton,
      A = animations: the clips the game uses for the unit (its own pack:
      transformation, special attacks; its battle moveset: idle, walk,
      attacks, hits), then other units' clips that fit, with play /
      pause, frame step ([ ]), loop, speed and a timeline to scrub.
      E = export .glb + PNG textures, O = export settings
      (Merge Pieces, Convert to Texture Atlas, Separate Robot and Vehicle
      Modes, Export Skeleton, Export Animations).
      K = sky domes on maps, N = show/hide duplicate models.

  Audio Viewer.bat
      Lists every sound in the game: 48 music tracks (D_AUDIO, with their
      loop points), 3,454 voice clips (VOICE.BIN) and 737 sound-effect
      samples (D_SE sound banks). Duplicates and silent placeholder clips
      are hidden by default. 3,175 voice clips show their line and
      speaker (from the story scripts; searchable). Shows the waveform, plays it (Space / double-
      click; Loop, volume, click the waveform to jump) and exports .wav
      (Export selected / Export all listed). Asks for the folder.

Command-line tool (in the scripts folder)
-----------------------------------------
  Extractor            python scripts\cotf_extract.py OUT_DIR "D:\PS2\CotF"
      Exports every model (.glb with skeleton and the model's own animations
      + PNG; --animations own|moves|all|none, --separate, --split-modes, --atlas
      [--atlas-keep-tiling, --atlas-any-size, --atlas-square],
      --no-skeleton,
      --obj for OBJ + MTL)
      and every texture (PNG), grouped by archive (D_MODEL, D_BTUNIT, ...).
      --audio also exports every sound as .wav (--audio-only: just those).
      python scripts\cotf_extract.py --list "D:\PS2\CotF"
      lists what is in every archive.

The texture and audio viewers ask where to export. The model viewer saves exports
(.model_exports - the "Export Folder" button opens it) and screenshots
(screenshots) in this folder.
See MANUAL.txt for every key, option and detail, and FORMAT.md for the
file format notes.
