# VocalCrunch (v0.2, work in progress)

A simple vocal plugin (VST3 + Standalone, JUCE 7) with two knobs:

- **VOCAL**: makes a raw vocal sound like a modern, expensive pop vocal (reference: *Cold Water* acapella) while keeping it alive:
  - stabilizes the voice's timbre regardless of the note sung or the singer's head movement;
  - gently levels the volume;
  - adds harmonic "crunch"/crisp detail and air;
  - controls sibilance.
- **iPHONE**: adds the processed-iPhone voice character: denoiser-artifact texture, dense but musical leveling, voice EQ and a phone-style top-end roll-off.

No reverb, echo or stereo/space processing. Only the character of the voice itself.

## Signal flow (`Source/Engine.h`)
```
in → TimbreStabilizer (STFT 1024/256, latency N)
   → CharacterChain (lookahead rider, light opto comp ≤ ~3 dB, harmonic exciters, air, dynamic-shelf de-esser, slow gated auto-gain)
   → IPhoneCharacter (own knob; dual-STFT synthetic denoiser 1024/256 with harmonic-peak protection, gated AGC, comp, voice EQ, split de-esser, LPF 15k→10k)
   → A/B crossfade vs latency-matched dry → safety limiter (−0.5 dBFS)
```
- Total latency: 2048 samples at 44.1/48 kHz.
- Both knobs at 0 = bit-near-exact dry signal (null ≈ −144 dB).

| File | What it does |
|---|---|
| `TimbreStabilizer.h` | MPM pitch tracking + True Envelope (Röbel/Rodet), corrects only the slow/broad shape toward the singer's own long-term average (±6/+4 dB), plus a gentle soothe-like resonance tamer. Vowel/formant movement is preserved (~92–94 % kept). |
| `CharacterChain.h` | Main-knob character: harmonics-only exciters (bounded full-wave + cubic generators, high-passed), no linear-EQ parallel paths. |
| `IPhoneCharacter.h` | The iPhone character. |

## Measurements (26 s dry pop vocal, 44.1 kHz)

| VOCAL / iPHONE | loudness Δ | 300 ms level range on sung parts (dry 11.2 dB) | crest (dry 17.9) |
|---|---|---|---|
| 0.5 / 0 | −0.1 | 9.5 | 18.1 |
| 1 / 0 | −0.1 | 8.6 | 20.1 |
| 0 / 1 | +0.4 | 9.8 | 18.3 |
| 1 / 1 | +0.5 | 9.6 | 17.3 |

CPU: ~430 ns/sample stereo (one core, −O2).

## Build
Windows build is cross-compiled from Linux with MinGW (`mingw.cmake`). JUCE 7.0.12 is taken from `../JUCE`, or fetched automatically.
```
cmake -S . -B build-win -G Ninja -DCMAKE_TOOLCHAIN_FILE=mingw.cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-win --target VocalCrunch_Standalone
```
Native builds (Linux/macOS/MSVC) work with a plain `cmake -S . -B build`.

`tools/` holds offline renderers and measurement scripts for each module. Raw format: float32 interleaved stereo. Example: `tools/engine/re.cpp in.raw out.raw <vocal 0..1> <iphone 0..1>`.

## Status / known open points
- Tuned by measurement; not yet approved by ear.
- At iPHONE = 1, soft sung phrases are still raised ~+4 dB by design (AGC).
- Low-end drift (proximity effect) is only partly stabilized.
- The VST3 build needs the `juce_vst3_helper` step (fails under cross-compile; to fix).
- The UI is a test UI; a real design comes later.

## License
Uses JUCE (AGPLv3 / commercial). Own code: all rights reserved for now.
