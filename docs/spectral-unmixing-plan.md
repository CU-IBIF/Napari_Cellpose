# Plan: spectral unmixing in Processing

Status: **S1, S2 and S4 built in 0.52.0** (2026-12-24); S3 and S5 are not started. The survey of
methods, with their licences and patents, and the trial results are in the project's planning
document; this file records what was decided and what the code does.

## Decisions (from review, 2026-12-24)

1. **Lambda stacks from the start** (S1 and S2 together), not filter channels alone.
2. **Both ways to the spectra**: without controls (estimated from the image), and from
   single-stained controls. Marked regions and typed values complete them.
3. The solver is our own code, from the published mathematics. Not used: PICASSO (KAIST patents),
   HyU (USC patent), λSplit (code not released, patents pending), and the code of Kumar et al. 2025
   (no licence file).

## Phases

| Phase | Content | State |
|---|---|---|
| S1 Filter channels | Poisson (Richardson–Lucy) and least squares, matrix from controls or typed in, checks, GPU, server | **Built** |
| S2 Lambda stacks | One layer per stack (ND2, CZI, LIF, TIFF), steps that change the channels, in protocols too; marked regions; autofluorescence as a dye | **Built** |
| S3 Dim images | A smoothness term with its strength set from the noise. In the trial it cut the error by a further 32–40 % | Next |
| S4 Without controls | Spectra estimated from the mixed image, which the user checks and edits | **Built** |
| S5 Learned methods | A trial of MicroSplit in its own environment; look at λSplit again when its code and licence are out | Later |

## How it is built

- `_processing/unmixing.py`: the matrix as plain data in the step's settings (so it is saved with
  pipelines, workspaces and protocols), the solvers, `reference` (a dye's spectrum from a control
  or a region) and `estimate` (from the image: successive projections find the purest pixels, then
  non-negative matrix factorisation for photon noise refines them).
- `StepSpec.outputs`: a step that changes the channels says which it makes, from its settings and
  the channels it gets. The pipeline, the protocol format and the runner ask it before running.
- `_processing/bands.py`: a lambda stack is one layer with a first axis `L`. A pipeline gets it as
  one channel per band, so every step works on it, and it is put together again afterwards unless
  its bands were unmixed.
- `_reader.band_wavelengths`: 8 or more channels with evenly spaced wavelengths are a lambda stack.
- `_unmixing_box.py`: the *Mixing matrix* box of the panel.

## What was checked

- Synthetic scenes: V&V VV-UNM-01 (amounts), VV-UNM-02 (controls), VV-UNM-03 (without controls).
- A public 32-band Zeiss confocal stack (Zenodo 11042811) opens as one lambda stack. With 8 dyes
  estimated without controls, 6 of the 8 images correlate at 0.86–0.98 with one of the 11 images
  its authors unmixed with their own spectra; the other two at about 0.5. So: useful, and to be
  checked by a person.

## Open

- **Real files**: lambda stacks from Nikon and Leica were tested only on synthetic files. A real one of
  each, and a real data set with its single-stained controls, are needed.
- **Fewer channels than dyes** cannot be solved by a matrix (S5).
- The authors of the Richardson–Lucy unmixing paper have a patent application on their imaging
  approach (WO2024003253A1); the institution's technology transfer office should look at it before
  a public release.
