# Screenshots for the user guide

These scripts make the pictures in `src/ibif_napari/manual/images/` by driving the real IBIF napari GUI on
synthetic data:

- `data.py`: a synthetic 4-channel 3D sample (DAPI, Membrane, CD3, CD8; two time points),
  made with the V&V scene generator, and a synthetic neuron for filament tracing.
- `demo_seg.py`: a classical distance-transform watershed that stands in for the Cellpose
  model, so the screenshots can be made without downloading the Cellpose weights. Remove
  the stand-in lines at the top of `shots_body.py` to use real Cellpose instead.
- `shots_body.py`: loads the data the way the ND2 reader does, clicks through every section
  and saves one PNG per step.
- `run_shots.py`: the entry point (guarded, because Cellpose runs in a spawned process).
- `protocol_shots.py`: the Protocol section's pictures (§12: record, editor, batch dialog,
  Batch jobs, a pooled table in Cytometry). It pictures the panels only, so it needs no
  display: `QT_QPA_PLATFORM=offscreen python protocol_shots.py ../../../src/ibif_napari/manual/images`.
  Nothing is sent anywhere: the cluster is a profile only, and Batch jobs is given a running
  job's status.
- `processing_shots.py`: the Processing section's pictures (§6.1), also without a display:
  `QT_QPA_PLATFORM=offscreen python processing_shots.py ../../../src/ibif_napari/manual/images`.
- `detect_shots.py`: the Detect + classify tab's picture (§7.9), also without a display, with the
  real hair cell model on a published image (it downloads 520 MB, once).
- `click_shots.py`: the Click to segment tab's picture (§7.10), also without a display, with the real
  model on a published image (it downloads 260 MB, once).

Run them in an environment with IBIF napari installed (`pip install -e ".[dev,vv]"`). On a
machine without a display, use Xvfb:

```bash
cd docs/manual/screenshots
xvfb-run -a -s "-screen 0 1920x1200x24" python run_shots.py ../../../src/ibif_napari/manual/images
```

It takes a few minutes on a CPU. Check the pictures before committing them.
