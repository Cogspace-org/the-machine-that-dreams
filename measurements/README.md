# Measurements

Everything here runs on one CPU core. The world is two rooms, 24 by 24 pixels, a wall and a doorway; the model turns each image into eight numbers and predicts the next eight from an action (227,632 parameters, 1,000 training steps, about two minutes).

- [`verify.py`](verify.py) recomputes, from `data/`, the numbers the film says about its own measurements. Standard library only.
- `data/chNN.json`: the data the film's charts read. Chapters 00, 04, 05 and 06 are used by the film; 01 to 03 are only read by `export_ch06.py`.
- `notebooks/`: the four notebooks that made the measurements (in French, taken from a course), with weights and stored results in `notebooks/resultats/`. `notebooks/resultats_reels/` holds evaluations of the published LeWM, not used by the film.
- `scripts/export_chNN.py` re-executes a notebook and writes `data/chNN.json`.
- `inside/`: the inside of the encoder during training, the collapsed model, and one planning decision, as drawn in II.6, III.2 and IV.3.

| Film | Measurement | Data |
|---|---|---|
| I.3 | learning four buttons, then reaching three targets | `ch00.json`, `loop` |
| I.4 | surprise when a rule breaks (200 trajectories) | `ch06.json`, `surprise` |
| II.3 | wall against doorway | `ch06.json`, `wall` |
| II.4 | probes, and the raw-pixel control | `ch06.json`, `probes`, `maps` |
| II.5 | how far apart two positions become strangers | `ch06.json`, `geometry` |
| II.6 | collapse | `ch04.json`, `ch06.json`, `inside/collapse.json` |
| III.2 | one planning decision | `ch05.json`, `cem`; `inside/cem.json` |
| III.3 | 100 episodes, five planners; drift of the imagination | `ch05.json`, `episodes`; `ch04.json`, `rollout` |
| IV.2 | the distance in pixels | `ch00.json`, `pixels` |

## Reproduce

Python 3.11 with numpy, scipy, scikit-learn, matplotlib, nbformat and torch.

```
python scripts/export_ch00.py
```

The scripts overwrite `data/`. Re-run on 24 December 2026 with numpy 2.4.4 and torch 2.11.0, chapters 00, 04 and 05 pass all their checks, with differences in the last digits only (at most 0.001). Chapter 06 stops on one check: for the collapsed model, whose eight numbers are nearly constant, three probe scores move in the third or fourth decimal (0.5065 to 0.50675 for the room). Set `WM_LENIENT=1` to report such a difference instead of stopping. No number said in the film changes.
