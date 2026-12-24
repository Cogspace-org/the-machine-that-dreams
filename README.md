# The Machine That Dreams

The written notes, the sources, the code and the data behind *The Machine That Dreams: world models, from a rat's dream to robots*, a documentary by COGSPACE (54 min, English, subtitles available). It follows [*Knowing What You Know*](https://github.com/Cogspace-org/knowing-what-you-know). Channel: https://www.youtube.com/@cogspace

| | |
|---|---|
| [NOTES.md](NOTES.md) | Chapter by chapter: what the film claims, where it comes from, what it simplifies. Corrections at the end. |
| [REFERENCES.md](REFERENCES.md) | Every source. |
| [measurements/](measurements/README.md) | Everything the film measured on its small world models: code, weights, data, and a script that rechecks the numbers said in the film. |
| [video_models/](video_models/README.md) | The runs of two open video models, Cosmos-Predict2.5 and Matrix-Game 3.0: notebooks, prompts, seeds, results. |
| [transcript/](transcript/transcript.md) | The narration, chapter by chapter, and the English subtitles. |

## Check the numbers

```
python measurements/verify.py
```

Python 3, no other dependency.

## Corrections

If you see a mistake, open an issue. That is rather the point.

## Licence

Code: MIT, see [LICENSE](LICENSE). Text (notes, transcript): CC BY 4.0. The small model is a reduced version, written for this project, of LeWM (Maes et al. 2026, code and weights MIT). The videos come from Cosmos-Predict2.5-2B (NVIDIA Open Model License; Built on NVIDIA Cosmos) and Matrix-Game 3.0 (Skywork AI, Apache 2.0). The code comments and notebooks are mostly in French.
