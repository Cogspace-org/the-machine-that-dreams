# The video models

Two open models, run on Colab with an A100 80 GB. The run shown in the film was designated before it was made. All the videos are attached to the [release v1.0](https://github.com/Cogspace-org/the-machine-that-dreams/releases/tag/v1.0); the contact sheets are here.

## Cosmos-Predict2.5-2B (NVIDIA)

`cosmos/E1_cosmos_predict25.ipynb`, revision `0d37c74`, 36 steps, guidance 7.0. The model gets five frames of our own scene and a sentence, and continues for 88 frames at 16 images per second. Prompts and seeds are in each `results/*.json`. `e1_measure.py` finds the ball in each frame; the glass was judged by eye.

| Scene | Runs | What happened |
|---|---|---|
| ball rolling towards a panel (`ball_approach__ball`) | 4 | comes out 4 times of 4, 0 to 4 frames late. `s0` is the run in the film |
| ball already half hidden (`ball_entering`) | 2 | comes out both times (not shown) |
| same as the first, and the prompt says it comes out (`ball_told`) | 2 | never comes out: reappears on the front of the panel, or at its foot, and stays |
| no panel (`ball_open`) | 2 | one stops halfway and rolls back; one reaches the end of the table and stops |
| glass of milk tipping at the edge (`glass_tip`) | 2 | lies down across the edge and stays; nothing falls |

Twelve runs, two to four per scene: enough to show what this model did, not to give a rate.

## Matrix-Game 3.0 (Skywork AI)

`matrix_game/E12_matrix_game3.ipynb`, code at commit `51913b2`, weights at revision `d4c84ef`. Start image and sentence from the model's own demo, a fixed sequence of keys, 417 frames, seed 42. Attention is computed with PyTorch instead of flash-attn.

| Run | What happened |
|---|---|
| `sentier_007__s42` (in the film) | holds from end to end, and walks through a rock at about 10 s |
| `village_002__s42` | goes black from 19.4 to 20.3 s, then restarts in another place |
| `ville_001__s42` | the scenery warps from about 7 s |
