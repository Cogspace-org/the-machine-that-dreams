# Notes

What the film claims, where it comes from, and where it simplifies. Times are the chapter starts. Full references: [REFERENCES.md](REFERENCES.md). Numbers measured for the film: [measurements/](measurements/README.md) and [video_models/](video_models/README.md).

## 0:00 The prediction game

- **The machine** is Cosmos-Predict2.5-2B. The ball came out in four runs of four, the glass stayed on the edge in two runs of two. The ball run on screen was chosen before it was made. "On time" means 0 to 4 frames late, at 16 frames per second.
- **"Nobody taught this one any physics"**: it was trained on video, and it receives a sentence describing the scene.

## Act I. Predict

### 2:50 I.1 The small-scale model
- **Craik (1943)**, chapter 5. The sentence is his, cut before its end. The Queen Mary in a tank is his example too.

### 4:40 I.2 Why you cannot tickle yourself
- **The robot** is the 1999 study: sixteen people, touch on the right palm, delays of 100, 200 and 300 ms. Ratings rose up to 200 ms, where the touch felt like an external one. Fourteen of the sixteen did not notice the delay. The brain imaging study is from 1998.
- **The copy of the command** is the authors' explanation, a model, not something seen directly.

### 6:48 I.3 The same trick, pointed at a world
- Measured. The machine is given the position of the square; only the effect of the buttons is learned.

### 9:25 I.4 When the world cheats
- Measured on 200 trajectories. Error against its normal level: 14 times for 1 pixel, 108 for 3, 347 for 8, 300 for 12.
- A change of brightness also surprises the model (2.3 times for a tenth). The film does not say so.

## Act II. The map

### 11:30 II.1 The map nobody needed
- **Everything comes from Tolman (1948)**, including Blodgett's 1929 experiment and the Y maze of Spence & Lippitt, which Tolman read in a preliminary manuscript.

### 13:51 II.2 Cells for places
- **O'Keefe & Dostrovsky (1971)**: 76 units in 23 rats, 8 of them place cells. Those eight also depended on the rat's direction, which the film leaves out. That they were looking for memories is from O'Keefe's Nobel lecture.
- **"A few dozen cells"**: Brown et al. (1998), about 8 cm of median error from 33 or 34 cells.

### 14:51 II.3 It knows where the wall is
- Measured. Peak surprise at the wall: 10 times higher for walking in than for stopping. In the doorway: 18 times higher for stopping than for crossing.

### 16:41 II.4 Probing eight numbers
- Measured. R² of the straight-line probe: 0.60 vertically, 0.25 horizontally; ten nearest neighbours: 0.9997. Raw pixels win every straight-line probe.

### 19:13 II.5 What training changed
- Measured. Untrained network, nearest neighbours: 0.99.
- **"Strangers"** means 90 % of the distance between two random positions. Raw pixels are at 89 % between 2 and 3 pixels and cross the line just after; the trained model crosses it between 5 and 6.
- **Why training does this** is our guess, and the film says so.

### 21:17 II.6 The model that predicts nothing is never wrong
- Measured. "Nearly four hundred times less" is a ratio of standard deviations (376).

## Act III. Imagine

### 23:53 III.1 The rat that hesitates
- **Vicarious trial and error**: Tolman (1948), who credits Muenzinger for the term. **The sweeps**: Johnson & Redish (2007), in CA3. This is not the replay of III.4.

### 26:07 III.2 A thousand plans before moving
- Measured. The method is the cross-entropy method. The example ends 0.38 pixel from the target.

### 28:15 III.3 Imagining is not the hard part
- Measured on 100 episodes. 31 against 33 is not a meaningful difference; that is the point.

### 31:12 III.4 The rat that dreams
- **Wilson & McNaughton (1994)** show cells firing together again in sleep, not an order. **The order and the speed** are Louie & Wilson (2001), in REM sleep.
- **Hassabis et al. (2007)**: five patients, one of whom succeeded. The fragments come from one patient's description of a beach. The result is disputed (Squire et al. 2010; reply, Maguire & Hassabis 2011), hence "if the London group is right".

### 34:00 III.5 The machine that dreams
- **Ha & Schmidhuber (2018)**: the car driver was trained in the real game; the agent trained inside the dream is the one of VizDoom "Take Cover", with about 1,100 steps in the real game where 750 counts as solved. The images of the dream are our drawings.
- **Dreamer**: DreamerV3 for diamonds without human examples, Dreamer 4 for diamonds from recordings only (0.7 % of episodes; it first imitates the players, then improves in imagination).

## Act IV. The schism

### 37:21 IV.1 The school of rendering
- **The world on screen** is our run of Matrix-Game 3.0. "What was behind you is still roughly there": Genie 3 announces a visual memory of about a minute.

### 38:37 IV.2 The ruler that measures the wallpaper
- Measured. The moved square is 3.2 times closer than the same square on a new background.
- **"A factor of about two"** is generous: from the crossings of II.5, it is 1.5 to 1.7.

### 40:45 IV.3 The school of abstraction
- **LeCun (2022)**, sections 4.5 and 4.6. "Do not predict the pixels" is the film's paraphrase, and the branch and leaves illustrate the argument.
- **"More than a million hours"**: V-JEPA 2, whose version for robots used less than 62 hours of robot video.

### 43:02 IV.4 The rendering is not the understanding
- The first film: [notes](https://github.com/Cogspace-org/knowing-what-you-know).

### 43:48 IV.5 What both of them get wrong
- **The ball, told and in the open**: [video_models/](video_models/README.md), two runs each.
- **98 %**: V-JEPA on IntPhys (Garrido et al. 2025). **96 % and under 60 %**: IntPhys 2 (Bordes et al. 2025), where V-JEPA 2 scores 57.5 % and Cosmos-4B 49.4 %. These are the models tested in that paper. In 2026, GEOPHYS (arXiv:2606.20707) reports 90.1 %, with a method that is not a world model.

### 46:18 IV.6 The bet that you can skip all this
- **Othello**: Li et al. (2023), with a non-linear probe. The game on screen is a legal game of ours.
- **Manhattan**: Vafa et al. (2024), table 2, model trained on shortest paths: valid routes fall to 69 % with detours on 1 % of turns, 8 % on 10 %. The routes are built between real taxi pick-ups and drop-offs. The same model trained on random walks resists far better, which the film does not say.

### 49:18 IV.7 Why build one on purpose
- The film's own summary. The robot's "thousand attempts" and "million" are orders of magnitude, not measurements.

## 50:40 Outro: the frozen clock

- **"Every model in this film was trained, and then it stopped"** describes how these models are used here. Systems that keep learning exist; they are the subject of the next film.

## Corrections

Mistakes found after publication will be listed here, with the date.
