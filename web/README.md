# Oneiros in the browser

A local demo with no server: the world model, the environment and the planner, ported to JavaScript. The page has three panels: the learned planner in the box, the same plan in the model's latent space, and random actions from the same start toward the same goal. Controls pick the planner (cross-entropy method or random shooting), add error to the model, and put a wall in the box.

Not deployed anywhere. To see it:

```
python tools/export_web.py          # only if a checkpoint changed; rewrites web/model.json, web/model_walls.json and web/fixtures.json
node web/test_oneiros.mjs           # proves the port matches the Python model (about a minute)
node web/test_page.mjs              # runs the page script in Node with a stand-in DOM, no browser (about 20 s)
node web/bench.mjs                  # the numbers below (about 15 minutes, one worker thread per config)
cd web && python -m http.server 8800   # then open http://localhost:8800
```

`index.html` has to be served over http because it fetches `model.json`. Opening the file from disk will not load the model. `.github/workflows/pages.yml` can publish the page to GitHub Pages, but only when someone starts it by hand.

## What the page shows

- Learned planner: the real path, plus a dashed line for the 12 steps the model imagines next. The dashed line is read back into box coordinates by a linear fit from latent to position, made on resting and moving points across the box. Its mean error at rest is 0.04 of the box width, so the line is approximate.
- Latent view: the model's 16 latent numbers projected onto their top two principal components, refitted for each goal. The grey mesh is an 11 by 11 grid of resting positions. For the test goal the two components hold 84% of the spread. The encoded real states and the imagined plan are drawn on top.
- Model error: the slider adds Gaussian noise to every predictor weight and bias, with standard deviation equal to the slider value times the spread of that layer's weights. The seed is fixed, so a slider value always gives the same model, and the encoder is left alone. The label shows the one-step error: how far the noisy predictor's next latent lands from the clean one, divided by how far the clean one moves in a step, averaged over 64 fixed state and action pairs.
- Wall: a wall from x = 0.47 to 0.53 and y = 0 to 0.62, with a gap above it. Start and goal are drawn on opposite sides. The environment handles it (the same code is in `oneiros/env.py`). The default model was trained in an empty box and has never seen a wall inside it.
- Model: the default `model.json`, or `model_walls.json`, trained with the wall in half of its episodes. Across five training seeds, training with the wall made no measurable difference to crossing it; see the last section.

## What the tests check

| Check | Result on 2026-12-16 |
|---|---|
| Encoder output against torch, 20 observations | max error 1.9e-6 |
| Predictor output against torch, 20 latents and actions | max error 4.8e-7 |
| Environment against numpy, 4 trajectories of 40 steps with wall bounces and clipped actions | max error 1.1e-16 |
| Environment with the middle wall against numpy, 4 trajectories of 60 steps, 52 steps hitting the wall | max error 2.2e-16 |
| Planner cost for 16 action sequences against torch | max relative error 8.9e-7 |
| `model_walls.json`: encoder, predictor and planner cost against torch, 20 observations with and without the wall flag | max error 1.4e-6, 2.4e-7, relative 4.6e-7 |
| The wall flag in `PointMass.obs()`: read by `model_walls.json`, ignored by `model.json` | exact |
| `planDetailed` gives the same first action as `plan`; its latents and cost agree with the predictor and `scoreSequences` | exact |
| Random shooting keeps the cheapest of its samples | exact |
| Model error: 0 changes nothing, the encoder is untouched, the error grows with the slider | 0.24, 0.69, 1.10 of a step at 0.1, 0.3, 0.5 |
| Latent view: variance kept, axes oriented with the box, read-out error at rest | 84%, mean 0.040 |
| Behaviour, 20 seeded episodes, 60 steps each, tolerance 0.12 | planner 20 of 20, random 6 of 20, median 13 steps |
| Page script in Node: loads both models, runs an episode, every control works, nothing drawn at NaN | passes |

The behaviour check uses the port's own random numbers, so its episodes are not the ones in the Python gate (95% against 20%). Both say the same thing, and neither is the other's reproduction.

## Measured: planners, model error and the wall

From `node web/bench.mjs` on 2026-12-16: 50 fixed start and goal pairs (seeds 0 to 49), at most 60 steps, success within 0.12 of the goal. Every config sees the same pairs. Steps are counted over the episodes that reached the goal. The raw output is in `bench_results.json`.

CEM is the planner the Python code uses by default: 3 rounds of 256 sequences, each refitted to the best 10%. Random shooting is Python's `method="random"`: one round of uniform sequences, keep the cheapest. Random shooting with 768 sequences makes the same number of predictor calls as CEM.

| Planner | Model error (one-step error) | World | Reached | Median steps | Mean steps |
|---|---|---|---|---|---|
| CEM, 3 x 256 | none | open box | 50/50 | 16 | 15.2 |
| Random shooting, 256 | none | open box | 50/50 | 19 | 19.5 |
| Random shooting, 768 | none | open box | 49/50 | 18 | 17.3 |
| Random actions | none | open box | 14/50 | 12 | 14.7 |
| CEM | 0.1 (0.24 of a step) | open box | 49/50 | 15 | 15.9 |
| CEM | 0.2 (0.46) | open box | 41/50 | 15 | 16.3 |
| CEM | 0.3 (0.69) | open box | 32/50 | 17 | 15.3 |
| CEM | 0.5 (1.10) | open box | 28/50 | 23.5 | 27.0 |
| Random shooting, 768 | 0.3 (0.69) | open box | 38/50 | 18.5 | 16.9 |
| CEM | none | start and goal on opposite sides, no wall | 50/50 | 23.5 | 24.5 |
| CEM | none | same pairs, with the wall | 25/50 | 30 | 31.0 |
| Random shooting, 768 | none | same pairs, with the wall | 25/50 | 35 | 32.3 |
| Random actions | none | same pairs, with the wall | 1/50 | 46 | 46 |

The wall rows were measured again on a second block of 50 pairs (seeds 50 to 99), and the first block was rerun after the obstacle fix in `dd77250` (a step can no longer end inside a wall). Each config ran on its own, one after another. The rerun of seeds 0 to 49 gave exactly the numbers above. Raw output is in `bench_walls.json`.

| Planner, with the wall | Seeds 0 to 49: reached, median, mean steps | Seeds 50 to 99: reached, median, mean steps | Both blocks: reached |
|---|---|---|---|
| CEM, 3 x 256 | 25/50, 30, 31.0 | 24/50, 26.5, 28.4 | 49/100 |
| Random shooting, 768 | 25/50, 35, 32.3 | 22/50, 34, 33.7 | 47/100 |
| Random actions | 1/50, 46, 46 | 1/50, 51, 51 | 2/100 |

The second block has no no-wall reference row; it was not part of this rerun.

How I read it:

- With the clean model both planners reach almost every goal. CEM gets there a little faster, median 16 steps against 18 at the same budget. Random shooting with a third of the budget still reaches all 50, so on this task CEM buys speed and not success.
- Model error hurts gradually. A one-step error of a quarter of a step costs almost nothing. At 0.69 of a step CEM reaches 32 of 50, and at 1.10 it reaches 28, still twice the rate of random actions.
- At 0.3 noise random shooting reached 38 and CEM 32. That is one run of 50 episodes, and I would not read a ranking into a gap of 6.
- The wall halves success for both planners: 25 of 50 on the first block, against 50 of 50 on the same pairs without it, and 24 (CEM) and 22 (random shooting) of 50 on the second block. The successful episodes take longer. The model's imagination has no wall in it, so the plans aim at the goal as if the box were empty. Random actions crossed once in 50.

Imagination drift: for each episode's first plan, the benchmark plays the 12 planned actions in the real environment and compares the imagined latents with the encoded real ones, as a fraction of the latent distance from start to goal. With the clean model (CEM, open box) the median gap is 0.08 after 1 step, 0.27 after 4 and 0.75 after 12. The 12-step plan is only roughly right by its end, which is why the planner replans every step. At 0.5 noise the gaps are 0.19, 0.52 and 1.18.

Speed: in the first run CEM and 768-sample random shooting each took about 0.39 s per step and 256-sample random shooting 0.12 s, but thirteen configs were running at once on one i9-13900K, so those times are inflated. In the wall reruns, one config at a time, CEM took 0.22 to 0.29 s per step and 768-sample random shooting 0.23 to 0.24 s. All of these are single runs.

## A model trained with the wall

`oneiros/checkpoint_walls.pt`, exported as `model_walls.json`, was trained with the same script and settings as `checkpoint.pt` except for three: 400 random-policy episodes instead of 200, the middle wall in every second one (`--wall-fraction 0.5`), and training seed 1:

```
python -m oneiros.train --obs-mode vector --steps 4000 --n-episodes 400 --wall-fraction 0.5 --seed 1 --checkpoint oneiros/checkpoint_walls.pt
```

Training took 11 s on CPU. State and goal look the same in both worlds, so this model gets a seventh input, a wall flag that is 1 when the wall is in. The page's Model menu switches between the two models. Seed 1 was picked before any wall test, as the lowest seed that reached at least 28 of 30 open-box goals in a pilot on seeds 1000 to 1029.

### The two committed models

From `node web/bench.mjs` on 2026-12-16, CEM 3 x 256, each config run on its own. Raw output is in `bench_walls_model.json`.

| World | Model | Seeds 0 to 49: reached, median steps | Seeds 50 to 99: reached, median steps | Both blocks |
|---|---|---|---|---|
| Wall, start and goal on opposite sides | `model.json` (training seed 0), never saw the wall | 25/50, 30 | 24/50, 26.5 | 49/100 |
| Wall, start and goal on opposite sides | `model_walls.json` (training seed 1) | 3/50, 19 | 5/50, 23 | 8/100 |
| Open box | `model.json` | 50/50, 16 | 50/50, 16.5 | 100/100 |
| Open box | `model_walls.json` | 45/50, 13 | 45/50, 15 | 90/100 |
| Wall, no model: CEM on the true simulator | none | 29/50, 17 | 32/50, 16.5 | 61/100 |
| Same pairs without the wall, CEM on the true simulator | none | 50/50, 14 | 50/50, 14 | 100/100 |

These two models differ in their training data and in their training seed, and the next table shows that the seed alone moves results by more than this gap.

### Five training seeds per recipe

`tools/seed_sweep.py` trains each recipe on seeds 1 to 5, with no seed selection, and runs CEM on 100 wall pairs and 100 open-box pairs. Running bench.mjs on 15 models would take over three hours, so the sweep uses the Python planner: the same CEM, cost, tolerance, step limit, wall and pair rule, but numpy's random numbers, so its pairs are not bench.mjs's. As a check, the two committed models score 48 and 13 of 100 with the wall and 99 and 87 in the open box in this harness, against 49, 8, 100 and 90 in bench.mjs. Run on 2026-12-16, one model at a time; raw output in `docs/seed_sweep.json`.

| Recipe | Wall, reached of 100 per seed | Wall mean (sd) | Open box, reached of 100 per seed | Open mean (sd) |
|---|---|---|---|---|
| Original: 200 episodes, no wall | 19, 46, 15, 23, 12 | 23 (13.5) | 36, 80, 70, 96, 63 | 69 (22) |
| 400 episodes, half with the wall | 13, 30, 27, 19, 32 | 24 (8) | 87, 98, 43, 100, 31 | 72 (32) |
| 200 episodes, half with the wall | 31, 37, 10, 9, 29 | 23 (13) | 88, 89, 63, 30, 32 | 60 (29) |
| 400 with the wall, flag forced to 0 in the wall world | 32, 37, 8, 38, 3 | 24 (17) | | |
| 200 with the wall, flag forced to 0 in the wall world | 37, 34, 10, 12, 4 | 19 (15) | | |

How I read it:

- Training with the wall made no measurable difference to crossing it. All three recipes average about 23 of 100, and the seeds spread from 9 to 46. Five seeds cannot rule out a small effect either way. The earlier reading, that wall training makes crossings worse (8 against 49), came from comparing one model per recipe, and it does not hold up.
- The training seed matters more than anything else measured here. The same recipe reaches anywhere from 30 to 100 of 100 open-box goals depending on the seed. The committed `checkpoint.pt` (seed 0: 48 with the wall, 99 open) is better than all five fresh seeds of its own recipe, both with the wall and in the open box. The numbers in the tables above describe that one model, not its recipe.
- Halving the open data (200 episodes with half walled) did not clearly cost open-box skill either: 60 against 69 on average, inside the spread.
- Forcing the flag to 0 helps some seeds (seed 1 of the 400 recipe: 13 to 32) and hurts others (seed 5: 32 to 3). The flag changes behaviour, but not in a consistent direction.

The planner caps what any model could do. With the true simulator in place of a model, it crosses 61 of 100 bench.mjs pairs, because its cost rewards getting closer to the goal by the end of 12 steps and going around the wall first means moving away. On the harder pairs at seeds 1000 to 1019 it crossed 6 of 20. Few training steps touch the wall: 84 of 10,000 walled steps for the seed 1 model, because random pushes rarely carry the dot that far.

What would have to change to plan around the wall: data that actually reaches the wall and the gap, a planner cost that knows the box is split (a longer horizon or a learned distance), and a training recipe stable enough across seeds that one model says something about the recipe. None of these has been tried.

## Limits

The demo runs the vector models (true state as input), not the image model. Neither vector model plans around the wall, and results vary a lot with the training seed (previous section). The latent view is a linear projection of a nonlinear space, so distances in it are only roughly faithful. Browsers vary in speed.
