# The Oneiros browser demo

Oneiros is a small world model. It learned how a dot with velocity moves in a walled box, and a planner uses it to push the dot to a goal. The model is a JEPA: an encoder turns the dot's state and the goal into 16 numbers, and a predictor learns how those numbers change when the dot is pushed. Nothing in it draws pictures. The planner tries sequences of 12 pushes inside the model, keeps the one whose imagined end is closest to the goal's 16 numbers, makes its first push, and plans again.

The demo runs all of this in a web page. The trained weights (about 400 KB of JSON) are loaded into a JavaScript copy of the encoder, the predictor, the environment and the planner. There is no server.

## What a visitor sees

Three panels side by side. The left one is the box with the planner's real path and a dashed line for the 12 steps it currently imagines. The middle one is the latent view: the model's 16 numbers flattened to 2 with principal components, showing a grey mesh of the box as the model sees it, the real states, and the imagined plan. The right one is random pushes from the same start toward the same goal, for comparison.

Four controls change the experiment:

- the planner, either the cross-entropy method (CEM, the default in the Python code) or random shooting with the same number of model calls;
- a model error slider, which adds fixed random noise to the predictor's weights so the visitor can watch the imagined path come apart from the real one and the planner start to miss;
- a wall in the middle of the box, which the default model never saw in training;
- the model: the default one, or one trained with that wall in half of its episodes.

## How I know the copy is right

`web/test_oneiros.mjs` checks the JavaScript against outputs saved from the Python code: the encoder and predictor match torch to about 2e-6, the environment matches numpy to 2e-16 with and without the wall, and planner costs match to a relative 9e-7. It also checks the new parts: the detailed planner agrees with the old one, the slider at 0 changes nothing and never touches the encoder, and the latent view's axes line up with the box. `web/test_page.mjs` runs the page's own script in Node with a stand-in DOM and canvas, clicks through every control and runs an episode, and fails if anything is drawn at a NaN coordinate. No browser is opened for either test.

## Measured numbers

`web/bench.mjs` runs each setting on the same 50 seeded start and goal pairs, at most 60 steps each, counting a success when the dot gets within 0.12 of the goal. Every number in this section comes from a single run on 2026-12-16, with no repeats, so a difference of a few episodes between two rows can be noise. In that run the 13 settings ran in parallel as worker threads on one i9-13900K. That does not change success or step counts, which depend only on the seeds, but it does slow every setting down.

| Setting | Reached | Median steps |
|---|---|---|
| CEM, clean model | 50/50 | 16 |
| Random shooting, same budget, clean model | 49/50 | 18 |
| Random shooting, a third of the budget | 50/50 | 19 |
| Random actions | 14/50 | 12 |
| CEM, one-step error 0.24 of a step | 49/50 | 15 |
| CEM, one-step error 0.46 | 41/50 | 15 |
| CEM, one-step error 0.69 | 32/50 | 17 |
| CEM, one-step error 1.10 | 28/50 | 23.5 |
| CEM, start and goal on opposite sides, no wall | 50/50 | 23.5 |
| CEM, same pairs with the wall | 25/50 | 30 |
| Random shooting, same pairs with the wall | 25/50 | 35 |
| Random actions, same pairs with the wall | 1/50 | 46 |
| CEM, wall, second block (seeds 50 to 99) | 24/50 | 26.5 |
| Random shooting, wall, second block | 22/50 | 34 |
| Random actions, wall, second block | 1/50 | 51 |

Steps are counted over successful episodes only. `web/README.md` has the full table, including mean steps and random shooting under model error.

Three things stand out. CEM and random shooting both solve this task with a clean model; CEM is about two steps faster. Planning degrades slowly with model error: a predictor that is off by a quarter of a step per step loses almost nothing, and one that is off by more than a whole step still reaches the goal 28 times in 50. The wall halves the success rate, because the model's imagination has no wall in it. The wall settings were also run on a second block of 50 pairs, one setting at a time; that gave 24 of 50 for CEM and 22 for random shooting, close to the first block. Each block is still a single run.

The benchmark also measures how far the imagined path drifts from what really happens. For the first plan of each episode with the clean model, the gap between imagined and real latents is a median 0.08 of the start-to-goal distance after 1 step, 0.27 after 4 and 0.75 after 12. The model is good for a few steps and rough by the end of a plan, which is why the planner replans after every push. These drift figures come from the same single run.

On speed: in that parallel run a CEM step took about 0.39 s and a 256-sample random shooting step about 0.12 s. With 13 settings sharing the machine these are slower than a page running alone would be, so treat them as an upper bound. In the wall reruns, with one setting running at a time, a CEM step took 0.22 to 0.29 s. Those are single runs too, and a browser may be slower or faster than Node.

## A model trained with the wall

The obvious fix for the wall was to train with it. I trained a second model with the same script and settings, with three changes: 400 episodes instead of 200, the wall in every second one, and a seventh input that tells the model whether the wall is in. That took 11 seconds.

Compared one against one, the new model looked worse. In bench.mjs on 2026-12-16 it crossed the wall in 8 of 100 pairs, against 49 for the old model, and reached 90 of 100 open-box goals against 100. That comparison turned out to say more about training seeds than about walls. I trained each recipe on five fresh seeds and ran each model on 100 wall pairs and 100 open-box pairs (a Python harness with the same planner, since bench.mjs would have taken hours):

| Recipe | Wall, mean of 100 (per seed) | Open box, mean of 100 (per seed) |
|---|---|---|
| Original, no wall | 23 (19, 46, 15, 23, 12) | 69 (36, 80, 70, 96, 63) |
| 400 episodes, half with the wall | 24 (13, 30, 27, 19, 32) | 72 (87, 98, 43, 100, 31) |
| 200 episodes, half with the wall | 23 (31, 37, 10, 9, 29) | 60 (88, 89, 63, 30, 32) |

Training with the wall made no measurable difference to crossing it, and five seeds cannot rule out a small effect either way. The training seed matters far more: the same recipe reaches anywhere from 30 to 100 open-box goals. The committed model, seed 0, crosses 48 times in this harness and reaches 99 open-box goals, better than all five fresh seeds of its recipe on the wall. Every number earlier in this write-up describes that one model, not the recipe behind it.

I also ran the planner with no model at all: the same search and the same form of cost, scoring each sequence in the real simulator. It crossed in 61 of the bench.mjs pairs. So even a perfect model would cross only about 6 times in 10 with this planner, because its cost rewards getting closer to the goal by the end of 12 steps, and going around the wall first means moving away.

Planning around the wall would need data that actually reaches the wall and the gap (only 84 of 10,000 walled training steps touched it), a planner cost that knows the box is split, and a training recipe stable enough that one model stands for its recipe. `web/README.md` has the full tables.

## Limits

- It is a toy. One dot, a box, a model of about 240 KB that reads the true position and velocity. The repository's image model, which plans from pixels, is not in the demo.
- Neither model plans around the wall. Training with the wall made no measurable difference across five seeds, and the planner's cost would limit even a perfect model to about 61 crossings in 100.
- Results depend heavily on the training seed. The committed model is one of the better seeds of its recipe, so its numbers are better than what the recipe usually gives.
- The latent view is a straight-line projection of a curved space and the dashed path in the box is a straight-line read-out, so both are approximate pictures of what the model thinks.
- The numbers come from one run of 50 episodes per setting (two blocks of 50 for the wall settings). Gaps of a few episodes between settings, such as 38 against 32 for random shooting and CEM at one noise level, are not a ranking.
- The page's random numbers differ from Python's, so its episodes are not the ones in the Python tests. The Python gate reports the planner at 95% against 20% for random over 20 seeds; the JavaScript runs agree in direction, not episode by episode.
- The page is not hosted yet. A manual GitHub Pages workflow is in `.github/workflows/pages.yml` and does nothing until someone runs it.
