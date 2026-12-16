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

The obvious fix for the wall was to train with it. I trained a second model with the same script and settings, with three changes: 400 episodes instead of 200, the wall in every second one, and a seventh input that tells the model whether the wall is in. That took 11 seconds. I picked its training seed before any wall test, as the lowest seed that reached at least 28 of 30 goals in an open-box pilot on seeds no benchmark uses. That rule mattered: seed 0 reached 6 of 30, and the original recipe at seed 1 reached only 5 of 30.

The new model made things worse. Measured on 2026-12-16 with CEM on both blocks of 50 pairs, one setting at a time:

| Setting | Old model | Model trained with the wall |
|---|---|---|
| Wall, start and goal on opposite sides, 100 pairs | 49/100, medians 30 and 26.5 | 8/100, medians 19 and 23 |
| Open box, 100 pairs | 100/100, medians 16 and 16.5 | 90/100, medians 13 and 15 |

I also ran the planner with no model at all: the same CEM search and the same form of cost, but scoring each sequence in the real simulator. It crossed the wall in 61 of the same 100 pairs. So even a perfect model would cross only about 6 times in 10 with this planner, because its cost rewards getting closer to the goal by the end of 12 steps, and going around the wall first means moving away. The old model, which does not know about the wall, gets 49. The new one gets 8.

In a Python pilot the new model reached 17 of 50 wall goals with its wall input forced to 0 and 8 with it on, so its knowledge of the wall is what hurts. Only 84 of its 10,000 walled training steps touched the wall. My untested guess is that it learned that pushing toward the wall does nothing, without learning where the gap is, and the planner stalls in front of it. Its one-step prediction is also weaker than the old model's (0.76 of the do-nothing baseline against 0.17).

I kept the model in the demo as a documented negative. Planning around the wall would need two things this run did not have: training data that actually reaches the wall and the gap, and a planner cost that knows the box is split, such as a longer horizon or a learned distance. `web/README.md` has the full table, including the no-model rows.

## Limits

- It is a toy. One dot, a box, a model of about 240 KB that reads the true position and velocity. The repository's image model, which plans from pixels, is not in the demo.
- Neither model plans around the wall. The default one was trained without it. The one trained with it crosses less often (8 in 100 against 49), and the planner's cost would limit even a perfect model to about 61.
- The latent view is a straight-line projection of a curved space and the dashed path in the box is a straight-line read-out, so both are approximate pictures of what the model thinks.
- The numbers come from one run of 50 episodes per setting (two blocks of 50 for the wall settings). Gaps of a few episodes between settings, such as 38 against 32 for random shooting and CEM at one noise level, are not a ranking.
- The page's random numbers differ from Python's, so its episodes are not the ones in the Python tests. The Python gate reports the planner at 95% against 20% for random over 20 seeds; the JavaScript runs agree in direction, not episode by episode.
- The page is not hosted yet. A manual GitHub Pages workflow is in `.github/workflows/pages.yml` and does nothing until someone runs it.
