# Oneiros in the browser

A local, no-server demo: the world model, the environment and the planner, ported to JavaScript. Left panel is the learned planner, right panel is random actions, same start and goal.

Not deployed anywhere. To see it:

```
python tools/export_web.py          # only if the checkpoint changed; rewrites web/model.json and web/fixtures.json
node web/test_oneiros.mjs           # proves the port matches the Python model (about a minute)
cd web && python -m http.server 8800   # then open http://localhost:8800
```

`index.html` has to be served over http because it fetches `model.json`. Opening the file from disk will not load the model.

## What the test checks

| Check | Result on 2026-12-15 |
|---|---|
| Encoder output against torch, 20 observations | max error 1.9e-6 |
| Predictor output against torch, 20 latents and actions | max error 4.8e-7 |
| Environment against numpy, 4 trajectories of 40 steps with wall bounces and clipped actions | max error 1.1e-16 |
| Planner cost for 16 action sequences against torch | max relative error 8.9e-7 |
| Behaviour, 20 seeded episodes, 60 steps each, tolerance 0.12 | planner 20 of 20, random 6 of 20, median 13 steps |

The behaviour check uses the port's own random numbers, so its episodes are not the ones in the Python gate (95% against 20%). Both say the same thing, and neither is the other's reproduction.

## Limits

The demo runs the vector model (true state as input), not the image model. Each planning step takes about 0.2 s in Node. Browsers vary.
