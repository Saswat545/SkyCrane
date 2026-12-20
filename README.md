# SkyCrane

**A reinforcement learning simulator for placing rescue supplies on a moving boat.** SkyCrane tests a quadrotor lowering a suspended case in wind and swell. For rescue crews and the people waiting for supplies, the useful handoff is one where the case stays aboard after release.

[![SkyCrane lowering a case onto a moving rescue boat](media/story-poster.jpg)](media/SkyCrane-story.mp4)

[Try the live demo](https://saswat545.github.io/SkyCrane/) · [Watch the 70-second project story](media/SkyCrane-story.mp4) · [Watch one full delivery](media/SkyCrane-full-delivery.mp4) · [Read the timed voiceover script](media/voiceover-script.md)

## Run the browser demo

Open the [GitHub Pages demo](https://saswat545.github.io/SkyCrane/) to try it online. To run the demo from a local clone, install a version of Node.js supported by the Vite version in `package-lock.json`, then run:

```sh
npm ci
npm run dev
```

Open the local address printed by Vite. Select **Light swell** and choose **Launch delivery**. Then repeat with **Higher swell**. You can also adjust the boat speed and lateral wind force independently. The demo uses the bundled ONNX checkpoint and runs physics and inference locally in a WebAssembly and WebGL browser. Build static files with `npm run build`.

## How the handoff works

1. A conventional controller tracks the boat and lowers the quadrotor. Proximal Policy Optimization (PPO) supplies bounded corrections to the controller’s force.
2. MuJoCo simulates the drone, suspended case, moving deck and contact. In coastal mode, a traveling wave prescribes the deck’s heave and pitch, and the delivery judge measures speed relative to the moving surface.
3. Gentle contact allows release. Success requires one uninterrupted second of deck contact after release and no hard impact. Loss of contact resets the timer.

The physics use a simplified cable and direct body forces. The boat’s motion is a prescribed wave response, and the rain in the film is a visual setting. This is a simulation prototype for experimenting with the handoff.

## What the policy achieved

The training run reached **300,032 steps**. The browser ships the **266,240-step checkpoint** selected on a separate validation set. The baseline and the selected PPO policy ran the same fixed-height deck cases, with distinct test seeds and varied boat speeds and wind forces.

| Metric | Baseline | Selected PPO |
| --- | ---: | ---: |
| Standard deliveries | 36/36 | 36/36 |
| Stress deliveries | 24/24 | 24/24 |
| Mean first contact speed, standard | 0.083 m/s | 0.058 m/s |
| Mean maximum case swing, standard | 3.76° | 4.75° |
| Mean delivery time, standard | 7.76 s | 4.54 s |

The learned controller matched the baseline’s success count and delivered faster with gentler mean contact on the standard set. Its average maximum swing increased. The checkpoint from the end of training missed one stress case. See the [complete per-attempt benchmark](reports/showcase_evaluation.json).

In a separate coastal comparison, the boat moved at **0.10 m/s** under **0.20 N** of lateral wind force. The **2 cm** swell run delivered in **6.42 s**, with **0.060 m/s** first contact and **1.01 s** of continuous settling. At **4 cm**, the case released but a later impact invalidated the attempt. These two cases show a specific limit of the learned behavior.

## Train, verify, and render

Use Python 3.10 or 3.11 and install `requirements.txt` in a virtual environment. With Node dependencies installed, run:

```sh
python -m unittest discover -s tests
node --test tests/browser_clock.test.mjs
node tests/coastal_policy.mjs
node tests/coastal_policy.mjs .04 fail
```

The tests cover delivery rules, environment behavior, browser timing, and Python-versus-WASM agreement on the two coastal outcomes. To reproduce the local CPU training run and export a validated checkpoint:

```sh
python train.py --steps 300000 --small-residuals --seed 78 --save models/showcase_final --checkpoint-dir runs/showcase
python evaluate_showcase.py --final models/showcase_final.zip --output runs/evaluation.json
python export_model.py --model runs/showcase/best.zip
```

The training reward favors stable delivery and penalizes swing, large corrections, hard contact and failure. Training varies wind and deck speed. The validation callback prioritizes stable deliveries and then considers contact speed, swing and time. The selected PyTorch checkpoint ships in [models/showcase_selected.zip](models/showcase_selected.zip). The web app reads [web/public/policy.onnx](web/public/policy.onnx). Earlier experiment reports are in [reports/](reports/).

To render the story from simulation, install `requirements-video.txt` and run `python -m video.story_cut`. The film includes synthesized effects, so you can add a separate voice track. The [voiceover file](media/voiceover-script.md) lists the exact recording windows.

## Research background

- [Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201) explores learned corrections applied over an existing controller.
- [RoVerFly](https://arxiv.org/abs/2509.11149) studies learning-based control for suspended quadrotor payloads.
- [Lander.AI](https://arxiv.org/abs/2403.06572) studies drone landing on moving platforms.

SkyCrane combines these ideas in an independently implemented case-delivery experiment.
