# SkyCrane launch video facts

| On-screen text | Source |
| --- | --- |
| SkyCrane | README.md:1 |
| Delivery to a moving rescue platform | README.md:3, excerpt |
| SIMULATION ONLY | web/index.html:7, excerpt |
| Wind strength, 0.20 N, Platform speed, 0.10 m/s | web/index.html:6, demo labels and default conditions |
| Approaching platform, Package released, Delivery complete | web/main.js:35–36, actual rollout events rendered with the same status labels |
| IMPACT SPEED, MAX SWING | web/index.html:6 |
| 0.11 m/s, 3.0° | Recorded impact and maximum swing from `video/render_launch.py`, with the trial checkpoint described at README.md:9 and the default conditions at web/index.html:6 |
| npm install, npm run dev | README.md:16–17, copied verbatim. package.json defines the dev entry point. |

The stage is a live render of a deterministic MuJoCo run using the browser demo's trial PPO policy. Its graphics and camera are composed for the trailer. The Git repository has no configured remote, so the end card uses the README's local launch commands.

Re-render from the project root with `python -m video.render_launch` in the project environment with Pillow and imageio-ffmpeg installed.
