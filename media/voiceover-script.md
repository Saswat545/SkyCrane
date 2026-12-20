# SkyCrane voiceover · 1:10

Record one take per row. Start each take at the marked time, and leave any spare time as a pause. Read **PPO** as “pee-pee-oh” and **MuJoCo** as “moo-JOH-koh.” The video already carries a low sound-effects track for wind, rotors, contact, and the delivery confirmation.

| Time | What’s on screen | Read this aloud |
| --- | --- | --- |
| 0:00–0:06 | Close pass on a swaying case above the rescue boat | You’ve got one shot to lower a first aid kit onto a moving rescue boat. |
| 0:06–0:14 | The boat passes a harbor entrance. The camera reveals the quay and navigation light. | When a boat can’t dock, rescue crews and the people waiting for help may have to wait for supplies. |
| 0:14–0:22 | Pullback reveals the quadrotor, suspension cable, and landing area. | SkyCrane tests another option. A drone lowers the supplies while the boat keeps moving. |
| 0:22–0:34 | Approach, then close views of the release point and settling timer. | We built the physics in MuJoCo. A basic controller flies the drone, and reinforcement learning adds small corrections. Delivery counts after one second of steady contact. |
| 0:34–0:44 | Complete light-swell delivery at normal speed, followed by a short result hold. | Here’s the full run in light swell. Watch the case release and the timer reset before it finally settles. |
| 0:44–0:55 | Animated comparison of the fixed-height deck benchmark on the same boat. | We trained for three hundred thousand steps. Both controllers delivered in all sixty fixed-height deck tests. On the standard set, our model landed more gently, with more swing. |
| 0:55–1:04 | Offshore in rain. The higher-swell replay shows the release and later hit. | Then we doubled the swell. The case released, but a later impact ended the attempt. That’s where the model still struggles. |
| 1:04–1:10 | Wider offshore view and the repository link. | Try both conditions in your browser. The code and results are on GitHub. |

Import `SkyCrane-story.mp4` into your editor and put your voice on a separate track. Keep the effects track, and lower it during speech if it competes with your voice. The harbor and offshore rain are visual settings. The two physics rollouts use the same boat speed and wind force and differ in swell amplitude.
