"""Record full MuJoCo attempts and results as a portfolio video."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from stable_baselines3 import PPO
import torch

from skycrane.env import SkyCraneEnv
from video.maritime import dress_scene, render_model


SIZE = (1280, 720)
VIEW = (832, 472)
FPS = 24
BACKGROUND = '#0b151a'
TEXT = '#edf5f3'
MUTED = '#a4bdc0'
MINT = '#78e5c3'
ORANGE = '#ffad83'


@lru_cache
def font(size, bold=False):
    name = 'segoeuib.ttf' if bold else 'segoeui.ttf'
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', size)


def label(draw, xy, message, size, color=TEXT, bold=False):
    draw.text(xy, message, font=font(size, bold), fill=color, anchor='lt')


def card(writer, section, title, lines, seconds):
    image = Image.new('RGB', SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 18, 719), fill=MINT)
    label(draw, (72, 72), f'SKYCRANE  /  {section}', 23, MINT, True)
    label(draw, (72, 188), title, 56, bold=True)
    for index, line in enumerate(lines):
        label(draw, (76, 320 + 52 * index), line, 26, MUTED)
    label(draw, (76, 641), 'RESCUE SUPPLY DELIVERY  /  MUJOCO SIMULATION', 18, MINT)
    pixels = image.tobytes()
    for _ in range(round(seconds * FPS)):
        writer.send(pixels)


def overlay(base, view, env, time, max_swing, outcome, contact_seen):
    image = base.copy()
    draw = ImageDraw.Draw(image)
    if view is not None:
        image.paste(Image.fromarray(view), (32, 110))
    status = outcome or ('PACKAGE RELEASED' if env.released else 'APPROACHING DECK')
    impact = f'{env.impact_speed:.3f} m/s' if env.impact_speed is not None else 'Awaiting contact'
    metrics = [('TIME', f'{time:05.2f} s'), ('FIRST CONTACT', impact),
               ('MAX PAYLOAD SWING', f'{max_swing:.1f}°'),
               ('STABLE CONTACT', f'{env.judge.contact_time:.2f} / 1.00 s')]
    for index, (name, value) in enumerate(metrics):
        y = 200 + 88 * index
        label(draw, (914, y), name, 17, MUTED)
        label(draw, (914, y + 25), value, 29, bold=True)
    label(draw, (914, 135), 'LIVE TELEMETRY', 17, MINT, True)
    color = ORANGE if outcome and not env.judge.success else MINT
    label(draw, (32, 608), status, 29, color, True)
    if env.judge.success:
        explanation = 'The released package stayed on the deck for one second.'
    elif outcome and env.judge.hard_impact:
        if env.impact_speed is not None and env.impact_speed <= env.judge.max_impact:
            explanation = 'A later deck contact exceeded the 0.40 m/s impact limit.'
        else:
            explanation = 'First deck contact exceeded the 0.40 m/s impact limit.'
    elif outcome and env.released:
        explanation = 'The package released but did not settle on the deck.'
    elif outcome:
        explanation = 'The package did not complete a stable delivery.'
    elif env.released and contact_seen and not env.judge.was_contact:
        explanation = 'Deck contact lost. The settling timer has reset.'
    else:
        explanation = 'Deliver gently, release, then stay on deck for one second.'
    label(draw, (32, 650), explanation, 19, MUTED)
    return image.tobytes()


def record(writer, name, index, scenario, policy):
    seed, speed, wind = scenario
    env = SkyCraneEnv(platform_speed=speed, wind=wind, model=render_model(*VIEW))
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 5.1, 133, -20
    base = Image.new('RGB', SIZE, BACKGROUND)
    draw = ImageDraw.Draw(base)
    label(draw, (32, 18), f'SKYCRANE  /  ATTEMPT {index:02d}', 18, MINT, True)
    label(draw, (32, 50), name, 34, bold=True)
    label(draw, (755, 58), f'Seed {seed}    Deck {speed:+.2f} m/s    Wind {wind:+.2f} N', 20, MUTED)
    draw.rounded_rectangle((884, 110, 1248, 582), 12, fill='#15272d')
    observation, _ = env.reset(seed=seed)
    frame = 0
    swing = 0
    contact_seen = False
    try:
        with mujoco.Renderer(env.model, width=VIEW[0], height=VIEW[1]) as renderer:
            def render(time, outcome=None):
                deck_x = float(env.data.mocap_pos[0, 0])
                camera.lookat[:] = (deck_x, 0, 1.15)
                renderer.update_scene(env.data, camera=camera)
                dress_scene(renderer.scene, env, deck_x)
                return overlay(base, renderer.render(), env, time, swing, outcome, contact_seen)

            writer.send(render(0))
            frame += 1
            while True:
                observation, _, terminated, truncated, info = env.step(policy(observation))
                swing = max(swing, math.degrees(np.linalg.norm(env.data.qpos[7:9])))
                contact_seen = contact_seen or env.judge.was_contact
                time = float(env.data.time)
                if time + 1e-7 >= frame / FPS:
                    writer.send(render(time))
                    frame += 1
                if terminated or truncated:
                    break
            outcome = ('DELIVERY COMPLETE' if info['success'] else
                       'DELIVERY FAILED  /  TIME LIMIT' if truncated else 'DELIVERY FAILED')
            pixels = render(time, outcome)
            for _ in range(3 * FPS):
                writer.send(pixels)
            print(f'{index:02d} {name}: {outcome} at {time:.2f} s', flush=True)
    finally:
        env.close()


def load_policy(path):
    model = PPO.load(path, device='cpu')
    return lambda obs: model.predict(obs, deterministic=True)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=('preview', 'history', 'results'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--final', type=Path)
    parser.add_argument('--intermediate', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.part == 'results' and not (args.model and args.final and args.report):
        parser.error('results requires --model, --final and --report')
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(args.output), SIZE, fps=FPS,
                                        codec='libx264', pix_fmt_out='yuv420p',
                                        output_params=['-preset', 'veryfast', '-crf', '20',
                                                       '-movflags', '+faststart'])
    writer.send(None)
    try:
        if args.part == 'preview':
            record(writer, 'Baseline controller', 1, (101, .1, .3),
                   lambda _: np.zeros(3, dtype=np.float32))
        elif args.part == 'history':
            card(writer, 'TRAINING FILM', 'Can it stay on the deck?', [
                'A drone lowers a rescue package onto a moving platform.',
                'A conventional controller flies the drone. PPO learns the corrections.',
                'Each attempt is a full simulation rollout. Replay speeds are 1×.',
            ], 9)
            card(writer, '01  /  EARLY TRAINING', 'Releasing is only half the job', [
                'The package must touch gently, release, and stay on deck for one second.',
                'These selected attempts show how early policies passed and failed.',
            ], 8)
            early = load_policy('models/gentle_candidate.zip')
            revised = load_policy('models/gentle_v2.zip')
            clips = [
                ('First reward experiment', (101, .0, -.3), early),
                ('First reward experiment', (201, -.1, .5), early),
                ('First experiment, successful attempt', (202, -.1, -.5), early),
                ('Second reward experiment', (102, .0, .0), revised),
                ('Second reward experiment', (201, .25, .5), revised),
                ('Second experiment, successful attempt', (101, .0, .3), revised),
            ]
            for index, (name, scenario, policy) in enumerate(clips, 1):
                record(writer, name, index, scenario, policy)
        else:
            report = json.loads(args.report.read_text(encoding='utf-8'))
            checkpoint = report['selected_step']
            card(writer, '02  /  LONGER TRAINING', 'Smaller corrections', [
                f"PPO trained for {report['total_steps']:,} steps on wind and moving deck conditions.",
                f'The checkpoint at {checkpoint:,} steps scored highest on nine validation scenarios.',
                'Next are matched runs on separate test scenarios with the same seed and conditions.',
            ], 9)
            selected = load_policy(args.model)
            baseline = lambda _: np.zeros(3, dtype=np.float32)
            for index, scenario in enumerate([(511, .2, -.3), (624, .25, -.5), (625, -.1, .5)]):
                record(writer, 'Baseline controller', 7 + index * 2, scenario, baseline)
                name = 'Selected PPO checkpoint' if checkpoint else 'Initial policy selected by validation'
                record(writer, name, 8 + index * 2, scenario, selected)
            for chapter, key, path in (('FINAL CHECKPOINT', 'final', args.final),
                                        ('DURING TRAINING', 'intermediate', args.intermediate)):
                if path is None:
                    continue
                failure = next((e for suite in ('standard', 'stress')
                                for e in report[suite][key]['episodes'] if not e['success']), None)
                if failure is None:
                    continue
                steps = report['total_steps' if key == 'final' else 'intermediate_step']
                card(writer, chapter, 'More steps can still lead to a miss', [
                    f'This policy had trained for {steps:,} steps when it was saved.',
                    'This is its first failed attempt in the test results.',
                ], 6)
                record(writer, f'PPO at {steps:,} training steps', 13,
                       (failure['seed'], failure['speed'], failure['wind']), load_policy(path))
                break
            lines = []
            for suite in ('standard', 'stress'):
                comparison = report[suite]
                results = []
                for name in ('baseline', 'selected'):
                    result = comparison[name]
                    results.append(f"{result['successes']}/{result['attempts']}")
                lines.append(f'{suite.title()} deliveries   •   Baseline {results[0]}   •   Selected PPO {results[1]}')
            standard = report['standard']
            baseline_impact = standard['baseline']['mean_impact_m_s']
            selected_impact = standard['selected']['mean_impact_m_s']
            if selected_impact is not None:
                lines.append(f'Mean standard contact speed   •   Baseline {baseline_impact:.3f} m/s   •   PPO {selected_impact:.3f} m/s')
            lines.append('Success requires one second of stable contact after release.')
            card(writer, '03  /  EVALUATION', 'What the test runs showed', lines, 11)
    finally:
        writer.close()


if __name__ == '__main__':
    main()
