"""Render the README-based SkyCrane launch video at 1080p, 30 fps."""
import argparse
import math
from pathlib import Path
import subprocess

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from record_attempts import font, load_policy
from skycrane.env import SkyCraneEnv
from video.maritime import dress_scene, render_model

SIZE = (1920, 1080)
VIEW = (1184, 752)
FPS = 30
PAPER = '#f1efe4'
INK = '#153a40'
ACCENT = '#b74929'


def ease(value):
    value = max(0., min(1., value))
    return value * value * (3 - 2 * value)


def words(draw, xy, text, size, color=INK, bold=False):
    for index, line in enumerate(text.splitlines()):
        draw.text((xy[0], xy[1] + round(index * size * 1.17)), line,
                  font=font(size, bold), anchor='lt', fill=color)


def film():
    torch.set_num_threads(1)
    env = SkyCraneEnv(platform_speed=.1, wind=.2, model=render_model(*VIEW))
    policy = load_policy('models/delivery_trial.zip')
    camera = mujoco.MjvCamera()
    camera.elevation = -21
    observation, _ = env.reset(seed=101)
    success = False
    swing = 0.

    with mujoco.Renderer(env.model, width=VIEW[0], height=VIEW[1]) as renderer:
        for frame in range(20 * FPS):
            t = frame / FPS
            while (not success and env.steps < env.max_steps
                   and env.data.time + .02 <= max(0, t - 2.5) + 1e-8):
                observation, _, terminated, truncated, info = env.step(policy(observation))
                swing = max(swing, math.degrees(np.linalg.norm(env.data.qpos[7:9])))
                success = info['success']
                if terminated or truncated:
                    break
            camera.azimuth = 130 + 37 * ease(t / 18)
            camera.distance = 4.85 - .35 * ease((t - 8) / 6)
            camera.lookat[:] = (env.data.mocap_pos[0, 0], 0, 1.18 - .28 * ease((t - 8) / 6))
            renderer.update_scene(env.data, camera=camera)
            dress_scene(renderer.scene, env, float(env.data.mocap_pos[0, 0]))
            simulation = Image.fromarray(renderer.render())

            frame_image = Image.new('RGB', SIZE, PAPER)
            draw = ImageDraw.Draw(frame_image)
            words(draw, (80, 63), 'SkyCrane', 80, bold=True)
            words(draw, (1635, 106), 'SIMULATION ONLY', 23)
            draw.line((80, 173, 1840, 173), fill='#b8c9c2', width=2)

            end = ease((t - 15.75) / .65)
            width = round(VIEW[0] - 264 * end)
            height = round(VIEW[1] - 164 * end)
            y = round(216 + 82 * end)
            frame_image.paste(simulation.resize((width, height), Image.Resampling.BICUBIC), (80, y))
            x = round(1320 - 265 * end)

            if t < 2.5:
                words(draw, (x, 410), 'Delivery to a\nmoving rescue\nplatform', 59, bold=True)
            elif t < 15.75:
                phase = 'Delivery complete' if success else 'Package released' if env.released else 'Approaching\nplatform'
                words(draw, (x, 326), phase, 54, ACCENT if success else INK, True)
                if success or env.released:
                    words(draw, (x, 483), 'IMPACT SPEED', 24)
                    words(draw, (x, 520), f'{env.impact_speed:.2f} m/s', 63, bold=True)
                    words(draw, (x, 662), 'MAX SWING', 24)
                    words(draw, (x, 699), f'{swing:.1f}°', 63, bold=True)
                else:
                    words(draw, (x, 530), 'Wind strength', 29)
                    words(draw, (x + 326, 530), '0.20 N', 29, bold=True)
                    draw.line((x, 590, x + 414, 590), fill='#adc3bf', width=5)
                    draw.ellipse((x + 302, 582, x + 318, 598), fill=ACCENT)
                    words(draw, (x, 653), 'Platform speed', 29)
                    words(draw, (x + 326, 653), '0.10 m/s', 29, bold=True)
                    draw.line((x, 713, x + 414, 713), fill='#adc3bf', width=5)
                    draw.ellipse((x + 199, 705, x + 215, 721), fill=ACCENT)
            else:
                # The terminal enters beside the same shot of the delivered package.
                x = round(x + 60 * (1 - end))
                draw.rounded_rectangle((x, 391, 1840, 735), radius=23, fill=INK)
                try:
                    mono = ImageFont.truetype('consola.ttf', 54)
                except OSError:
                    mono = ImageFont.truetype('DejaVuSansMono.ttf', 54)
                draw.text((x + 50, 478), 'npm install', font=mono, fill=PAPER, anchor='lt')
                draw.text((x + 50, 584), 'npm run dev', font=mono, fill='#a9dfc6', anchor='lt')
            yield frame_image.tobytes()
    env.close()
    if not success:
        raise RuntimeError('The recorded trial did not deliver on the chosen conditions')
    print(f'Recorded a stable delivery at {env.data.time:.2f} s, '
          f'impact {env.impact_speed:.2f} m/s, maximum swing {swing:.1f}°')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('out'))
    out = parser.parse_args().output_dir
    out.mkdir(exist_ok=True)
    writer = imageio_ffmpeg.write_frames(str(out / 'launch.mp4'), SIZE, fps=FPS, macro_block_size=1,
                                        codec='libx264', pix_fmt_out='yuv420p',
                                        output_params=['-preset', 'veryfast', '-crf', '19',
                                                       '-movflags', '+faststart'])
    writer.send(None)
    try:
        for pixels in film():
            writer.send(pixels)
    finally:
        writer.close()
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error', '-y',
        '-ss', '4.6', '-t', '7.5', '-i', str(out / 'launch.mp4'), '-filter_complex',
        'fps=12,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=48[p];'
        '[b][p]paletteuse=dither=bayer:bayer_scale=5', str(out / 'launch.gif'),
    ], check=True)


if __name__ == '__main__':
    main()
