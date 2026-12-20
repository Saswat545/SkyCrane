"""Edit two deterministic runs into a short coastal delivery film with sound."""
from dataclasses import dataclass
from pathlib import Path
import math
import subprocess
import wave

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

from record_attempts import font, load_policy
from skycrane.env import SkyCraneEnv
from video.maritime import dress_scene, render_model
from skycrane.waves import WAVE_FREQUENCY, WAVE_NUMBER

SIZE = (1280, 720)
VIEW = (SIZE[0], 504)
FPS = 30
DURATION = 41
RATE = 48000
PALE = '#f1efdf'
MUTED = '#b6cbca'
SEA = '#102b31'
GREEN = '#a3ebc7'
ORANGE = '#ffc19c'


@dataclass
class Sample:
    time: float
    qpos: np.ndarray
    deck: np.ndarray
    attitude: np.ndarray
    released: bool
    impact: float | None
    settled: float
    hard: bool
    success: bool


def capture(env):
    return Sample(float(env.data.time), env.data.qpos.copy(), env.data.mocap_pos.copy(),
                  env.data.mocap_quat.copy(), env.released, env.impact_speed,
                  env.judge.contact_time, env.judge.hard_impact, env.judge.success)


def run(model, policy, swell):
    env = SkyCraneEnv(platform_speed=.10, wind=.20, swell=swell, model=model)
    env.reset(seed=1)
    env.data.qpos[:2] = 0
    env.data.qpos[9:11] = 0  # Browser starts the vehicle and case centered.
    mujoco.mj_forward(model, env.data)
    observation = env._obs()
    samples = [capture(env)]
    for _ in range(env.max_steps):
        observation, _, terminated, truncated, _ = env.step(policy(observation))
        samples.append(capture(env))
        if terminated or truncated:
            break
    return env, samples


def smooth(x):
    x = np.clip(x, 0, 1)
    return float(x * x * (3 - 2 * x))


def sample_state(env, samples, time):
    interval = .02
    index = min(int((time + 1e-9) / interval), len(samples) - 1)
    a, b = samples[index], samples[min(index + 1, len(samples) - 1)]
    mix = float(np.clip((time - a.time) / interval, 0, 1))
    env.data.qpos[:] = a.qpos + mix * (b.qpos - a.qpos)
    mujoco.mj_normalizeQuat(env.model, env.data.qpos)
    env.data.mocap_pos[:] = a.deck + mix * (b.deck - a.deck)
    env.data.mocap_quat[:] = a.attitude + mix * (b.attitude - a.attitude)
    env.data.mocap_quat[0] /= np.linalg.norm(env.data.mocap_quat[0])
    env.data.time = min(time, samples[-1].time)
    env.data.eq_active[env.link] = not a.released
    mujoco.mj_forward(env.model, env.data)
    return a


def shot(t, delivered_at):
    """Replay time and framing. The successful run plays continuously at 1×."""
    if t < 4:
        return 'hard', t * .65, (126 - 15 * smooth(t / 4), 5.9, -16, 1.22)
    if t < 11:
        progress = smooth((t - 4) / 2.4)
        return 'hard', 2.6 + (t - 4) * .83, (111 + 26 * progress, 5.9 - 2 * progress,
                                              -16 - 9 * progress, 1.22 - .53 * progress)
    if t < 14.5:
        progress = smooth((t - 11) / 3.5)
        return 'hard', 8.41 + (t - 11) * 3.32, (137 + 18 * progress, 3.9 + progress,
                                               -25 - 2 * progress, .69 + .2 * progress)
    if t < 17:
        refine = smooth((t - 14.5) / 2.5)
        return 'light', 0, (151 - 25 * refine, 6.3 - .7 * refine, -13 - 4 * refine, 1.2)
    if t < 24.5:
        progress = smooth((t - 18) / 4.5)
        return 'light', min(t - 17, delivered_at), (126 + 30 * progress, 5.6 - 1.5 * progress,
                                                     -17 - 12 * progress, 1.2 - .47 * progress)
    if t < 32:
        progress = smooth((t - 24.5) / 7.5)
        return 'light', min(3.68 + (t - 24.5) * .39, delivered_at), (204 - 33 * progress,
                  3.25 + .28 * progress, -29 + 8 * progress, .50 + .14 * progress)
    progress = smooth((t - 32) / 8)
    return 'light', delivered_at, (171 + 25 * progress, 3.53 + 2.5 * progress, -21 - 4 * progress, .64 + .49 * progress)


def text(draw, xy, content, size, fill=PALE, bold=False):
    draw.text(xy, content, font=font(size, bold), fill=fill, anchor='lt')


def lower_third(image, t, sample, swell):
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, SIZE[0], 81), fill=SEA)
    text(draw, (42, 21), 'SKYCRANE', 37, bold=True)
    text(draw, (800, 28), f'{swell * 100:.0f} cm swell   /   0.20 N wind   /   0.10 m/s deck', 22, MUTED)
    draw.rectangle((0, 586, SIZE[0], SIZE[1]), fill=SEA)

    if t < 4:
        title, note = 'The deck keeps moving.', 'A rescue case must stay aboard for one full second.'
    elif t < 11:
        title = 'First contact' if not sample.released else 'The case releases, then loses contact.'
        note = 'The timer resets whenever the case leaves the deck.'
    elif t < 14.5:
        title, note = 'Later impact ends the attempt.', 'The same policy can fail when the swell increases.'
    elif t < 17:
        title, note = 'Same boat. Same wind. Less swell.', 'The baseline follows the boat. PPO adds force corrections.'
    elif t < 24.5:
        title = ('Stable delivery' if sample.success else
                 'Released. Now keep it on deck.' if sample.released else 'Full delivery attempt')
        note = 'Continuous simulation replay at 1×.'
    elif t < 32:
        title, note = 'Watch the contact timer.', 'Deck replay at 0.39×. The case must settle after release.'
    else:
        title, note = 'Stable delivery in 6.42 s.', 'Try both conditions in the browser demo.'
    color = GREEN if sample.success else ORANGE if sample.hard else PALE
    text(draw, (42, 612), title, 35, color, True)
    text(draw, (42, 668), note, 20, MUTED)

    x = 910
    text(draw, (x, 608), f'T + {sample.time:05.2f} s', 22, PALE, True)
    if sample.impact is not None:
        text(draw, (1070, 608), 'FIRST CONTACT', 13, MUTED)
        text(draw, (1070, 625), f'{sample.impact:.3f} m/s', 17, MUTED)
    draw.rounded_rectangle((x, 650, 1235, 661), radius=5, fill='#40595a')
    width = round(325 * min(1, sample.settled))
    if width:
        draw.rounded_rectangle((x, 650, x + width, 661), radius=5, fill=GREEN)
    text(draw, (x, 677), f'Stable contact  {sample.settled:.2f} / 1.00 s', 19, MUTED)


def audio(path, success, failed):
    rng = np.random.default_rng(12)
    seconds = np.arange(DURATION * RATE) / RATE
    noise = rng.normal(0, 1, len(seconds))
    spectrum = np.fft.rfft(noise)
    hz = np.fft.rfftfreq(len(seconds), 1 / RATE)
    coast = np.fft.irfft(spectrum * np.exp(-hz / 510) * (1 - np.exp(-hz / 45)))
    rotor_air = np.fft.irfft(spectrum * np.exp(-hz / 2800) * (1 - np.exp(-hz / 160)))
    wash = coast * (.17 + .08 * np.sin(1.25 * seconds) + .035 * np.sin(4.1 * seconds))
    blade_frequency = 91 + 7 * np.sin(1.8 * seconds)
    blade_phase = 2 * np.pi * np.cumsum(blade_frequency) / RATE
    rotor = (.029 * np.sin(blade_phase) + .022 * np.sin(2 * blade_phase)
             + .016 * np.sin(3 * blade_phase) + .022 * rotor_air)
    rotor *= .68 + .28 * np.sin(.61 * seconds + .6)
    mix = wash + rotor

    def cue(at, frequency, length, volume, strike=False):
        start = round(at * RATE)
        t = np.arange(round(length * RATE)) / RATE
        attack = np.minimum(1, t / .012)
        tone = np.sin(2 * np.pi * frequency * t)
        if strike:
            tone += rng.normal(0, .68, len(t)) * np.exp(-t / .04)
        signal = volume * attack * np.exp(-t / (.24 * length)) * tone
        mix[start:start + len(signal)] += signal

    first_release = next(s.time for s in failed if s.released)
    hard = next(s.time for s in failed if s.hard)
    release = next(s.time for s in success if s.released)
    cue(4 + (first_release - 2.6) / .83, 346, .31, .17, strike=True)
    cue(4 + (hard - 2.6) / .83, 125, .51, .29, strike=True)
    cue(17 + release, 386, .24, .16, strike=True)
    for offset, frequency in enumerate((523, 659, 784)):
        cue(17 + success[-1].time + offset*.12, frequency, .6, .115)
    cue(24.5 + (release - 3.68) / .39, 346, .32, .13, strike=True)
    envelope = np.minimum(1, seconds / .45) * np.minimum(1, (DURATION - seconds) / 1.4)
    pcm = (np.clip(mix * envelope, -.95, .95) * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as sound:
        sound.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        sound.writeframes(pcm.tobytes())


def surface_flow(model, renderer):
    texture = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, 'sea')
    start = model.tex_adr[texture]
    height, width, channels = (model.tex_height[texture], model.tex_width[texture],
                               model.tex_nchannel[texture])
    pixels = model.tex_data[start:start + width * height * channels].reshape(height, width, channels)
    base = pixels.copy()
    wave_speed = WAVE_FREQUENCY / WAVE_NUMBER
    pixels_per_metre = width * 126 / (2 * 288)

    def advance(time):
        displacement = round(time * wave_speed * pixels_per_metre)
        pixels[:] = np.roll(base, displacement, axis=1)
        # The underlying MuJoCo context owns the texture used by this renderer.
        mujoco.mjr_uploadTexture(model, renderer._mjr_context, texture)

    return advance


def main():
    torch.set_num_threads(1)
    output = Path('media/SkyCrane-coastal-delivery.mp4')
    output.parent.mkdir(exist_ok=True)
    work = Path('runs/film/coastal-cut')
    work.mkdir(parents=True, exist_ok=True)
    model = render_model(*VIEW)
    policy = load_policy('models/showcase_selected.zip')
    hard, failed = run(model, policy, .04)
    light, success = run(model, policy, .02)
    assert failed[-1].hard and not failed[-1].success
    assert success[-1].success and math.isclose(success[-1].time, 6.42, abs_tol=.02)
    print(f'Light swell delivery: {success[-1].time:.2f}s, {success[-1].impact:.3f} m/s. Higher swell failed.')
    audio(work / 'sound.wav', success, failed)
    writer = imageio_ffmpeg.write_frames(str(work / 'picture.mp4'), SIZE, fps=FPS, codec='libx264',
                                        pix_fmt_out='yuv420p', output_params=['-preset', 'veryfast', '-crf', '19'])
    writer.send(None)
    try:
        camera = mujoco.MjvCamera()
        with mujoco.Renderer(model, width=VIEW[0], height=VIEW[1]) as renderer:
            flow = surface_flow(model, renderer)
            for frame in range(FPS * DURATION):
                t = frame / FPS
                case, time, view = shot(t, success[-1].time)
                env, samples = (hard, failed) if case == 'hard' else (light, success)
                sample = sample_state(env, samples, time)
                camera.azimuth, camera.distance, camera.elevation, height = view
                deck_x = float(env.data.mocap_pos[0, 0])
                camera.lookat[:] = (deck_x, 0, height)
                renderer.update_scene(env.data, camera=camera)
                dress_scene(renderer.scene, env, deck_x)
                flow(env.data.time)
                image = Image.new('RGB', SIZE, SEA)
                image.paste(Image.fromarray(renderer.render()), (0, 81))
                lower_third(image, t, sample, env.swell)
                if abs(t - 14.5) < .22:
                    blend = 1 - smooth(abs(t - 14.5) / .22)
                    image = Image.blend(image, Image.new('RGB', SIZE, SEA), blend)
                writer.send(image.tobytes())
    finally:
        writer.close()
        hard.close()
        light.close()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-i', str(work/'picture.mp4'),
                    '-i', str(work/'sound.wav'), '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k',
                    '-movflags', '+faststart', str(output)], check=True)


if __name__ == '__main__':
    main()
