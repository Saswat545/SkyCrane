"""Render the narration-ready SkyCrane story at 30 fps with sound effects."""
from pathlib import Path
import subprocess
import wave

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch

from record_attempts import load_policy
from video.coastal_cut import GREEN, MUTED, ORANGE, PALE, SEA, run, sample_state, smooth, surface_flow, text
from video.maritime import dress_scene, render_model

SIZE = (1280, 720)
VIEW = (1280, 556)
FPS = 30
DURATION = 70
RATE = 48000
RAIN = np.random.default_rng(41).uniform(size=(87, 3))


def framing(t, duration):
    if t < 6:
        p = smooth(t / 6)
        return 2.10 + .225 * t, (155 - 30*p, 3.8 + .5*p, -28 + 8*p, .76), 'harbor'
    if t < 14:
        p = smooth((t - 6) / 8)
        return .40 * (t - 6), (109 + 17*p, 7.5 - 1.0*p, -12 - 6*p, 1.15), 'harbor'
    if t < 22:
        p = smooth((t - 14) / 8)
        return .44 * (t - 14), (126 + 38*p, 6.0 - .75*p, -18 - 6*p, 1.1), 'harbor'
    if t < 34:
        p = smooth((t - 22) / 12)
        return min(1.2 + .45 * (t - 22), duration), (170 + 22*p, 4.8 - 1.1*p, -24 - 7*p, .95-.22*p), 'harbor'
    if t < 44:
        p = smooth((t - 35) / 7)
        return min(t - 34, duration), (127 + 34*p, 5.65 - .9*p, -17 - 12*p, 1.2 - .42*p), 'harbor'
    if t < 55:
        p = smooth((t - 44) / 10)
        return duration, (161 + 30*p, 4.7 + .7*p, -29 + 6*p, .78), 'harbor'
    if t < 64:
        p = smooth((t - 55) / 9)
        return .7 + .95*(t - 55), (100 + 43*p, 6.8 - 2.05*p, -15 - 12*p, 1.1 - .22*p), 'offshore'
    p = smooth((t - 64) / 6)
    return 9.25 + 1.3*(t - 64), (143 + 18*p, 4.75 + 2.0*p, -27 + 8*p, .88 + .20*p), 'offshore'


def weather(view, t):
    """Apply a subdued offshore color grade and wind-slanted rain."""
    view = Image.blend(view, Image.new('RGB', VIEW, '#35444d'), .26)
    rain = ImageDraw.Draw(view, 'RGBA')
    for origin, height, speed in RAIN:
        x = ((origin + t * (.05 + .04*speed)) % 1) * VIEW[0]
        y = ((height + t * (.43 + .27*speed)) % 1) * VIEW[1]
        rain.line((x, y, x + 7 + speed*9, y + 13 + 21*speed), fill=(207, 227, 229, 25 + round(22*speed)))
    return view


def chart(draw, t):
    x, edge = 754, 1230
    draw.rounded_rectangle((x, 107, edge, 497), radius=20, fill='#102b31')
    text(draw, (x+24, 130), 'FIXED-HEIGHT DECK TESTS', 20, MUTED, True)
    text(draw, (x+24, 172), '60 / 60  each', 48, GREEN, True)
    text(draw, (x+24, 252), 'Mean contact speed · standard set', 21, PALE)
    items = [('Baseline', .083, MUTED), ('SkyCrane PPO', .058, GREEN)]
    for i, (name, value, color) in enumerate(items):
        y = 292 + 63*i
        text(draw, (x+24, y), name, 20, PALE)
        text(draw, (x+327, y), f'{value:.3f} m/s', 20, color, True)
        draw.rounded_rectangle((x+24, y+27, edge-24, y+34), radius=3, fill='#3c585b')
        width = round((edge - x - 48) * value/.10 * smooth((t-44.3-i*.26)/.84))
        if width:
            draw.rounded_rectangle((x+24, y+27, x+24+width, y+34), radius=3, fill=color)
    text(draw, (x+24, 444), 'Max swing: 3.76° baseline → 4.75° PPO', 19, MUTED)


def overlays(image, t, sample, offshore):
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1280, 64), fill=SEA)
    draw.rectangle((0, 620, 1280, 720), fill=SEA)
    text(draw, (36, 14), 'SKYCRANE', 32, bold=True)
    weather_label = 'OFFSHORE · RAIN VISUALIZATION' if offshore else 'COASTAL RESCUE SIMULATION'
    text(draw, (860, 23), weather_label, 17, MUTED, True)

    if t < 6:
        label, detail = 'One case. A moving boat.', 'A rescue supply handoff'
    elif t < 14:
        label, detail = 'When the crew can’t dock', 'Supplies still need to reach the boat.'
    elif t < 22:
        label, detail = 'Lower the case by cable', 'The drone stays above the deck.'
    elif t < 26:
        label, detail = 'MuJoCo simulates the handoff', 'A baseline controller tracks the boat.'
    elif t < 30:
        label, detail = 'PPO learns force corrections', 'Reward favors gentle, stable deliveries.'
    elif t < 34:
        label, detail = 'One second of steady contact', 'The timer resets if the case loses deck contact.'
    elif t < 44:
        label = 'Delivery complete' if sample.success else 'Released · settling' if sample.released else 'Full light-swell delivery'
        detail = '2 cm swell · 0.20 N wind · 0.10 m/s boat'
    elif t < 55:
        label, detail = '300,032 training steps', 'Selected checkpoint at 266,240 steps'
        chart(draw, t)
    elif t < 64:
        label = ('Later impact invalidates delivery' if sample.hard else
                 'Case released · contact breaks' if sample.released else 'Double the swell')
        detail = '4 cm swell · same wind and boat speed'
    else:
        label, detail = 'Try both conditions', 'github.com/Saswat545/SkyCrane'
    color = ORANGE if offshore and sample.hard and t < 64 else GREEN if 34 <= t < 44 and sample.success else PALE
    text(draw, (36, 633), label, 33, color, True)
    text(draw, (37, 683), detail, 20, MUTED)
    if 22 <= t < 44 or 55 <= t < 64:
        text(draw, (879, 637), f'T + {sample.time:05.2f} s', 19, PALE, True)
        if sample.impact is not None:
            text(draw, (1040, 637), f'Contact {sample.impact:.3f} m/s', 17, MUTED)
        draw.rounded_rectangle((879, 666, 1235, 675), radius=4, fill='#40595a')
        width = round(356 * min(1, sample.settled))
        if width:
            draw.rounded_rectangle((879, 666, 879+width, 675), radius=4, fill=GREEN)
        text(draw, (879, 689), f'Stable on deck  {sample.settled:.2f} / 1.00 s', 16, MUTED)


def make_sound(path, release, settle, hard_impact):
    rng = np.random.default_rng(20)
    time = np.arange(RATE * DURATION) / RATE
    fft = np.fft.rfft(rng.normal(size=len(time)))
    hz = np.fft.rfftfreq(len(time), 1 / RATE)
    surf = np.fft.irfft(fft * np.exp(-hz/620) * (1-np.exp(-hz/50)))
    rain = np.fft.irfft(fft * np.exp(-hz/4300) * (1-np.exp(-hz/900)))
    offshore = np.clip((time - 54.4) * 2, 0, 1)
    rotor_phase = 2*np.pi*np.cumsum(89+5*np.sin(time*1.1))/RATE
    mix = surf*(.13 + .035*np.sin(time*1.5)) + rain*.040*offshore
    mix += (.028*np.sin(rotor_phase) + .018*np.sin(2*rotor_phase))*(.75 + .25*np.cos(time*.46))

    def cue(at, hz, strength, impact=False):
        length = .45
        start = round(at*RATE)
        tau = np.arange(round(length*RATE))/RATE
        signal = np.sin(2*np.pi*hz*tau)
        if impact:
            signal += rng.normal(0,.5,len(tau)) * np.exp(-tau/.045)
        mix[start:start+len(tau)] += strength * np.minimum(1,tau/.01) * np.exp(-tau/.11) * signal

    cue(34+release, 350, .16, True)
    for i, hz in enumerate((523, 659, 784)):
        cue(34+settle+i*.13, hz, .095)
    cue(55+(hard_impact-.7)/.95, 130, .25, True)
    edge = np.minimum(1,time/.3) * np.minimum(1,(DURATION-time)/.8)
    pcm = (np.clip(mix*edge,-1,1)*32767).astype('<i2')
    with wave.open(str(path), 'wb') as sound:
        sound.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        sound.writeframes(pcm.tobytes())


def main():
    torch.set_num_threads(1)
    work = Path('runs/film/story')
    work.mkdir(parents=True, exist_ok=True)
    model = render_model(*VIEW)
    policy = load_policy('models/showcase_selected.zip')
    light, success = run(model, policy, .02)
    hard, failure = run(model, policy, .04)
    assert success[-1].success and failure[-1].hard and not failure[-1].success
    make_sound(work/'sound.wav', next(s.time for s in success if s.released), success[-1].time,
               next(s.time for s in failure if s.hard))
    writer = imageio_ffmpeg.write_frames(str(work/'picture.mp4'), SIZE, fps=FPS, pix_fmt_out='yuv420p',
                                        codec='libx264', output_params=['-preset','veryfast','-crf','20'])
    writer.send(None)
    try:
        camera = mujoco.MjvCamera()
        with mujoco.Renderer(model, width=VIEW[0], height=VIEW[1]) as renderer:
            flow = surface_flow(model, renderer)
            for frame in range(DURATION*FPS):
                t = frame/FPS
                sim_time, view, scenery = framing(t, success[-1].time)
                offshore = scenery == 'offshore'
                env, samples = (hard, failure) if offshore else (light, success)
                sample = sample_state(env, samples, sim_time)
                deck_x = float(env.data.mocap_pos[0, 0])
                camera.azimuth, camera.distance, camera.elevation, height = view
                camera.lookat[:] = (deck_x, .0, height)
                if 44 <= t < 55:
                    camera.lookat[1] += .9 * smooth((t-44)/.8)
                renderer.update_scene(env.data, camera=camera)
                dress_scene(renderer.scene, env, deck_x, scenery)
                flow(env.data.time + max(0, t-44)*.35 if 44 <= t < 55 else env.data.time)
                viewport = Image.fromarray(renderer.render())
                if offshore:
                    viewport = weather(viewport, t)
                image = Image.new('RGB', SIZE, SEA)
                image.paste(viewport, (0, 64))
                overlays(image, t, sample, offshore)
                if abs(t-55) < .25:
                    image = Image.blend(image, Image.new('RGB', SIZE, SEA), 1-smooth(abs(t-55)/.25))
                writer.send(image.tobytes())
                if frame and frame % (FPS*14) == 0:
                    print(f'Rendered {t:.0f} of {DURATION} seconds', flush=True)
    finally:
        writer.close()
        light.close()
        hard.close()
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-y','-i',str(work/'picture.mp4'),
                    '-i',str(work/'sound.wav'),'-c:v','copy','-c:a','aac','-b:a','160k',
                    '-movflags','+faststart','media/SkyCrane-story.mp4'], check=True)


if __name__ == '__main__':
    main()
