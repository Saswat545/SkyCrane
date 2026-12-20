"""Linear traveling wave and a reduced, phase-coupled deck response."""
from math import atan, cos, pi, sin, sqrt

WAVE_NUMBER = 2 * pi / 4.4
WAVE_FREQUENCY = sqrt(9.81 * WAVE_NUMBER)


def deck_motion(x, time, speed, amplitude):
    phase = WAVE_NUMBER * x - WAVE_FREQUENCY * time
    rate = WAVE_NUMBER * speed - WAVE_FREQUENCY
    slope = .55 * amplitude * WAVE_NUMBER * cos(phase)
    return (
        .25 + .65 * amplitude * sin(phase),
        .65 * amplitude * cos(phase) * rate,
        -atan(slope),
        .55 * amplitude * WAVE_NUMBER * sin(phase) * rate / (1 + slope * slope),
    )
