export const waveNumber = 2 * Math.PI / 4.4;
export const waveFrequency = Math.sqrt(9.81 * waveNumber);

export function deckMotion(x, time, speed, amplitude) {
  const phase = waveNumber * x - waveFrequency * time;
  const rate = waveNumber * speed - waveFrequency;
  const slope = .55 * amplitude * waveNumber * Math.cos(phase);
  return {
    height: .25 + .65 * amplitude * Math.sin(phase),
    verticalSpeed: .65 * amplitude * Math.cos(phase) * rate,
    pitch: -Math.atan(slope),
    pitchRate: .55 * amplitude * waveNumber * Math.sin(phase) * rate / (1 + slope * slope),
  };
}
