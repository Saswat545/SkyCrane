// Keep enough elapsed time for inference to catch up, but discard long
// background-tab pauses rather than running an unbounded backlog.
export class SimulationClock {
  constructor() { this.reset(); }
  reset() { this.elapsed = 0; }
  add(seconds) { this.elapsed = Math.min(.1, this.elapsed + Math.max(0, seconds)); }
  takeStep() {
    if (this.elapsed + 1e-9 < .02) return false;
    this.elapsed = Math.max(0, this.elapsed - .02);
    return true;
  }
}
