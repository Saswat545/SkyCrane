import test from 'node:test';
import assert from 'node:assert/strict';
import {SimulationClock} from '../web/clock.mjs';

test('elapsed time accumulates while inference is busy and can catch up', () => {
  const clock = new SimulationClock();
  clock.add(.015);
  assert.equal(clock.takeStep(), false);
  clock.add(.045);
  assert.equal(clock.takeStep(), true);
  assert.equal(clock.takeStep(), true);
  assert.equal(clock.takeStep(), true);
  assert.equal(clock.takeStep(), false);
});

test('large pauses cannot create an unbounded backlog', () => {
  const clock = new SimulationClock();
  clock.add(10);
  let steps = 0;
  while (clock.takeStep()) steps++;
  assert.equal(steps, 5);
  clock.add(.02);
  clock.reset();
  assert.equal(clock.takeStep(), false);
});
