import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import {createSimulation} from '../web/simulation.mjs';

ort.env.wasm.numThreads = 1;
const modelBytes = await readFile('web/public/policy.onnx');
const policy = await ort.InferenceSession.create(modelBytes, {executionProviders: ['wasm']});
const mj = await loadMujoco();
const model = mj.MjModel.from_xml_string(await readFile('skycrane/scene.xml', 'utf8'));
const conditions = {speed: .10, wind: .20, swell: Number(process.argv[2] ?? '.02')};
const expectedSuccess = process.argv[3] !== 'fail';
const sim = createSimulation(mj, model, conditions);
try {
  const initialHeight = sim.data.mocap_pos[2];
  let heightRange = 0;
  let releaseTime = null;
  let result;
  for (let step = 0; step < 1000; step++) {
    const obs = sim.observation();
    const {action} = await policy.run({observation: new ort.Tensor('float32', obs, [1, obs.length])});
    result = sim.tick(action.data);
    heightRange = Math.max(heightRange, Math.abs(sim.data.mocap_pos[2] - initialHeight));
    if (result.released && releaseTime === null) releaseTime = sim.data.time;
    if (result.success) break;
  }
  const time = sim.data.time;
  console.log(JSON.stringify({conditions, result, releaseTime, time, heightRange,
    deckTravel: sim.data.mocap_pos[0], observation: Array.from(sim.observation())}));
  assert.equal(result.success, expectedSuccess);
  assert.ok(result.impactSpeed > 0 && result.impactSpeed <= .4);
  assert.ok(result.released && time > releaseTime);
  if (expectedSuccess) assert.ok(result.contactTime >= 1);
  else assert.ok(result.hardImpact);
  assert.ok(heightRange > .01 && sim.data.mocap_pos[0] > .1);
} finally {
  sim.dispose();
  model.delete();
  await policy.release();
}
