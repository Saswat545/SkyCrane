import fs from 'node:fs';
import load from '@mujoco/mujoco';
import {createSimulation} from '../web/simulation.mjs';
const mj = await load();
const model = mj.MjModel.from_xml_string(fs.readFileSync('skycrane/scene.xml', 'utf8'));
const sim = createSimulation(mj, model, {speed: .1, wind: .2});
let result;
for (let i=0; i<1000; i++) {
  result = sim.tick([0,0,0]);
  if (result.success || sim.data.qpos[2]<.25) break;
}
console.log(JSON.stringify({observation:Array.from(sim.observation()), result, time:sim.data.time}));
sim.dispose(); model.delete();
