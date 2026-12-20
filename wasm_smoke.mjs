import fs from 'node:fs';
import loadMujoco from '@mujoco/mujoco';
const mujoco = await loadMujoco();
const model = mujoco.MjModel.from_xml_string(fs.readFileSync('skycrane/scene.xml', 'utf8'));
const data = new mujoco.MjData(model);
for (let i = 0; i < 100; i++) mujoco.mj_step(model, data);
if (!Number.isFinite(data.qpos[0]) || data.time <= 0) throw new Error('Physics failed to advance');
console.log(`MuJoCo WASM stepped: ${data.time.toFixed(2)} simulated seconds`);
data.delete(); model.delete();
