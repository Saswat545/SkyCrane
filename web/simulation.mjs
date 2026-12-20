import {deckMotion} from './waves.mjs';

export function createSimulation(mj, model, {speed = 0, wind = 0, swell = 0} = {}) {
  const data = new mj.MjData(model);
  const id = (type, name) => mj.mj_name2id(model, type.value, name);
  const drone = id(mj.mjtObj.mjOBJ_BODY, 'drone');
  const payload = id(mj.mjtObj.mjOBJ_GEOM, 'payload');
  const deck = id(mj.mjtObj.mjOBJ_GEOM, 'deck');
  const link = id(mj.mjtObj.mjOBJ_EQUALITY, 'payload_link');
  const dof = model.jnt_dofadr[id(mj.mjtObj.mjOBJ_JOINT, 'load_free')];
  let released = false, hardImpact = false, wasContact = false, contactTime = 0, impactSpeed = null;
  function updateDeck(x, time) {
    const motion = deckMotion(x, time, speed, swell);
    const position = data.mocap_pos;
    position[0] = x;
    position[2] = motion.height;
    const rotation = data.mocap_quat;
    rotation[0] = Math.cos(motion.pitch / 2);
    rotation[2] = Math.sin(motion.pitch / 2);
    return motion;
  }
  updateDeck(0, 0);
  mj.mj_forward(model, data);
  function observation() {
    return Float32Array.from([...data.qpos.slice(0,3), ...data.qvel.slice(0,3), ...data.qpos.slice(3,7),
      ...data.qpos.slice(7,9), ...data.qvel.slice(6,8), ...data.geom_xpos.slice(3*payload,3*payload+3),
      ...data.mocap_pos.slice(0,2), ...data.qvel.slice(dof,dof+3), speed, wind, Number(released)]);
  }
  function tick(action) {
    const p = data.qpos, v = data.qvel, f = data.xfrc_applied;
    const target = [data.mocap_pos[0], data.mocap_pos[1], Math.max(1.43, 2.5 - 0.18 * data.time)];
    for (let i=0; i<3; i++) f[drone*6+i] = 3*(target[i]-p[i])-2*v[i]+Math.max(-1,Math.min(1,action[i]))*2;
    f[drone*6] += wind; f[drone*6+2] += 1.22*9.81;
    for (let i=0; i<3; i++) f[drone*6+3+i] = -5*p[4+i]-v[3+i];
    for (let i=0; i<4; i++) {
      const dt = model.opt.timestep;
      const x = data.mocap_pos[0] + speed * dt;
      const motion = updateDeck(x, data.time + dt);
      mj.mj_step(model, data);
      let contact = false;
      if (data.ncon) {
        const contacts = data.contact;
        for (let j=0; j<data.ncon; j++) {
          const c = contacts.get(j);
          if ((c.geom1===payload && c.geom2===deck)||(c.geom1===deck && c.geom2===payload)) {
            contact = true;
            break;
          }
        }
        contacts.delete();
      }
      let rel = 0;
      if (contact) {
        const payloadPosition = data.geom_xpos;
        const dx = payloadPosition[3 * payload] - x;
        const dz = payloadPosition[3 * payload + 2] - motion.height;
        rel = Math.hypot(v[dof] - speed - motion.pitchRate * dz, v[dof+1],
          v[dof+2] - motion.verticalSpeed + motion.pitchRate * dx);
      }
      if (contact && !wasContact) {
        if (impactSpeed === null) impactSpeed = rel;
        if (rel > .4) hardImpact = true;
      }
      if (!released && contact && rel <= .4 && !hardImpact) { data.eq_active[link]=0; released=true; }
      contactTime = contact && released ? contactTime + model.opt.timestep : 0;
      wasContact = contact;
    }
    return {success: contactTime >= 1 && !hardImpact, released, impactSpeed, contactTime, hardImpact};
  }
  return {data, observation, tick, dispose: () => data.delete()};
}
