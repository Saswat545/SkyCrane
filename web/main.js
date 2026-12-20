import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import xml from '../skycrane/scene.xml?raw';
import {createSimulation} from './simulation.mjs';
import {SimulationClock} from './clock.mjs';
import {createMaritimeScene} from './maritime.js';

const $ = (id) => document.getElementById(id);
const host=$('viewer'), loading=$('loading'), launch=$('launch');
const scene=new THREE.Scene();
const camera=new THREE.PerspectiveCamera(42,1,.1,100); camera.up.set(0,0,1); camera.position.set(3.15,-4.25,3.3);
const renderer=new THREE.WebGLRenderer({antialias:true}); renderer.setPixelRatio(Math.min(devicePixelRatio,1.25)); host.appendChild(renderer.domElement);
const controls=new OrbitControls(camera,renderer.domElement); controls.target.set(0,0,1); controls.enableDamping=true; controls.maxPolarAngle=Math.PI*.49; controls.minDistance=3; controls.maxDistance=15;
scene.add(new THREE.HemisphereLight(0xeaf4f6,0x71807a,2)); const sun=new THREE.DirectionalLight(0xffe8d4,1.9); sun.position.set(-4,-4,8); scene.add(sun);
const {drone, cargo, deck, animateWater} = createMaritimeScene(scene);
const cableMat=new THREE.LineBasicMaterial({color:0xb5b3a0}); const cableGeometry=new THREE.BufferGeometry();
const cablePositions=new THREE.BufferAttribute(new Float32Array(6),3); cablePositions.setUsage(THREE.DynamicDrawUsage); cableGeometry.setAttribute('position',cablePositions);
const cable=new THREE.Line(cableGeometry,cableMat); cable.frustumCulled=false; scene.add(cable);
const cargoRotation=new THREE.Matrix4();
let previousDeckX = 0;
let swell = .02;
let mj, model, sim, session, running=false, ticking=false, impact=null, maxSwing=0, last=0, lastDraw=0;
const clock=new SimulationClock();
const settings = [...document.querySelectorAll('input[type=range], [data-swell]')];
function setAttemptRunning(active) {
  running = active;
  launch.disabled = active;
  for (const setting of settings) setting.disabled = active;
}
for (const preset of document.querySelectorAll('[data-swell]')) {
  preset.addEventListener('click', () => {
    $('swell').value = preset.dataset.swell;
    $('swell').dispatchEvent(new Event('input'));
  });
}
function resize(){const w=host.clientWidth,h=host.clientHeight; renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();} window.addEventListener('resize',resize);resize();
function updateView() {
  if (!sim) return;
  const data = sim.data;
  drone.position.fromArray(data.xpos, 6);
  const q = data.xquat;
  drone.quaternion.set(q[9], q[10], q[11], q[8]);
  const positions = data.geom_xpos;
  const mat = data.geom_xmat;
  cargo.position.fromArray(positions, 12);
  cargoRotation.set(mat[36], mat[37], mat[38], 0, mat[39], mat[40], mat[41], 0,
    mat[42], mat[43], mat[44], 0, 0, 0, 0, 1);
  cargo.quaternion.setFromRotationMatrix(cargoRotation);
  deck.position.fromArray(data.mocap_pos, 0);
  const rotation = data.mocap_quat;
  deck.quaternion.set(rotation[1], rotation[2], rotation[3], rotation[0]);
  animateWater(data.time, swell);
  const shift = deck.position.x - previousDeckX;
  camera.position.x += shift;
  controls.target.x += shift;
  previousDeckX = deck.position.x;
  // Capsule center and local Z axis give both cable ends, even after release.
  const halfLength = .425;
  const [x, y, z] = [positions[9], positions[10], positions[11]];
  const [dx, dy, dz] = [mat[29] * halfLength, mat[32] * halfLength, mat[35] * halfLength];
  cablePositions.setXYZ(0, x - dx, y - dy, z - dz);
  cablePositions.setXYZ(1, x + dx, y + dy, z + dz);
  cablePositions.needsUpdate = true;
}
function render(t){requestAnimationFrame(render);const dt=Math.min((t-last)/1000||0,.1);last=t;if(t-lastDraw>=33){lastDraw=t;controls.update();updateView();renderer.render(scene,camera);} if(running){clock.add(dt);if(!ticking&&clock.elapsed>=.02) advance();}} requestAnimationFrame(render);
async function advance(){ticking=true;try{let steps=0;while(running&&steps++<4&&clock.takeStep()){const obs=sim.observation();const input=new ort.Tensor('float32',obs,[1,obs.length]);const out=await session.run({observation:input});const result=sim.tick(out.action.data);maxSwing=Math.max(maxSwing,Math.hypot(sim.data.qpos[7],sim.data.qpos[8]));$('swing').textContent=(maxSwing*180/Math.PI).toFixed(1)+'°';if(result.impactSpeed!==null){impact=result.impactSpeed;$('impact').textContent=impact.toFixed(2)+' m/s';} $('clock').textContent='T + '+sim.data.time.toFixed(1).padStart(4,'0')+' S';$('status').textContent=result.released?'Package released':'Approaching platform';$('settle').textContent=result.contactTime.toFixed(2)+' / 1.00 s';if(result.success){setAttemptRunning(false);$('status').textContent='Delivery complete';}else if(sim.data.time>=20){setAttemptRunning(false);$('status').textContent='Delivery not completed';}}}catch(error){setAttemptRunning(false);$('status').textContent='Simulation error';console.error(error);}finally{ticking=false;}}
function start(){if(sim)sim.dispose();swell=Number($('swell').value);sim=createSimulation(mj,model,{speed:Number($('speed').value),wind:Number($('wind').value),swell});setAttemptRunning(true);impact=null;maxSwing=0;clock.reset();$('impact').textContent='—';$('swing').textContent='—';$('settle').textContent='—';$('status').textContent='Approaching platform';}
for(const [name,unit] of [['wind',' N'],['speed',' m/s'],['swell',' m']]) $(name).addEventListener('input',()=>{$(name+'Value').textContent=Number($(name).value).toFixed(2)+unit;});launch.addEventListener('click',start);
try{mj=await loadMujoco();model=mj.MjModel.from_xml_string(xml);ort.env.wasm.numThreads=1;session=await ort.InferenceSession.create(import.meta.env.BASE_URL+'policy.onnx',{executionProviders:['wasm']});sim=createSimulation(mj,model,{speed:.1,wind:.2,swell});updateView();loading.classList.add('hidden');launch.disabled=false;}catch(error){loading.textContent='Could not load the simulation. Check the browser console and refresh.';console.error(error);}
