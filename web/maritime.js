import * as THREE from 'three';
import {mergeGeometries} from 'three/addons/utils/BufferGeometryUtils.js';
import waterUrl from './coastal-water.png?url';
import {waveFrequency, waveNumber} from './waves.mjs';

const materials = {
  graphite: new THREE.MeshStandardMaterial({color: 0x293338, roughness: .74, metalness: .28}),
  rubber: new THREE.MeshStandardMaterial({color: 0x192124, roughness: .94}),
  alloy: new THREE.MeshStandardMaterial({color: 0x8d9693, roughness: .43, metalness: .5}),
  orange: new THREE.MeshStandardMaterial({color: 0xa93d22, roughness: .52}),
  deck: new THREE.MeshStandardMaterial({color: 0x505955, roughness: .86}),
  cream: new THREE.MeshStandardMaterial({color: 0xd7d3b3, roughness: .72}),
  case: new THREE.MeshStandardMaterial({color: 0x807b58, roughness: .83}),
  glass: new THREE.MeshStandardMaterial({color: 0x477985, roughness: .28, metalness: .34}),
};

function model(build) {
  const parts = new Map();
  const z = new THREE.Vector3(0, 0, 1);
  function shape(geometry, position, material, rotation = null) {
    if (rotation) geometry.applyQuaternion(rotation);
    geometry.translate(...position);
    if (!parts.has(material)) parts.set(material, []);
    parts.get(material).push(geometry);
  }
  function box(size, position, material) {
    shape(new THREE.BoxGeometry(...size), position, material);
  }
  function sphere(size, position, material) {
    shape(new THREE.SphereGeometry(1, 16, 8).scale(...size), position, material);
  }
  function cylinder(radius, height, position, material) {
    shape(new THREE.CylinderGeometry(radius, radius, height, 12).rotateX(Math.PI / 2),
      position, material);
  }
  function tube(from, to, radius, material) {
    const start = new THREE.Vector3(...from);
    const end = new THREE.Vector3(...to);
    const length = start.distanceTo(end);
    const rotation = new THREE.Quaternion().setFromUnitVectors(z, end.sub(start).normalize());
    const center = start.addScaledVector(end, length / 2);
    shape(new THREE.CapsuleGeometry(radius, length, 3, 10).rotateX(Math.PI / 2),
      center.toArray(), material, rotation);
  }
  build({box, sphere, cylinder, tube});
  const group = new THREE.Group();
  for (const [material, geometries] of parts) {
    group.add(new THREE.Mesh(mergeGeometries(geometries), materials[material]));
    for (const geometry of geometries) geometry.dispose();
  }
  return group;
}

export function createMaritimeScene(scene) {
  scene.background = new THREE.Color(0x9eb5b9);
  scene.fog = new THREE.FogExp2(0x9eb5b9, .043);
  const texture = new THREE.TextureLoader().load(waterUrl);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = texture.wrapT = THREE.RepeatWrapping;
  texture.repeat.set(45, 45);
  texture.anisotropy = 4;
  const geometry = new THREE.PlaneGeometry(1, 1, 96, 96);
  const vertices = geometry.attributes.position;
  const uv = geometry.attributes.uv;
  for (let i = 0; i < vertices.count; i++) {
    // Keep detail near the boat and stretch triangles toward the horizon.
    const x = 720 * vertices.getX(i) ** 3;
    const y = 720 * vertices.getY(i) ** 3;
    vertices.setXY(i, x, y);
    uv.setXY(i, x / 180 + .5, y / 180 + .5);
  }
  const waveTime = {value: 0};
  const waveAmplitude = {value: .02};
  const waterMaterial = new THREE.MeshStandardMaterial({map: texture, roughness: .62});
  waterMaterial.onBeforeCompile = (shader) => {
    shader.uniforms.uWaveTime = waveTime;
    shader.uniforms.uWaveAmplitude = waveAmplitude;
    shader.vertexShader = `uniform float uWaveTime;
      uniform float uWaveAmplitude;
      ${shader.vertexShader}`
      .replace('#include <beginnormal_vertex>', `#include <beginnormal_vertex>
        float phase = ${waveNumber.toPrecision(9)} * position.x - ${waveFrequency.toPrecision(9)} * uWaveTime;
        float envelope = 1.0 - smoothstep(12.0, 22.0, length(position.xy));
        objectNormal.x -= uWaveAmplitude * ${waveNumber.toPrecision(9)} * cos(phase) * envelope;`)
      .replace('#include <begin_vertex>', `#include <begin_vertex>
        transformed.z += uWaveAmplitude * sin(phase) * envelope;`);
  };
  const water = new THREE.Mesh(geometry, waterMaterial);
  water.position.z = -.02;
  scene.add(water);

  const coast = model(({sphere}) => {
    for (let i = 0; i < 13; i++) {
      const x = -16 + 1.7 * Math.sin(i * .74);
      const y = -6 + i * 2.1;
      const height = .7 + .57 * Math.sin(i * .91) ** 2;
      sphere([1.75, 1.8, height], [x, y, -.05], 'graphite');
      sphere([2.3, 2, height * .87], [x + .8, y - 1, .39], 'deck');
    }
  });
  scene.add(coast);

  const drone = model(({box, cylinder, tube}) => {
    box([.44, .44, .14], [0, 0, 0], 'graphite');
    box([.33, .32, .08], [0, 0, .075], 'graphite');
    box([.22, .26, .06], [0, 0, -.075], 'rubber');
    box([.073, .07, .055], [0, .175, -.068], 'glass');
    for (const x of [-.35, .35]) {
      for (const y of [-.35, .35]) {
        tube([x * .3, y * .3, .02], [x, y, .02], .026, 'graphite');
        cylinder(.058, .075, [x, y, .046], 'alloy');
        cylinder(.045, .02, [x, y, .091], 'rubber');
        box([.34, .044, .011], [x, y, .11], 'graphite');
      }
    }
    for (const y of [-.16, .16]) tube([-.22, y, -.12], [.22, y, -.12], .016, 'alloy');
  });

  const cargo = model(({box}) => {
    box([.18, .18, .18], [0, 0, 0], 'case');
    box([.187, .187, .027], [0, 0, .072], 'case');
    box([.19, .19, .008], [0, 0, .058], 'rubber');
    for (const x of [-.066, .066]) {
      box([.023, .19, .01], [x, 0, .09], 'rubber');
      for (const y of [-.093, .093]) box([.025, .014, .032], [x, y, .054], 'alloy');
    }
    box([.06, .075, .004], [0, -.01, .09], 'cream');
  });

  const deck = model(({box, sphere, tube}) => {
    sphere([1.7, .79, .19], [.10, 0, -.126], 'orange');
    sphere([1.59, .75, .13], [.1, 0, -.16], 'rubber');
    box([2.5, 1.34, .12], [-.17, 0, -.036], 'deck');
    box([1.4, 1.4, .20], [0, 0, 0], 'deck');
    for (const side of [-1, 1]) {
      const y = side * .765;
      tube([-1.38, y, .005], [.86, y, .015], .125, 'rubber');
      tube([.86, y, .015], [1.69, side * .04, .06], .115, 'rubber');
      tube([-1.37, y, .045], [.86, y, .065], .09, 'orange');
      tube([.86, y, .065], [1.69, side * .04, .11], .083, 'orange');
      tube([1.08, side * .39, .04], [1.08, side * .39, .27], .014, 'alloy');
      tube([1.08, side * .39, .27], [1.46, side * .17, .19], .014, 'alloy');
      for (const x of [-1.16, -.62, -.03, .59]) box([.114, .18, .055], [x, y, .12], 'rubber');
      for (const x of [-.57, .57]) {
        box([.15, .03, .003], [x, side * .54, .1015], 'cream');
        box([.03, .15, .003], [x + Math.sign(x) * .062, side * .47, .102], 'cream');
      }
    }
    box([.36, .57, .22], [1.05, 0, .14], 'cream');
    box([.10, .50, .24], [1.12, 0, .30], 'glass');
    box([.26, .38, .26], [-1.47, 0, -.02], 'rubber');
    box([.34, .34, .13], [-1.51, 0, .12], 'graphite');
  });
  scene.add(drone, cargo, deck);
  function animateWater(time, amplitude) {
    waveTime.value = time;
    waveAmplitude.value = amplitude;
    texture.offset.set(-time * .023, time * .006);
  }
  return {drone, cargo, deck, animateWater};
}
