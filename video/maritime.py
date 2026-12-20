"""Coastal rescue visuals layered over the original SkyCrane physics."""
import io
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
from skycrane.waves import WAVE_FREQUENCY, WAVE_NUMBER

BOX = mujoco.mjtGeom.mjGEOM_BOX
CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE
CYLINDER = mujoco.mjtGeom.mjGEOM_CYLINDER
ELLIPSOID = mujoco.mjtGeom.mjGEOM_ELLIPSOID
IDENTITY = np.eye(3)
RUBBER = (.069, .082, .085, 1)
ALLOY = (.52, .56, .54, 1)
RESCUE_ORANGE = (.77, .23, .092, 1)
STRAP = (.15, .18, .15, 1)


def water_texture():
    """Tileable, wind streaked water with a muted coastal color palette."""
    phase = np.arange(512) * 2 * np.pi / 512
    x, y = np.meshgrid(phase, phase)
    swell = np.sin(3*x + 2*y + .8*np.sin(2*y)) + .55*np.sin(5*x - 3*y)
    ripples = .39*np.sin(13*x + 7*y + 1.5*swell) + .22*np.sin(28*x - 19*y + 2*swell)
    eddies = np.sin(2*x - y) * np.cos(3*y + x)
    sheen = np.maximum(0, np.sin(8*x + 5*y + 1.5*swell + 2*eddies) + ripples - .48)**2
    base = np.array([46., 84., 93.])
    texture = base + (swell + ripples + .45*eddies)[..., None] * np.array([5., 7., 8.])
    texture += sheen[..., None] * np.array([13., 17., 18.])
    encoded = io.BytesIO()
    Image.fromarray(np.clip(texture, 0, 255).astype(np.uint8)).save(encoded, format='PNG')
    return encoded.getvalue()


def render_model(width, height):
    """Compile the same physics XML with visual materials and lighting."""
    path = Path(__file__).resolve().parents[1] / 'skycrane' / 'scene.xml'
    root = ET.parse(path).getroot()
    visual = ET.Element('visual')
    ET.SubElement(visual, 'global', {'offwidth': str(width), 'offheight': str(height)})
    ET.SubElement(visual, 'headlight', {'ambient': '.50 .52 .54', 'diffuse': '.75 .75 .72',
                                      'specular': '.20 .21 .21'})
    root.insert(1, visual)
    asset = ET.Element('asset')
    ET.SubElement(asset, 'texture', {'name': 'sea', 'type': '2d', 'file': 'water.png'})
    ET.SubElement(asset, 'texture', {'name': 'coastal_sky', 'type': 'skybox', 'builtin': 'gradient',
                                    'rgb1': '.40 .52 .58', 'rgb2': '.79 .82 .81',
                                    'width': '256', 'height': '256'})
    ET.SubElement(asset, 'material', {'name': 'water', 'texture': 'sea', 'texrepeat': '126 126',
                                     'rgba': '1 1 1 1', 'specular': '.35', 'shininess': '.6'})
    root.insert(2, asset)
    root.find('.//geom[@name="ground"]').attrib.update(size='288 288 .1', rgba='1 1 1 1', material='water')
    root.find('.//geom[@name="drone_geom"]').set('rgba', '.16 .19 .20 1')
    root.find('.//geom[@name="payload"]').set('rgba', '.59 .56 .43 1')
    root.find('.//geom[@name="cable"]').set('rgba', '.58 .59 .54 1')
    root.find('.//geom[@name="deck"]').set('rgba', '.23 .28 .27 1')
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'), {'water.png': water_texture()})


def geom(scene, kind, size, position, color, rotation=IDENTITY):
    item = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(item, kind, np.asarray(size, dtype=np.float64),
                        np.asarray(position, dtype=np.float64), rotation.ravel(),
                        np.asarray(color, dtype=np.float32))
    scene.ngeom += 1
    return item


def rod(scene, start, end, radius, color):
    item = geom(scene, CAPSULE, (radius, 0, 0), (0, 0, 0), color)
    mujoco.mjv_connector(item, CAPSULE, radius, np.asarray(start), np.asarray(end))


def drone(scene, env):
    origin = env.data.xpos[env.drone]
    rotation = env.data.xmat[env.drone].reshape(3, 3)

    def attach(kind, size, offset, color, local_rotation=IDENTITY):
        geom(scene, kind, size, origin + rotation @ offset, color, rotation @ local_rotation)

    attach(BOX, (.17, .16, .042), (0, 0, .082), (.26, .31, .32, 1))
    attach(BOX, (.12, .14, .028), (0, 0, -.08), RUBBER)
    attach(CYLINDER, (.043, .025, 0), (0, .17, -.061), ALLOY)
    attach(ELLIPSOID, (.044, .044, .028), (0, .17, -.037), (.07, .12, .14, 1))
    for x in (-.35, .35):
        for y in (-.35, .35):
            mount = origin + rotation @ np.array([x, y, .02])
            rod(scene, origin + rotation @ np.array([x*.27, y*.27, .025]), mount, .026, RUBBER)
            attach(CYLINDER, (.058, .040, 0), (x, y, .047), ALLOY)
            attach(CYLINDER, (.045, .013, 0), (x, y, .093), RUBBER)
            angle = float(env.data.time) * (77 if x*y > 0 else -73) + x*4
            cosine, sine = math.cos(angle), math.sin(angle)
            rotor = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
            attach(BOX, (.175, .025, .006), (x, y, .108), (.18, .20, .20, 1), rotor)
            light = (.80, .21, .11, 1) if x < 0 else (.27, .63, .45, 1)
            attach(BOX, (.022, .024, .012), (x, y, .023), light)
    for side in (-1, 1):
        rod(scene, origin + rotation @ np.array([-.23, side*.16, -.125]),
            origin + rotation @ np.array([.23, side*.16, -.125]), .017, ALLOY)


def supply_case(scene, env):
    origin = env.data.geom_xpos[env.payload]
    rotation = env.data.geom_xmat[env.payload].reshape(3, 3)

    def attach(size, offset, color):
        geom(scene, BOX, size, origin + rotation @ offset, color, rotation)

    attach((.093, .093, .014), (0, 0, .072), (.45, .43, .32, 1))
    attach((.095, .095, .004), (0, 0, .058), RUBBER)
    for x in (-.068, .068):
        attach((.012, .094, .005), (x, 0, .089), STRAP)
        for y in (-.093, .093):
            attach((.014, .007, .017), (x, y, .057), ALLOY)
    attach((.031, .040, .002), (0, -.008, .089), (.86, .80, .62, 1))


def boat(scene, deck_x):
    def piece(kind, size, offset, color):
        geom(scene, kind, size, (deck_x + offset[0], offset[1], offset[2]), color)

    piece(ELLIPSOID, (1.70, .79, .19), (.10, 0, .124), RESCUE_ORANGE)
    piece(ELLIPSOID, (1.59, .75, .13), (.1, 0, .09), (.17, .19, .18, 1))
    piece(BOX, (1.24, .67, .06), (-.17, 0, .214), (.31, .34, .32, 1))
    for side in (-1, 1):
        y = side * .765
        rod(scene, (deck_x - 1.38, y, .255), (deck_x + .86, y, .265), .125, RUBBER)
        rod(scene, (deck_x + .86, y, .265), (deck_x + 1.69, side*.04, .31), .115, RUBBER)
        rod(scene, (deck_x - 1.37, y, .295), (deck_x + .86, y, .315), .09, RESCUE_ORANGE)
        rod(scene, (deck_x + .86, y, .315), (deck_x + 1.69, side*.04, .36), .083, RESCUE_ORANGE)
        for x in (-1.16, -.62, -.03, .59):
            piece(BOX, (.057, .087, .028), (x, y, .37), RUBBER)
        for x in (-.57, .57):
            piece(BOX, (.075, .016, .001), (x, side*.54, .351), (.82, .82, .67, 1))
            piece(BOX, (.016, .076, .001), (x+math.copysign(.062, x), side*.47, .352), (.82, .82, .67, 1))
    # Keep the helm and outboard beyond the package's landing area.
    piece(BOX, (.18, .29, .11), (1.05, 0, .39), (.84, .82, .71, 1))
    piece(BOX, (.052, .25, .12), (1.12, 0, .55), (.22, .40, .43, .85))
    piece(BOX, (.13, .19, .13), (-1.47, 0, .23), RUBBER)
    piece(BOX, (.17, .17, .066), (-1.51, 0, .37), (.24, .28, .29, 1))
    for side in (-1, 1):
        rod(scene, (deck_x + 1.08, side*.39, .30), (deck_x+1.08, side*.39, .52), .014, ALLOY)
        rod(scene, (deck_x + 1.08, side*.39, .52), (deck_x+1.46, side*.17, .44), .014, ALLOY)


def harbor(scene):
    """Put a quay and navigation light behind the moving vessel."""
    concrete = (.49, .52, .49, 1)
    steel = (.22, .30, .31, 1)
    geom(scene, BOX, (1.5, 8.0, .41), (-9.4, 7.4, .30), concrete)
    geom(scene, BOX, (.06, 8.0, .055), (-7.88, 7.4, .70), (.77, .73, .57, 1))
    for y in (1.6, 3.4, 5.2, 7, 8.8, 10.6, 12.4):
        geom(scene, BOX, (.19, .32, .33), (-7.76, y, .35), RUBBER)
        geom(scene, CYLINDER, (.13, .23, 0), (-8.14, y, .91), steel)
    geom(scene, CYLINDER, (.14, .94, 0), (-8.35, .38, 1.56), (.79, .78, .71, 1))
    geom(scene, CYLINDER, (.24, .09, 0), (-8.35, .38, 2.51), steel)
    geom(scene, ELLIPSOID, (.125, .125, .10), (-8.35, .38, 2.62), (.78, .19, .11, 1))
    for y, color in ((5.7, (.45, .28, .17, 1)), (8, steel), (10.3, (.57, .54, .43, 1))):
        geom(scene, BOX, (.65, .95, .48), (-9.4, y, 1.18), color)
        for i in range(5):
            geom(scene, BOX, (.02, .04, .43), (-8.74, y - .72 + i*.35, 1.18), steel)


def offshore_marker(scene, time):
    x, y = -7.4, 4.0
    heave = .04 * math.sin(WAVE_NUMBER * x - WAVE_FREQUENCY * time)
    geom(scene, ELLIPSOID, (.45, .45, .22), (x, y, heave), RESCUE_ORANGE)
    geom(scene, CYLINDER, (.085, .48, 0), (x, y, .56 + heave), ALLOY)
    geom(scene, BOX, (.15, .15, .10), (x, y, 1.16 + heave), (.83, .77, .58, 1))


def dress_scene(scene, env, deck_x, scenery='coast'):
    """Add rescue equipment and distant shore without adding collisions."""
    time = float(env.data.time)
    for index in range(13):
        offshore = scenery == 'offshore'
        x = (-36 if offshore else -16) + 1.7 * math.sin(index * .74)
        y = -6 + index * (3.1 if offshore else 2.1)
        height = .7 + .57 * math.sin(index * .91)**2
        shade = .22 + .055 * math.cos(index)
        geom(scene, ELLIPSOID, (1.75, 1.8, height), (x, y, -.05),
             (shade, shade+.043, shade+.04, 1))
        geom(scene, ELLIPSOID, (2.3, 2, height*.87), (x+.8, y-1, .39),
             (shade+.058, shade+.072, shade+.044, 1))
    if scenery == 'harbor':
        harbor(scene)
    elif scenery == 'offshore':
        offshore_marker(scene, time)
    first_boat_geom = scene.ngeom
    boat(scene, deck_x)
    if env.swell:
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, env.data.mocap_quat[0])
        rotation = rotation.reshape(3, 3)
        original_origin = (deck_x, 0, .25)
        for index in range(first_boat_geom, scene.ngeom):
            item = scene.geoms[index]
            item.pos[:] = env.data.mocap_pos[0] + rotation @ (item.pos - original_origin)
            item.mat[:] = rotation @ item.mat
    if abs(env.platform_speed) > .01:
        # Foam advects behind the moving hull and rises and falls with the same wave.
        direction = math.copysign(1, env.platform_speed)
        for i in range(18):
            age = ((time * 1.25 + .193 * i) % 1) * 3.8
            x = deck_x - direction * (1.45 + age)
            y = (-1 if i % 2 else 1) * (.63 + .21 * age + .035 * math.sin(i * 3.41))
            z = env.swell * math.sin(WAVE_NUMBER * x - WAVE_FREQUENCY * time) + .005
            alpha = .45 * (1 - age / 3.8)
            rod(scene, (x, y, z), (x - direction*.22, y + math.copysign(.04, y), z),
                .009, (.69, .77, .75, alpha))
    drone(scene, env)
    supply_case(scene, env)
