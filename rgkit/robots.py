"""Real robot models for the notebooks, fetched on demand from MuJoCo Menagerie.

`MuJoCo Menagerie <https://github.com/google-deepmind/mujoco_menagerie>`_ is
a curated collection of high-quality robot models released by Google
DeepMind and the robot manufacturers. Each model keeps its own licence
(Apache-2.0, BSD-3-Clause, MIT ...); this repository therefore does **not**
copy the models. :func:`fetch` downloads one model directory at a *pinned*
commit the first time it is needed, stores it in a cache folder together with
its ``LICENSE`` file, and re-uses it afterwards, so notebooks stay
reproducible and the repository stays small.

Where the cache lives (first match wins):

1. ``$MUJOCO_MENAGERIE_PATH`` — an existing local clone of Menagerie
   (works offline);
2. ``$RG_CACHE`` — any directory you choose;
3. ``~/.cache/robotics-guide`` (``%LOCALAPPDATA%`` is not special-cased; the
   home directory is used on every platform).
"""

from __future__ import annotations

import os
import re
import ssl
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

__all__ = ["MENAGERIE_SHA", "ROBOTS", "fetch", "load_robot", "frames_option", "describe", "cache_dir"]

#: Commit of google-deepmind/mujoco_menagerie that every notebook is tested against.
MENAGERIE_SHA = "98a70c569c4c1b6da467a20012f766ee1f8dc521"
_RAW = "https://raw.githubusercontent.com/{repo}/{sha}/{path}"
_MENAGERIE = "google-deepmind/mujoco_menagerie"
#: A second, smaller source: the robosuite project (MIT licence) ships a MuJoCo model of the Rethink Baxter.
ROBOSUITE_TAG = "v1.5.2"

#: Robots used in the notebooks. ``scene`` is the XML to load (it includes the robot plus a floor and light).
ROBOTS = {
    "2r": dict(robot="dynamixel_2r.xml", dir="dynamixel_2r", scene="scene.xml", title="Dynamixel 2R arm",
               dof=2, maker="Marc Duclusaud & Grégoire Passault", licence="MIT"),
    "ur5e": dict(robot="ur5e.xml", dir="universal_robots_ur5e", scene="scene.xml", title="Universal Robots UR5e",
                 dof=6, maker="Universal Robots", licence="BSD-3-Clause"),
    "panda": dict(robot="panda.xml", dir="franka_emika_panda", scene="scene.xml", title="Franka Emika Panda",
                  dof=7, maker="Franka Emika", licence="Apache-2.0"),
    "iiwa14": dict(robot="iiwa14.xml", dir="kuka_iiwa_14", scene="scene.xml", title="KUKA LBR iiwa 14",
                   dof=7, maker="KUKA", licence="see model LICENSE"),
    "sawyer": dict(robot="sawyer.xml", dir="rethink_robotics_sawyer", scene="scene.xml", title="Rethink Robotics Sawyer",
                   dof=7, maker="Rethink Robotics", licence="see model LICENSE"),
    "baxter": dict(robot="robot.xml", dir="robosuite/models/assets/robots/baxter", scene=None,
                   repo="ARISE-Initiative/robosuite", sha=ROBOSUITE_TAG, licence_file="LICENSE",
                   title="Rethink Robotics Baxter (dual-arm)", dof=14, maker="Rethink Robotics",
                   licence="MIT (robosuite model files); original design by Rethink Robotics"),
    "op3": dict(robot="op3.xml", dir="robotis_op3", scene="scene.xml", title="ROBOTIS OP3 humanoid",
                dof=20, maker="ROBOTIS", licence="see model LICENSE"),
}


def _add(name, folder, robot, title, maker, licence, scene="scene.xml"):
    ROBOTS[name] = dict(robot=robot, dir=folder, scene=scene, title=title, maker=maker, licence=licence)


# aerial
_add("skydio_x2", "skydio_x2", "x2.xml", "Skydio X2 quadrotor", "Skydio", "Apache-2.0")
_add("crazyflie2", "bitcraze_crazyflie_2", "cf2.xml", "Bitcraze Crazyflie 2 nano-quadrotor", "Bitcraze", "MIT")
# quadrupeds, bipeds and humanoids
_add("go2", "unitree_go2", "go2.xml", "Unitree Go2 quadruped", "Unitree Robotics", "BSD (see model LICENSE)")
_add("anymal_c", "anybotics_anymal_c", "anymal_c.xml", "ANYbotics ANYmal C quadruped", "ANYbotics", "BSD (see model LICENSE)")
_add("spot", "boston_dynamics_spot", "spot.xml", "Boston Dynamics Spot", "Boston Dynamics", "BSD (see model LICENSE)")
_add("cassie", "agility_cassie", "cassie.xml", "Agility Cassie biped", "Agility Robotics", "MIT")
_add("g1", "unitree_g1", "g1.xml", "Unitree G1 humanoid", "Unitree Robotics", "BSD (see model LICENSE)")
_add("h1", "unitree_h1", "h1.xml", "Unitree H1 humanoid", "Unitree Robotics", "BSD (see model LICENSE)")
_add("apollo", "apptronik_apollo", "apptronik_apollo.xml", "Apptronik Apollo humanoid", "Apptronik", "Apache-2.0")
_add("berkeley_humanoid", "berkeley_humanoid", "berkeley_humanoid.xml", "Berkeley Humanoid", "UC Berkeley", "BSD (see model LICENSE)")
# mobile manipulators and mobile bases
_add("stretch3", "hello_robot_stretch_3", "stretch.xml", "Hello Robot Stretch 3", "Hello Robot", "Apache-2.0")
_add("tiago", "pal_tiago", "tiago.xml", "PAL TIAGo", "PAL Robotics", "Apache-2.0", scene="scene_position.xml")
_add("tidybot", "stanford_tidybot", "tidybot.xml", "Stanford TidyBot", "Stanford University", "MIT")
_add("google_robot", "google_robot", "robot.xml", "Google Robot", "Google", "Apache-2.0")
_add("soccer_kit", "robot_soccer_kit", "robot_soccer_kit.xml", "Robot Soccer Kit omnidirectional robot", "Rhoban", "MIT")
# hands and grippers
_add("shadow_hand", "shadow_hand", "right_hand.xml", "Shadow Dexterous Hand", "Shadow Robot Company", "Apache-2.0",
     scene="scene_right.xml")
_add("leap_hand", "leap_hand", "right_hand.xml", "LEAP Hand", "Carnegie Mellon University", "MIT", scene="scene_right.xml")
_add("allegro", "wonik_allegro", "right_hand.xml", "Wonik Allegro Hand", "Wonik Robotics", "BSD (see model LICENSE)",
     scene="scene_right.xml")
_add("robotiq_2f85", "robotiq_2f85", "2f85.xml", "Robotiq 2F-85 gripper", "Robotiq", "BSD (see model LICENSE)")
# teleoperation and data-collection arms, industrial arms
_add("aloha", "aloha", "aloha.xml", "ALOHA bimanual platform", "Google DeepMind and Stanford", "BSD (see model LICENSE)")
_add("so101", "robotstudio_so101", "so101.xml", "SO-101 low-cost arm", "The Robot Studio", "Apache-2.0")
_add("ur10e", "universal_robots_ur10e", "ur10e.xml", "Universal Robots UR10e", "Universal Robots", "BSD (see model LICENSE)")
_add("crx5ia", "fanuc_crx5ia", "crx5ia.xml", "FANUC CRX-5iA collaborative arm", "FANUC", "Apache-2.0")
# soft, biological and biomechanical models
_add("fruitfly", "flybody", "fruitfly.xml", "flybody fruit fly", "Google DeepMind and HHMI Janelia", "Apache-2.0")
_add("softfoot", "iit_softfoot", "softfoot.xml", "IIT SoftFoot", "Istituto Italiano di Tecnologia", "BSD (see model LICENSE)")
_add("ms_human", "ms_human_700", "MS-Human-700.xml", "MS-Human-700 musculoskeletal human", "MS-Human-700 authors", "Apache-2.0")


def cache_dir() -> Path:
    """Directory in which downloaded models are stored."""
    env = os.environ.get("RG_CACHE")
    return Path(env) if env else Path.home() / ".cache" / "robotics-guide"


def _ssl_context():
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        if os.environ.get(var) and Path(os.environ[var]).exists():
            return ssl.create_default_context(cafile=os.environ[var])
    return ssl.create_default_context()


def _download(path: str, dest: Path, repo: str = _MENAGERIE, sha: str = MENAGERIE_SHA) -> bool:
    """Download one file of a pinned commit/tag; return False on HTTP 404."""
    url = _RAW.format(repo=repo, sha=sha, path=path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60, context=_ssl_context()) as r:
            data = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise
    dest.write_bytes(data)
    return True


_FILE_ATTRS = ("file", "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback")


def _referenced_files(xml_path: Path):
    """Yield (path relative to the model directory, True) for every file the XML needs."""
    root = ET.parse(xml_path).getroot()
    base = xml_path.parent
    compiler = root.find("compiler")
    meshdir = (compiler.get("meshdir", "") if compiler is not None else "")
    texturedir = (compiler.get("texturedir", "") if compiler is not None else "")
    assetdir = (compiler.get("assetdir", "") if compiler is not None else "")
    for el in root.iter():
        for attr in _FILE_ATTRS:
            f = el.get(attr)
            if not f:
                continue
            if el.tag == "include" or el.tag == "model":
                yield (base / f, "xml")
            elif el.tag == "mesh" or el.tag == "skin":
                yield (base / (meshdir or assetdir) / f, "asset")
            elif el.tag == "texture":
                yield (base / (texturedir or assetdir) / f, "asset")
            elif el.tag == "hfield":
                yield (base / assetdir / f, "asset")
            else:
                yield (base / f, "asset")


def fetch(name: str, verbose: bool = True) -> Path:
    """Make sure the model ``name`` (a key of :data:`ROBOTS`) is on disk; return its directory."""
    spec = ROBOTS[name]
    repo, sha = spec.get("repo", _MENAGERIE), spec.get("sha", MENAGERIE_SHA)
    local = os.environ.get("MUJOCO_MENAGERIE_PATH")
    if repo == _MENAGERIE and local and (Path(local) / spec["dir"] / spec["scene"]).exists():
        return Path(local) / spec["dir"]

    root = cache_dir() / (f"menagerie-{sha[:8]}" if repo == _MENAGERIE else f"{repo.split(chr(47))[-1]}-{sha[:8]}")
    model_dir = root / spec["dir"]
    marker = model_dir / ".complete"
    if marker.exists():
        return model_dir

    if verbose:
        print(f"Downloading {spec['title']} from {repo} ({sha[:8]}) ...", file=sys.stderr)
    start = spec["scene"] or spec["robot"]
    todo, done = [model_dir / start], set()
    licence = spec.get("licence_file", "LICENSE")
    for extra, dest in ((f"{spec['dir']}/LICENSE", model_dir / "LICENSE"), (licence, model_dir / "LICENSE"),
                        (f"{spec['dir']}/README.md", model_dir / "README.md")):
        if not dest.exists():
            _download(extra, dest, repo, sha)
    while todo:
        p = todo.pop()
        if p in done:
            continue
        done.add(p)
        rel = p.relative_to(root).as_posix()
        if not p.exists() and not _download(rel, p, repo, sha):
            # a compiler ``assetdir`` set in one XML also applies to files named in the XMLs it is merged with
            fallback = p.parent / "assets" / p.name
            if p.suffix.lower() != ".xml" and (fallback.exists()
                                               or _download(fallback.relative_to(root).as_posix(), fallback, repo, sha)):
                continue
            raise FileNotFoundError(f"{rel} not found in {repo}@{sha[:8]}")
        if p.suffix.lower() == ".xml":
            for q, kind in _referenced_files(p):
                q = Path(os.path.normpath(q))
                if q not in done:
                    todo.append(q)
    marker.write_text(f"{repo}@{sha}\n")
    return model_dir


def load_robot(name: str, scene: str = "light", frames: bool = False):
    """Return ``(model, data)`` for a robot of :data:`ROBOTS`, downloading it if necessary.

    ``scene="light"`` wraps the manufacturer's model in this repository's light scene (soft sky, chequered
    floor) so that figures look the same in every chapter; ``scene="menagerie"`` uses the scene file shipped
    with the model; ``scene="bare"`` loads the robot alone. The robot is put in its ``home`` keyframe when
    the model defines one. ``frames=True`` thins the frame axes drawn by :func:`frames_option`.
    """
    from . import mujoco_utils as mju  # configure OpenGL before importing mujoco

    d = fetch(name)
    spec = ROBOTS[name]
    if scene == "menagerie" and spec["scene"]:
        xml = d / spec["scene"]
    elif scene == "bare":
        xml = d / spec["robot"]
    else:
        xml = d / "rg_scene_light.xml"
        xml.write_text(
            f'<mujoco model="{name} (light scene)">\n  <include file="{spec["robot"]}"/>\n'
            f'  {mju.scene_assets()}\n  <worldbody>\n    {mju.floor(z=0.0, size=3)}\n  </worldbody>\n</mujoco>\n')
    model = mju.mujoco.MjModel.from_xml_path(str(xml))
    data = mju.mujoco.MjData(model)
    if model.nkey:
        mju.mujoco.mj_resetDataKeyframe(model, data, 0)
    mju.mujoco.mj_forward(model, data)
    return model, data


def frames_option(model, length: float = 0.10, width: float = 0.006, kind: str = "body"):
    """Return a ``MjvOption`` that draws the coordinate frame of every body (or site, geom, joint-less ...).

    ``length`` and ``width`` are in metres; they are stored in ``model.vis.scale`` (as fractions of the
    model's size) so call this once per model before rendering.
    """
    from . import mujoco_utils as mju

    mj = mju.mujoco
    size = max(model.stat.meansize, 1e-6)
    model.vis.scale.framelength = length / size
    model.vis.scale.framewidth = width / size
    opt = mj.MjvOption()
    opt.frame = {"body": mj.mjtFrame.mjFRAME_BODY, "site": mj.mjtFrame.mjFRAME_SITE,
                 "geom": mj.mjtFrame.mjFRAME_GEOM, "world": mj.mjtFrame.mjFRAME_WORLD}[kind]
    return opt


def describe(name: str) -> str:
    """One-line attribution string for figure captions and README tables."""
    s = ROBOTS[name]
    repo, sha = s.get("repo", _MENAGERIE), s.get("sha", MENAGERIE_SHA)
    src = "MuJoCo Menagerie" if repo == _MENAGERIE else repo.split("/")[-1]
    return (f"{s['title']} — model from [{src}](https://github.com/{repo}/tree/{sha[:8] if repo == _MENAGERIE else sha}/"
            f"{s['dir']}) ({s['maker']}; licence: {s['licence']})")
