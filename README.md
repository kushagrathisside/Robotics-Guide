# Robotics Guide

**One reference for robotics, from a first course to the start of research**: 30 subjects in 7 streams, written as runnable
Jupyter notebooks. The guide began as course material for IIIT Allahabad and is written so that a student at any college can use it.

> [!NOTE]
> **Looking for the earlier course layout (the `MFoR/` and `RMC/` folders)?** It is preserved unchanged on the
> [`legacy` branch](https://github.com/kushagrathisside/Robotics-Guide/tree/legacy). Its notebooks also live on here under their
> subjects, and the [MFoR](paths/MFoR.md) and [RMC](paths/RMC.md) reading paths give the old course order.

> **Status.** The syllabus is complete; the notebooks are being written subject by subject. The table below shows what exists.

## Start here

| You are | Read |
|:--|:--|
| new to robotics | [first course path](paths/Beginner.md) |
| taking MFoR or RMC | [MFoR path](paths/MFoR.md) · [RMC path](paths/RMC.md) |
| working on mobile robots or drones | [autonomy path](paths/Autonomy.md) |
| working on robot learning | [embodied AI path](paths/Embodied-AI.md) |
| preparing for GATE Robotics and Automation | [GATE RA path](paths/GATE-RA.md) |
| planning research | the *research entry* chapter at the end of each subject in the [syllabus](SYLLABUS.md) |

## Streams and subjects

Full chapter and notebook lists are in the [syllabus](SYLLABUS.md).

<!-- progress:begin -->
| Stream | No. | Subject | Notebooks written |
|:--|--:|:--|:--|
| [**I. Foundations**](01-foundations/README.md) | 1 | [Mathematics for Robotics](01-foundations/01-mathematics-for-robotics/README.md) | 0 of 16 |
|  | 2 | [Programming and Robot Software](01-foundations/02-programming-and-robot-software/README.md) | 0 of 11 |
|  | 3 | [Electronics, Sensors, Actuators and Embedded Systems](01-foundations/03-electronics-sensors-actuators/README.md) | 0 of 13 |
|  | 4 | [Mechanisms and Mechanical Design](01-foundations/04-mechanisms-and-design/README.md) | 0 of 12 (1 more to rewrite) |
|  | 5 | [Robot Simulation and Digital Twins](01-foundations/05-simulation-and-digital-twins/README.md) | 0 of 12 |
| [**II. Mechanics and Control**](02-mechanics-and-control/README.md) | 6 | [Robot Kinematics](02-mechanics-and-control/06-robot-kinematics/README.md) | 14 of 25 (4 more to rewrite) |
|  | 7 | [Robot Dynamics](02-mechanics-and-control/07-robot-dynamics/README.md) | 1 of 11 (1 more to rewrite) |
|  | 8 | [Control Systems](02-mechanics-and-control/08-control-systems/README.md) | 5 of 13 |
|  | 9 | [Robot Motion and Force Control](02-mechanics-and-control/09-motion-and-force-control/README.md) | 1 of 15 (9 more to rewrite) |
|  | 10 | [Nonlinear and Underactuated Control](02-mechanics-and-control/10-nonlinear-and-underactuated-control/README.md) | 1 of 10 |
|  | 11 | [Optimal and Predictive Control](02-mechanics-and-control/11-optimal-and-predictive-control/README.md) | 1 of 11 |
| [**III. Perception and Estimation**](03-perception-and-estimation/README.md) | 12 | [Computer Vision and 3D Perception](03-perception-and-estimation/12-computer-vision-and-3d-perception/README.md) | 0 of 12 |
|  | 13 | [State Estimation and Sensor Fusion](03-perception-and-estimation/13-state-estimation-and-sensor-fusion/README.md) | 0 of 11 |
|  | 14 | [Localisation, Mapping and SLAM](03-perception-and-estimation/14-localisation-mapping-and-slam/README.md) | 0 of 11 |
| [**IV. Planning and Decision Making**](04-planning-and-decision/README.md) | 15 | [Motion Planning and Trajectory Generation](04-planning-and-decision/15-motion-planning-and-trajectories/README.md) | 2 of 14 (1 more to rewrite) |
|  | 16 | [Decision Making and Task Planning](04-planning-and-decision/16-decision-making-and-task-planning/README.md) | 0 of 10 |
|  | 17 | [Multi-Robot and Swarm Systems](04-planning-and-decision/17-multi-robot-and-swarm-systems/README.md) | 0 of 10 |
| [**V. Learning and Embodied AI**](05-learning-and-embodied-ai/README.md) | 18 | [Machine and Deep Learning for Robotics](05-learning-and-embodied-ai/18-machine-and-deep-learning/README.md) | 0 of 11 |
|  | 19 | [Reinforcement and Imitation Learning](05-learning-and-embodied-ai/19-reinforcement-and-imitation-learning/README.md) | 3 of 15 |
|  | 20 | [Robot Foundation Models and Embodied AI](05-learning-and-embodied-ai/20-robot-foundation-models/README.md) | 0 of 11 |
| [**VI. Robot Platforms**](06-robot-platforms/README.md) | 21 | [Manipulation and Grasping](06-robot-platforms/21-manipulation-and-grasping/README.md) | 0 of 11 |
|  | 22 | [Wheeled Mobile Robots and Autonomous Vehicles](06-robot-platforms/22-mobile-robots-and-autonomous-vehicles/README.md) | 0 of 10 |
|  | 23 | [Aerial Robotics](06-robot-platforms/23-aerial-robotics/README.md) | 1 of 12 |
|  | 24 | [Legged and Humanoid Robots](06-robot-platforms/24-legged-and-humanoid-robots/README.md) | 0 of 11 |
|  | 25 | [Field, Marine and Space Robotics](06-robot-platforms/25-field-marine-and-space-robotics/README.md) | 0 of 11 |
|  | 26 | [Soft, Bio-inspired and Micro Robotics](06-robot-platforms/26-soft-bio-and-micro-robotics/README.md) | 0 of 10 |
| [**VII. Humans, Applications and Society**](07-humans-applications-society/README.md) | 27 | [Human-Robot Interaction, Haptics and Teleoperation](07-humans-applications-society/27-hri-haptics-and-teleoperation/README.md) | 0 of 10 |
|  | 28 | [Industrial Robotics and Automation](07-humans-applications-society/28-industrial-robotics-and-automation/README.md) | 0 of 10 (1 more to rewrite) |
|  | 29 | [Medical, Rehabilitation and Assistive Robotics](07-humans-applications-society/29-medical-rehabilitation-and-assistive-robotics/README.md) | 0 of 10 |
|  | 30 | [Safety, Verification, Ethics and Standards](07-humans-applications-society/30-safety-verification-ethics-and-standards/README.md) | 0 of 11 |
| | | **Total** | **29 of 360 (17 more to rewrite)** |
<!-- progress:end -->

## What a notebook contains

Short paragraphs (the idea, the definition, the derivation), boxed key results, figures and diagrams, an interactive or animated
view where it helps, numbered worked examples recomputed in code, the usual mistakes, a summary, exercises with answers, and
references. The rules are in [docs/STYLE_GUIDE.md](docs/STYLE_GUIDE.md).

## How to use it

| If you want to… | Do this |
|:--|:--|
| read on GitHub | open any `.ipynb` file: text, equations, figures and outputs are rendered |
| run without installing | click **Open in Colab** at the top of a notebook |
| run locally | follow [docs/INSTALLATION.md](docs/INSTALLATION.md) |
| refresh the mathematics | the [mathematics primer](01-foundations/01-mathematics-for-robotics/primer/README.md) |
| find books and lectures | each subject page, [docs/REFERENCES.md](docs/REFERENCES.md) and the [video index](docs/VIDEO_INDEX.md) |

## Repository layout

```
01-foundations/ … 07-humans-applications-society/
    <NN-subject>/README.md          subject syllabus (chapters, topics, reading, notebooks)
    <NN-subject>/<NN-chapter>/      notebooks of a chapter and their assets/
paths/          reading paths
rgkit/          shared, tested Python library used by the notebooks
tools/          curriculum data (tools/curriculum), notebook sources (tools/sources), builder and checker
tests/          unit tests for rgkit
simulations/    stand-alone MuJoCo scripts
docs/           installation, MuJoCo guide, references, video index, style guide
```

Real robot models are not stored here: `rgkit.robots` downloads them on first use from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) at a fixed commit; see [docs/MUJOCO.md](docs/MUJOCO.md).

## Quality assurance

* `pytest` runs the unit tests of `rgkit`.
* `python tools/check_notebooks.py` checks that each notebook is executed, has the required sections, has no broken links and
  cites only verified videos.
* `python tools/curriculum/render.py` regenerates the syllabus, subject pages and reading paths from the curriculum data.
* Worked examples are recomputed inside the notebooks and, where possible, compared with MuJoCo.

## Contributing

Read [docs/STYLE_GUIDE.md](docs/STYLE_GUIDE.md) first. Errors in the mathematics are the most valuable thing to report: open an
issue naming the notebook, the cell and the correct result. To change the syllabus, edit `tools/curriculum/` and run the renderer.

## AI assistance

This repository was developed with the help of AI. The notebooks, library code, tests and documentation were drafted with
**Claude** (Anthropic, via Claude Code) working under the direction of the repository owner, who set the scope, the structure and
the standards. The content is checked by code: worked examples and exercise answers are recomputed in the notebooks, and
hand-derived results are compared with the MuJoCo simulator. Treat it as you would any textbook draft: errors are possible, and
corrections are welcome.

## Acknowledgements and sources

The manipulator subjects follow the courses taught at IIIT Allahabad (Prof. G. C. Nandi, Dr. K. R. Kaza) and J. J. Craig's
notation. The wider syllabus draws on the university, NPTEL, GATE and IEEE sources listed in
[plan/CURRICULUM_PROPOSAL.md](plan/CURRICULUM_PROPOSAL.md). The notebooks are original expositions; they cite, and do not
reproduce, the books and lectures they are based on.
