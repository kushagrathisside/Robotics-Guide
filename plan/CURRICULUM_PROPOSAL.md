# Curriculum proposal: robotics end to end

**Status: the subject list was confirmed by the owner on 29 November 2026** and implemented; the current syllabus is
[SYLLABUS.md](../SYLLABUS.md), generated from `tools/curriculum/`. This page is kept as the record of the survey. Notebook counts
and the state of the repository below describe the day of the survey.

## 1. Summary

* **7 streams, 30 subjects**, plus one capstone-project track that is not counted as a subject.
* Estimated **about 330 notebooks**. The repository has 42, about one eighth of the target.
* Levels: **F** foundation, **C** core, **A** advanced, **S** specialisation. "Needs" lists prerequisite subject numbers.

| Stream | Subjects | Notebooks (estimate) |
|:--|:--|--:|
| I. Foundations | 1–5 | 60 |
| II. Mechanics and control | 6–11 | 78 |
| III. Perception and estimation | 12–14 | 36 |
| IV. Planning and decision | 15–17 | 32 |
| V. Learning and embodied AI | 18–20 | 36 |
| VI. Robot platforms | 21–26 | 60 |
| VII. Humans, applications and society | 27–30 | 34 |
| **Total** | **30** | **336** |

## 2. The subjects

### I. Foundations

| # | Subject | Level | Needs | Chapters | Already in the repository |
|--:|:--|:--|:--|:--|:--|
| 1 | Mathematics for Robotics | F | — | linear algebra and SVD; calculus and ODEs; probability and statistics; optimisation; numerical methods; Lie groups SO(3), SE(3) | primer M1–M8 (no probability, optimisation or Lie groups) |
| 2 | Programming and Robot Software | F | — | Linux and Git; Python; C++; data structures and algorithms; ROS 2 (nodes, topics, tf2, launch); robot description (URDF, MJCF); architecture, testing and real-time | — |
| 3 | Electronics, Sensors, Actuators and Embedded Systems | F | 1 | circuits; digital logic; sensors and signal conditioning; DC, BLDC, stepper, servo, hydraulic and pneumatic actuators; drives and power; microcontrollers; CAN, EtherCAT; batteries | motor model in RMC 2.1; `rgkit.realtime` |
| 4 | Mechanisms and Mechanical Design | F | 1 | statics and mechanics of materials; linkages; gears and transmissions; actuator sizing; vibration; machine elements; CAD and manufacturing; end-effector and robot design | MFoR 8.1; `rgkit.mechanisms` |
| 5 | Robot Simulation and Digital Twins | F/C | 1, 2 | physics engines and contact models; MuJoCo; GPU-parallel simulation (MJX, Isaac Lab, Newton); Gazebo with ROS 2; sensor and camera simulation; system identification and sim-to-real; benchmarking | [MuJoCo guide](../docs/MUJOCO.md), `simulations/`, `rgkit.robots` |

### II. Mechanics and control

| # | Subject | Level | Needs | Chapters | Already in the repository |
|--:|:--|:--|:--|:--|:--|
| 6 | Robot Kinematics | C | 1 | joints and degrees of freedom; configuration space; spatial descriptions and rotations; forward kinematics (D-H, product of exponentials); inverse kinematics (closed-form, numerical); Jacobians; singularities, statics, redundancy; parallel and closed chains; calibration | MFoR 1–5 (18 notebooks); `rgkit.ik`, `poe` |
| 7 | Robot Dynamics | C | 6 | inertia; Lagrangian; Newton–Euler; spatial algebra and recursive algorithms; properties; friction and actuator dynamics; identification; floating base; contact dynamics; flexible joints | MFoR 6 (2); `rgkit.dynamics` |
| 8 | Control Systems | F/C | 1 | modelling; time response; stability; root locus; frequency response; PID and compensators; state space and observers; signals, sampling and digital control; system identification | RMC 1 (5) |
| 9 | Robot Motion and Force Control | C | 7, 8 | independent-joint control; PD with gravity compensation; computed torque; operational space; robust and adaptive control; force, hybrid, impedance and admittance control; industrial controllers | RMC 2, 3.2–3.3, 4, 5 (10); `rgkit.interaction_control` |
| 10 | Nonlinear and Underactuated Control | A | 7, 8 | phase plane; Lyapunov theory; passivity; feedback linearisation; sliding mode; underactuated systems and energy shaping; limit cycles; control barrier functions | RMC 3.1 (1); `rgkit.lyapunov`, `underactuated` |
| 11 | Optimal and Predictive Control | A | 8 | dynamic programming; LQR and LQG; trajectory optimisation (direct, iLQR, DDP); model predictive control; robust and stochastic control; control through contact | RMC 7.1 (1); `rgkit.optimal_control` |

### III. Perception and estimation

| # | Subject | Level | Needs | Chapters | Already in the repository |
|--:|:--|:--|:--|:--|:--|
| 12 | Computer Vision and 3D Perception | C | 1 | image formation and calibration; features; multi-view geometry; depth and point clouds; detection and segmentation; pose estimation; neural fields and Gaussian splatting; visual servoing | `rgkit.visualservo` |
| 13 | State Estimation and Sensor Fusion | C | 1 | probability for estimation; Bayes filter; Kalman, extended and unscented filters; particle filters; inertial navigation; factor graphs; estimation on manifolds | `rgkit.sensing`; unbuilt source `rmc_08/nb_8_1.py` |
| 14 | Localisation, Mapping and SLAM | A | 12, 13 | map representations; localisation; filter and graph SLAM; visual and visual-inertial odometry; LiDAR SLAM; loop closure; semantic and neural mapping; active perception | — |

### IV. Planning and decision

| # | Subject | Level | Needs | Chapters | Already in the repository |
|--:|:--|:--|:--|:--|:--|
| 15 | Motion Planning and Trajectory Generation | C | 6 | polynomial, spline and time-optimal trajectories; configuration space and collision checking; graph search; sampling-based planners; potential fields; optimisation-based and kinodynamic planning; feedback planning | MFoR 7 (3); `rgkit.trajectory`, `cspace` |
| 16 | Decision Making and Task Planning | C | 1 | search; logic and PDDL; state machines and behaviour trees; MDPs and POMDPs; task and motion planning | — |
| 17 | Multi-Robot and Swarm Systems | A | 15, 16 | architectures; consensus and formations; task allocation; multi-robot path finding; cooperative mapping; swarms; communication; game-theoretic interaction | — |

### V. Learning and embodied AI

| # | Subject | Level | Needs | Chapters | Already in the repository |
|--:|:--|:--|:--|:--|:--|
| 18 | Machine and Deep Learning for Robotics | C | 1, 2 | supervised and unsupervised learning; neural networks; convolutional and sequence models; transformers; generative models; uncertainty; learned dynamics; data and evaluation | — |
| 19 | Reinforcement and Imitation Learning | A | 11, 18 | value and policy methods; actor–critic; model-based and offline RL; behaviour cloning, DAgger, inverse RL; diffusion policies and action chunking; domain randomisation; safe and residual RL | `rgkit.rl_numpy` |
| 20 | Robot Foundation Models and Embodied AI | A | 18, 19 | vision-language and language models in robots; vision-language-action models; action representations; world models; teleoperation data and datasets; fine-tuning and deployment; evaluation; limits and safety | — |

### VI. Robot platforms

| # | Subject | Level | Needs | Chapters | Already in the repository |
|--:|:--|:--|:--|:--|:--|
| 21 | Manipulation and Grasping | A | 7, 9, 12 | contact mechanics; grasp analysis and synthesis; dexterous hands; tactile sensing; non-prehensile and contact-rich tasks; mobile manipulation | `rgkit.interaction_mujoco` |
| 22 | Wheeled Mobile Robots and Autonomous Vehicles | C/S | 8, 15 | wheel kinematics and constraints; motion control; sensors; navigation stack; vehicle dynamics; driving perception, prediction and planning | `rgkit.mobile` |
| 23 | Aerial Robotics (Drones) | S | 7, 8, 13 | aerodynamics basics; quadrotor dynamics; attitude and position control; minimum-snap trajectories; onboard estimation; autopilots (PX4); obstacle avoidance; fixed-wing and VTOL; swarms; regulations | — |
| 24 | Legged and Humanoid Robots | S | 7, 11, 19 | reduced models; zero-moment and capture points; gaits and hybrid dynamics; predictive control; whole-body control; learned locomotion; loco-manipulation | `rgkit.lipm`, `case_studies` |
| 25 | Field, Marine and Space Robotics | S | 7, 13, 15 | outdoor autonomy; agriculture; construction and mining; rescue and nuclear; underwater vehicles; space manipulators and free-floating dynamics; planetary rovers | — |
| 26 | Soft, Bio-inspired and Micro Robotics | S | 4, 7 | soft materials and actuators; continuum kinematics and modelling; control of soft bodies; bio-inspired locomotion; micro and nano robots | — |

### VII. Humans, applications and society

| # | Subject | Level | Needs | Chapters | Already in the repository |
|--:|:--|:--|:--|:--|:--|
| 27 | Human–Robot Interaction, Haptics and Teleoperation | S | 8, 9 | human factors; study design; intent and shared autonomy; physical interaction; haptics; teleoperation, passivity and time delay; social robotics | `rgkit.teleop`, `teleop_mujoco` |
| 28 | Industrial Robotics and Automation | C/S | 6 | cells and applications; robot programming and off-line programming; PLCs; CNC and positioning; machine vision; material handling and storage; identification; collaborative cells; manufacturing planning | MFoR 9.1 (1) |
| 29 | Medical, Rehabilitation and Assistive Robotics | S | 9 | surgical robots; image guidance; rehabilitation; prostheses and exoskeletons; assistive and neural interfaces; clinical and regulatory evaluation | — |
| 30 | Safety, Verification, Ethics and Standards | C | — | hazard analysis; industrial and collaborative safety standards (ISO 10218:2025, ISO/TS 15066); functional safety; verification of autonomous and learned systems; security; ethics, law and society | — |

**Capstone track:** projects that join subjects, for example pick-and-place with vision (6, 9, 12, 15, 21), a mapping and delivery drone
(13, 14, 23), a learned walking policy (5, 19, 24), and a language-commanded manipulator (20, 21).

## 3. Completeness checks

### 3.1 IEEE Robotics and Automation Society: all 45 technical committees have a home

Source: [list of technical committees](https://www.ieee-ras.org/technical-committees/list-of-technical-committees/).

| Subject | Committees |
|--:|:--|
| 1, 11 | Optimization for Robotics |
| 2 | Software Engineering for Robotics and Automation |
| 4 | Mechanisms and Design |
| 5 | Performance Evaluation & Benchmarking of Robotic and Automation Systems |
| 9 | Robot Control |
| 12 | Computer & Robot Vision |
| 15 | Algorithms for Planning and Control of Robot Motion |
| 16 | Cognitive Robotics |
| 17 | Multi-Robot Systems; RoboCup |
| 18 | Machine Learning for Automation |
| 19 | Robot Learning |
| 21 | Robotic Hands, Grasping and Manipulation; Mobile Manipulation |
| 22 | Autonomous Ground Vehicles and Intelligent Transportation Systems |
| 23 | Aerial Robotics and Unmanned Aerial Vehicles |
| 24 | Humanoid Robotics; Whole-Body Control |
| 25 | Agricultural Robotics and Automation; Construction Robotics; Marine Robotics; Space Robotics; Robotics for Nuclear Environments; Safety, Security and Rescue Robotics |
| 26 | Soft Robotics; Bio Robotics; Micro/Nano Robotics and Automation |
| 27 | Haptics; Human-Robot Interaction; Human Movement Understanding; Telerobotics |
| 28 | Collaborative Automation for Flexible Manufacturing; Digital Manufacturing and Human-Centered Automation; Automation in Logistics; Semiconductor Manufacturing Automation; Sustainable Production Automation; Automation in Health Care Management |
| 29 | Surgical Robotics; Rehabilitation and Assistive Robotics; Wearable Robotics; Cyborg & Bionic Systems; Neuro-Robotics Systems |
| 30 | Robot Ethics; Energy, Environment, and Safety Issues in Robotics and Automation; Verification of Autonomous Systems |

Subjects with no committee (3, 6–8, 10, 13, 14, 20) are foundations or methods; their evidence is in the university and national syllabi below.

### 3.2 University and national syllabi

| Programme | What it requires or teaches | Subjects here |
|:--|:--|:--|
| TU Delft MSc Robotics, [compulsory courses](https://www.tudelft.nl/en/education/programmes/masters/robotics/msc-robotics/programme) | Robot Dynamics and Control; ML for Robotics; Software Practicals; Machine Perception; Planning and Decision Making; HRI; Robot and Society; project | 2, 6, 7, 9, 12, 15, 16, 18, 27, 30, capstone |
| Georgia Tech MS Robotics, [core areas](https://robotics.gatech.edu/degrees/masters-detailed-curriculum) | Mechanics; Control; Perception; AI; HRI; Natural Systems | 6–14, 16, 18–20, 26, 27 |
| Carnegie Mellon (see the limits in §4) | perception, cognition, action and mathematics; computer vision; manipulation mechanics; kinematics, dynamics and control; robot learning; mobile robots | 1, 6, 7, 9, 12, 13, 19, 21, 22 |
| Stanford [CS237A](https://stanfordasl.github.io/PoRA-I/aa274a_aut2526/Syllabus_AA274A__2025_.pdf) and [CS237B](https://web.stanford.edu/class/cs237b/) | control, motion planning, perception, SLAM, ROS; RL, imitation, manipulation, system verification | 2, 10, 12–16, 19, 21, 30 |
| MIT [Manipulation](https://manipulation.mit.edu/), [Underactuated](https://underactuated.mit.edu/), [VNAV](https://vnav.mit.edu/) | grasping pipeline, perception, soft robots and tactile sensing; underactuated, legged, optimal control; visual navigation | 2, 10–12, 14, 19, 21, 24, 26 |
| ETH Zurich | no fixed core list (students choose 36 ECTS with a tutor, [study guide](https://ethz.ch/content/dam/ethz/special-interest/mavt/department-dam/studium/master-programs/documents/web-rsc-studyguide.pdf)); offerings seen include [Robot Learning: From Fundamentals to Foundation Models](https://cvg.ethz.ch/lectures/Robot-Learning/), Autonomous Mobile Robots, [Programming for Robotics (ROS)](https://rsl.ethz.ch/education-students/lectures/ros.html), [Real World Robotics](https://www.rwr.ethz.ch/) | 2, 14, 19, 20, 22, capstone |
| NPTEL, IIT Madras [Introduction to Robotics](https://archive.nptel.ac.in/content/syllabus_pdf/107106090.pdf) | kinematics, actuators, sensors, control, perception, planning, SLAM, RL | 3, 6, 9, 13–15, 19 |
| NPTEL, IIT Kanpur [Introduction](https://archive.nptel.ac.in/content/syllabus_pdf/112104298.pdf) and [Advanced Robotics](https://archive.nptel.ac.in/content/syllabus_pdf/112104316.pdf) | manipulator kinematics to programming; grasping, walking, biped balance | 4, 6, 7, 9, 15, 21, 24, 28 |
| NPTEL, IIT Madras and Palakkad [Wheeled Mobile Robots](https://archive.nptel.ac.in/content/syllabus_pdf/112106298.pdf) | locomotion, kinematics, dynamics, sensors, SLAM, planning, swarms | 14, 15, 17, 22 |
| NPTEL, other courses listed for 2026 | industrial robotics, microrobotics, AI in robotics, perception for autonomous systems, control engineering for robotics, cognitive robotics | 8, 12, 16, 18, 26, 28 |
| IIT M.Tech programmes | [IIT Hyderabad](https://mae.iith.ac.in/grad-ris.html) electives: soft, marine, underactuated; [IIT Delhi](https://robotics.iitd.ac.in/academics/mtech): kinematics and dynamics, vision, control; [IIT Madras dual degree](https://ed.iitm.ac.in/site_resources/programs/docs/IDDD_Robotics_2025.pdf): mechanics, control, field robotics, motion planning | 6, 7, 9, 10, 12, 15, 25, 26 |
| **GATE 2027 Robotics and Automation**, a new paper ([official syllabus](https://gate2027.iitm.ac.in/static/doc/GATE2027_Syllabus/RA_GATE2027_Syllabus.pdf)) | engineering mathematics; mechatronics, programming, data structures; robotics, kinematics, PLCs and CNC; optional electrical (embedded, signals, control) or mechanical (materials, dynamics, design) | 1–4, 6, 8, 28 |

### 3.3 Springer Handbook of Robotics

The second edition's parts (Foundations; Design; Sensing and Perception; Manipulation and Interfaces; Moving in the Environment;
Robots at Work; and a seventh part whose title the search did not show) are all represented
([publisher page](https://link.springer.com/referencework/10.1007/978-3-319-32552-1)).

## 4. Limits of the survey

* Carnegie Mellon's curriculum pages did not render and its checklist PDF looped; its entry rests on search summaries of
  [ri.cmu.edu](https://www.ri.cmu.edu/education/academic-programs/master-of-science-robotics/curriculum/) and older handbooks.
* Full module lists were not obtained for EPFL, TUM, KTH, Penn, Michigan or IISc. IIT Delhi and IIT Madras M.Tech lists are partial
  (certificate error and a missing file on direct fetch).
* The NPTEL catalogue page did not render; four syllabus PDFs were read, the other NPTEL courses are known by title only.
* Chapter outlines are this proposal's design, informed by the sources. They are not copied from any one syllabus.
* Foundation models change monthly and secondary sources disagree on versions. Subject 20 should teach methods, carry a
  "last reviewed" date and verify every model claim against the paper or repository. A recent entry point is a
  [vision-language-action life-cycle survey](https://arxiv.org/abs/2611.18372).
* Current software baseline: [ROS 2 Lyrical Luth](https://github.com/ros2/ros2/releases) is the long-term-support release (May 2026);
  for [Isaac Lab](https://docs.nvidia.com/isaaclab/references/release-notes), search results disagreed on whether 3.0 is final or beta,
  so check before pinning versions.

## 5. State of the repository today

**Assets to keep:** notebooks generated from text sources, an automated notebook checker, a tested library, real robot models from
MuJoCo Menagerie, and the mathematics primer.

**Problems to fix during the rebuild:**

1. **Uneven depth.** 25 notebooks have 2,200–5,900 words, with interactive explorers in 20 and animations in 21. The other 17 (the most
   recent ones) have 1,000–1,650 words and neither. They do not meet the standard and need rewriting.
2. **Six dead links in the top-level [README](../README.md)** to chapter folders that do not exist, including RMC 6.
3. **Library code without notebooks** (teleoperation, sensing, visual servoing, mobile, underactuated and others). It maps into
   subjects above.
4. **147 files show as modified** only because of line endings.
5. The Baxter and NAO case-study source was overwritten in commit `2148bc5`; the original is in commit `00ffabf`.

## 6. How the rebuild would run

| Phase | Work |
|:--|:--|
| 0 | New folder layout by stream and subject; move existing content without loss; fix links; normalise line endings; write one exemplar notebook as the quality bar; coverage tracker |
| 1 | Subjects 6–11, including 14 of the 17 thin notebooks |
| 2 | Subjects 1, 2, 5 (mathematics, software, simulation), which later phases need |
| 3 | Subjects 12–17 (perception, planning), including the thin Cartesian-path notebook |
| 4 | Subjects 18–20 (learning, foundation models) |
| 5 | Subjects 21–26 (platforms) |
| 6 | Subjects 3, 4, 27–30, capstone projects |

**Quality bar for every notebook:** textbook prose and derivations, figures, an interactive explorer or animation, worked examples and
exercises recomputed in code, sources cited, executed from a clean state and passing the checker.

**Size and compute.** This is many work sessions, published subject by subject. At the present average of about 0.38 MB per notebook
with figures, the full set is about 130 MB. This machine has an RTX 4060 Laptop GPU (8 GB): enough for MuJoCo and small training runs,
not for training large vision-language-action models, so those would be taught with small models and published results.

## 7. Decisions for the owner

1. **Subject list:** confirm the 30, or add, remove, merge or rename.
2. **Size:** full edition (about 330 notebooks) or a compact first edition of one notebook per chapter (roughly half).
3. **Order:** the phases above, or start with the subjects needed first (for example drones or foundation models).
4. **Course names:** keep MFoR and RMC as reading paths over subjects 6–11 (recommended), or drop them.
