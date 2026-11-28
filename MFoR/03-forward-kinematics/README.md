# Chapter 3 — Forward Kinematics

*Mathematical Foundations of Robotics.* Follows Craig, *Introduction to Robotics*, Ch. 3. The scope follows the revised
[syllabus](../../SYLLABUS.md): the modified Denavit–Hartenberg convention, worked symbolic arms, and one industrial arm checked
against its simulator.

## Learning path and notebooks

| Notebook | Topics | Time | Prerequisites | Status |
|:--|:--|:--|:--|:--|
| [3.1 Link Parameters and Frame Assignment](3.1-link-parameters-and-frame-assignment.ipynb) | link length, twist, offset, joint angle; Craig's recipe; the link transform; standard vs modified convention; the recipe as an algorithm; UR5e joint axes in MuJoCo | about 3 h | [2.3](../02-spatial-descriptions-and-transformations/2.3-homogeneous-transformations.ipynb) | ✅ written |
| [3.2 Worked Manipulators: Symbolic Forward Kinematics](3.2-worked-manipulators.ipynb) | the modified D-H link transform in code; the planar two-link arm and the SCARA arm, symbolic and checked numerically | about 2 h | 3.1 | ✅ written |
| [3.3 One Industrial Arm: a D-H Model Checked Against the Simulator](3.3-one-industrial-arm.ipynb) | the UR5e modified D-H table; forward kinematics in code; checking the table against MuJoCo by rigid alignment (rms residual about 0.44 mm) | about 2 h | 3.2 | ✅ written |

![The four moves of the link transformation](assets/3.1-four-moves.gif)

## Where the textbooks cover this

| Topic | Craig | Spong et al. | Siciliano et al. |
|:--|:--|:--|:--|
| Link parameters, frame assignment, link transform | Ch. 3 | Ch. 3 | Ch. 2 |
| Worked arms and industrial kinematics | Ch. 3 | Ch. 3 | Ch. 2 |

## Scope

Not covered in this chapter, by design: the product of exponentials and screw axes (beyond Craig), and joint, actuator and
Cartesian space as a separate topic. The inverse problem is the subject of Chapter 4.

See the [syllabus](../../SYLLABUS.md) for the full plan and [docs/STYLE_GUIDE.md](../../docs/STYLE_GUIDE.md) for the format.
