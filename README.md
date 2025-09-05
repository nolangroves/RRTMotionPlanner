## Robotic Arm Motion Planning with RRT in MuJoCo

This project was built for a graduate course on Modelling and Control of Robots. It implements a basic motion planner using Rapidly-exploring Random Trees (RRT) and evaluates the plan in the MuJoCo simulator with a 7-DOF robotic arm (Franka Panda by default). The scenario randomizes a pick location, obstacles, and a goal, then plans and executes a sequence to pick-and-place the cube while avoiding collisions.




https://github.com/user-attachments/assets/eb5d2702-8bd0-49a1-b2a6-1ee0034286b4





### Features
- RRT-based configuration-space planner with collision checking in MuJoCo.
- Inverse kinematics solver adapted from dm_control to base MuJoCo Python API.
- Randomized environment generator with obstacles, target, and goal sites.
- Multi-phase motion: move to grasp, close gripper, move to goal, release.
- Supports multiple robots via `robot-descriptions` (Panda, xArm7 configured).

## Setup

MuJoCo requires some system packages and drivers. On Windows, install MuJoCo 3.2+ and ensure a working OpenGL context. Then install Python dependencies in a virtual environment.

Using requirements.txt (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Alternatively with Pipenv:

```powershell
pip install pipenv
pipenv install
pipenv shell
```

## Run the demo

```powershell
python main.py
```

This launches the MuJoCo viewer and runs for up to 5 minutes, stepping the physics and applying controls from the planner.

## Configuration

Key settings are defined in `environment.py`:
- Model selection: `Environment("panda")` or `Environment("xarm7")`.
- Obstacle and goal sizing: `BOX_SIZE`, `OBSTACLE_SIZE`, `GOAL_SIZE`, `NUM_OBSTACLES`.
- Joint sets, end-effector site, and gripper open/close values per robot.

Planner and motion parameters in `controller.py`:
- RRT: step `epsilon` and goal `threshold` in `RRT_motion_planner`.
- Interpolation granularity via `MAX_DIF` and per-path overrides.
- IK solver weights: `rot_weight`, `max_steps`, etc. in `target_from_pos`.

## Project structure

- `main.py` — Launches MuJoCo viewer and runs the control loop.
- `environment.py` — Builds randomized scenes and compiles the MuJoCo model.
- `controller.py` — IK, RRT planner, and multi-phase motion execution.
- `inverse_kinematics.py` — IK utilities adapted from dm_control.
- `requirements.txt` — Pinned Python dependencies.

## Acknowledgements

- Inverse kinematics functions are adapted from dm_control (Apache 2.0). See headers in `inverse_kinematics.py`.
- Robot MJCFs from `robot-descriptions` (Panda, xArm7).

## License

MIT — see `LICENSE`.

Note that if using the pipenv virtual environment, you may need to activate it with `pipenv shell` first.

Sometimes the Inverse Kinematics fails to converge; just run the program again to create a new random seed.
