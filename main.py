import time
import mujoco
import mujoco.viewer
import environment
import controller
from absl import logging


env = environment.Environment("panda")
ctrl = controller.Controller(env) 
m = env.model
d = env.data



with mujoco.viewer.launch_passive(m, d) as viewer:
  # Close the viewer automatically after 30 wall-seconds.
  start = time.time()
  while viewer.is_running() and time.time() - start < 300:
    step_start = time.time()

    # Step the physics and apply control
    mujoco.mj_step1(m,d)
    ctrl.callback(m,d)
    mujoco.mj_step2(m,d)

    # Pick up changes to the physics state, apply perturbations, update options from GUI.
    viewer.sync()

    # Rudimentary time keeping, will drift relative to wall clock.
    time_until_next_step = m.opt.timestep - (time.time() - step_start)
    if time_until_next_step > 0:
      time.sleep(time_until_next_step)