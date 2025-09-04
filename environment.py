import mujoco
import numpy as np
from robot_descriptions import panda_mj_description,xarm7_mj_description

# m = mujoco.MjModel.from_xml_path(panda_mj_description.MJCF_PATH)
models = {
    "panda": {
        "path": panda_mj_description.PACKAGE_PATH + '\\scene.xml',
        "offset": (0,0,0.11),
        "orientation": (0,1,0,0),
        "exclude":[7,8],
        "joints": [0,1,2,3,4,5,6],
        "endeffector": 'hand',
        "open_value": 255,
        "close_value": 0,
    },
    "xarm7": {
        "path": xarm7_mj_description.PACKAGE_PATH + '\\scene.xml',
        "offset": (0,0,0.170),
        "orientation": (0,1,0,0),
        "exclude":[7,8],
        "joints": [0,1,2,3,4,5,6],
        "endeffector": 'xarm_gripper_base_link',
        "open_value": 0,
        "close_value": 225,
    },
}

BOX_SIZE = 0.01
OBSTACLE_SIZE = 0.1
GOAL_SIZE = 0.1
NUM_OBSTACLES = 4

class Environment:
    def __init__(self, model_name = 'panda') -> None:
        self.rng = np.random.default_rng()
        if model_name not in models:
            raise ValueError(f"Unknown model type '{model_name}'")
        self.model_name = model_name
        self.end_effector = models[self.model_name]["endeffector"]
        self.target_orientation = models[self.model_name]["orientation"]
        self.joints = models[self.model_name]["joints"]
        self.open_value = models[self.model_name]["open_value"]
        self.close_value = models[self.model_name]["close_value"]
        self.offset = np.array(models[self.model_name]["offset"])

        print("Placing objects")
        self.box_pos = self._generate_box_position()
        self.target_pos = self.box_pos + self.offset

        goal = self.box_pos
        while np.linalg.norm(goal - self.box_pos) < 0.5:
            goal = self._generate_box_position(0)
        self.goal_pos = goal

        obstacles = []
        for i in range(NUM_OBSTACLES):
            pos = self._generate_box_position(OBSTACLE_SIZE)
            while any([np.linalg.norm(p[:2]-pos[:2]) < 2*OBSTACLE_SIZE for p in [self.box_pos, self.goal_pos] + obstacles]):
                pos = self._generate_box_position(OBSTACLE_SIZE)
            obstacles.append(pos)
        self.obstacles = obstacles

        self.model = self._compile()
        self.data = mujoco.MjData(self.model)

        self.cube_id = self.model.geom('box').id
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.start_q = self.data.qpos

    def _compile(self):
        """Add the required extra objects to the loaded configuration"""
        spec = mujoco.MjSpec.from_file(models[self.model_name]["path"])
        box_body = spec.worldbody.add_body(name='boxbody')
        box_body.add_geom(name='box',
                            type=mujoco.mjtGeom.mjGEOM_BOX,
                            rgba=[1, 0, 1, 1],
                            friction=[2,0.005,0.0001],
                            density=3000,
                            pos=self.box_pos,
                            size=[BOX_SIZE, BOX_SIZE, BOX_SIZE])
        box_body.add_freejoint()
        keyframe = spec.keys[0].qpos
        spec.keys[0].qpos = np.concat([keyframe, np.zeros(7)])
        spec.worldbody.add_site(name='target',
                            type=mujoco.mjtGeom.mjGEOM_BOX,
                            rgba=[0, 1, 0, 1],
                            pos=self.goal_pos,
                            size=[GOAL_SIZE, GOAL_SIZE, BOX_SIZE/4])
        for i,p in enumerate(self.obstacles):
            spec.worldbody.add_geom(name=f'obstacle{i}',
                            type=mujoco.mjtGeom.mjGEOM_BOX,
                            rgba=[1, 0, 0, 1],
                            pos=p,
                            size=[OBSTACLE_SIZE, OBSTACLE_SIZE, OBSTACLE_SIZE])
        m = spec.compile()
        return m
    
    def _generate_box_position(self, z=BOX_SIZE):
        pos = np.zeros(3)
        pos[:2] = self.rng.uniform(0.3, 0.6, 2) * np.sign(self.rng.uniform(-1,1,2))
        pos[2] = z
        return pos
    
    def check_valid(self, q):
        """Returns if a passed configuration vector is collision free"""
        temp_data = mujoco.MjData(self.model)
        temp_data.qpos[self.joints] = q.copy()[self.joints]
        mujoco.mj_step(self.model,temp_data)
        collisions = set([tuple(c) for c in temp_data.contact.geom if self.cube_id not in c])
        return len(collisions) == 0
    
    def limit_q(self, q):
        """Clamp joint q limits"""
        for i in range(len(q)):
            q[i] = max(self.model.jnt_range[i][0], 
                       min(q[i], self.model.jnt_range[i][1]))

    def get_random_q(self, n):
        """Produce n random valid configuration vectors"""
        q_size = len(self.start_q)
        new_q = np.zeros((n, q_size))
        for i in range(q_size):
            if i  in self.joints:
                a,b = self.model.jnt_range[i]
                new_q[:,i] = self.rng.uniform(a,b,n)
            else:
                new_q[:,i] = 0

        return new_q

                