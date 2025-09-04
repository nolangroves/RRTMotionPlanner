import mujoco
import numpy as np
from inverse_kinematics import qpos_from_site_pose
from scipy.spatial import KDTree 
from scipy.sparse import csr_matrix, csgraph

dt = 0.01
threshold = 0.01
INTERPOLATION_FREQ = 1000
MAX_DIF = 0.002

np.set_printoptions(precision=2, suppress=True)

class Controller:
    def __init__(self, environment) -> None:
        self.environment = environment
        self.end_effector = environment.end_effector
        print("Solving IK")

        target_q = self.target_from_pos(environment.target_pos + (0,0,0.1))
        target_grab = self.target_from_pos(environment.target_pos)
        target_grabbed = target_grab.copy()
        target_grab[7] = self.environment.open_value
        target_grabbed[7] = self.environment.close_value
        goal = self.target_from_pos(environment.goal_pos + environment.offset + (0,0,0.2))
        goal_release = goal.copy()
        goal2 = goal.copy()
        goal2[7] = self.environment.close_value
        goal_release[7] = self.environment.open_value

        print("Planning Path")

        planned_path = self.RRT_motion_planner(environment.start_q, target_q)
        planned_path2 = self.RRT_motion_planner(target_q, goal)
        naive_path = [environment.start_q, target_q]

        path_to_target = MotionPath(planned_path + [ target_grab], joints = list(range(7)))
        path_to_grab = MotionPath([target_grab, target_grabbed],  joints = [7], maxd=5)
        path_to_goal = MotionPath([target_grabbed] + planned_path2,  joints = list(range(7)))
        path_release = MotionPath([goal2, goal_release], joints=[7], maxd=5)
        self.planned_path = MotionPaths(path_to_target, path_to_grab, WaitPath(200), path_to_goal, path_release)


    def callback(self, m, d):
        """This function is called every timestep to update the control"""
        new_q = next(self.planned_path)
        
        if new_q is None:
            return
        joints = self.planned_path.joints
        d.ctrl[joints] = new_q[joints]
        
    def target_from_pos(self, pos):
        """Wrapper function for the IK solver"""
        environment = self.environment
        ik = qpos_from_site_pose(
            environment.model, environment.data, environment.end_effector, 
            pos, environment.target_orientation,
            rot_weight=2,
            max_steps=1000
            )
        if ik.success == False:
            raise RuntimeError("Could not solve IK")
        return ik.qpos
        
  
    def PRM_motion_planner(self,start_q, end_q):
        print(f"Planning from {start_q} to {end_q}")
        SAMPLE_POINTS = 1000
        k = 20
        points = self.environment.get_random_q(SAMPLE_POINTS-2)
        points = np.vstack([start_q, end_q, points])
        tree = KDTree(points)
        dd, ii = tree.query(points, k=range(1,k+1))
        adj_matrix = np.zeros((SAMPLE_POINTS, SAMPLE_POINTS))
        for i in range(SAMPLE_POINTS):
            adj_matrix[i, ii[i]] = dd[i]
        adj_matrix_masked = np.ma.masked_values(adj_matrix, 0)
        graph = csr_matrix(adj_matrix)

        # Solve shortest path and reconstruct
        dists,pred = csgraph.dijkstra(graph, indices=[0], return_predecessors=True)
        path = []
        index = 1
        while index != -9999:
            path.append(index)
            index = pred[0,index]
        path = path[::-1]

        print(f"Found {len(path)} point path")
        path_points = points[path, :]

        return path_points
    
    def RRT_motion_planner(self, start_q, end_q, epsilon = 0.3, threshold = 2):
        points = [start_q]
        edges = []
        while True:
            x_rand = self.environment.get_random_q(1)[0,:]
            nearest = None
            nearest_dist = None
            nearest_i = None
            for i, p in enumerate(points):
                dist = np.linalg.norm(x_rand - p)
                if nearest is None or dist < nearest_dist:
                    nearest = p
                    nearest_dist = dist
                    nearest_i = i
            r = x_rand-nearest
            rhat = r/np.linalg.norm(r)
            x_new = nearest + rhat * epsilon
            if self.environment.check_valid(x_new):
                points.append(x_new)
                new_i = len(points) -1
                edges.append((nearest_i, new_i))

                # If close enough to the goal, stop.
                if np.linalg.norm(end_q[self.environment.joints]-x_new[self.environment.joints]) < threshold:
                    points.append(end_q)
                    edges.append((new_i, new_i+1))
                    break

        path = [points[-1]]
        i = edges[-1][1]
        while i != 0:
            for e in edges:
                if e[1] == i:
                    i = e[0]
                    break
            path.append(points[i])
        
        print(f"Found {len(path)} point path with RRT")
        return path[::-1]



class MotionPath:
    """Class for storing a collection of configuration points and linearly interpolating between them"""
    def __init__(self, points, joints=slice(None), maxd=MAX_DIF) -> None:
        self.points = points
        self.joints = joints
        self.i = 0
        self.progress = 0
        self.step_size = 0
        self.diff = 0
        self.maxd = maxd

    def __next__(self):
        if self.i == len(self.points)-1:
            self.i += 1
            return self.points[-1]
        if self.i >= len(self.points):
            return None
        
        if self.progress == 0:
            self.current_point = self.points[self.i].copy()
            self.next_point = self.points[self.i+1].copy()
            self.diff = self.next_point - self.current_point
            step_num = np.max(np.abs(self.diff[self.joints]))/self.maxd
            if step_num <= 0.001:
                return None
            self.step_size = 1.0/step_num
            self.progress += self.step_size
            # print(f"Interpolating from {self.current_point} to {self.next_point} ({self.diff}) in ~{int(step_num)} steps")
            return self.current_point
        
        val = self.current_point + (self.diff * self.progress)
        # print(f"{self.progress:.2f} - {(self.diff * self.progress)} - {val}")
        self.progress += self.step_size

        if self.progress >= 1:
            self.progress = 0
            self.i += 1
        
        return val
    
    def __iter__(self):
        return self
    
class WaitPath:
    """Dummy motion path that just repeats the same control for n timesteps, acts as a wait"""
    def __init__(self,duration):
        self.duration = duration
        self.i = 0
        self.joints = []

    def __iter__(self):
        return self
    
    def __next__(self):
        if self.i <= self.duration:
            self.i += 1
            return np.zeros(1)
        else:
            return None
    
class MotionPaths:
    """Class for smoothly combining multiple motion paths together into one object"""
    def __init__(self, *paths) -> None:
        self.paths = paths
        self.i = 0

    def __iter__(self):
        return self
    
    def __next__(self):
        if self.i >= len(self.paths):
            return None
        val = next(self.paths[self.i])
        if val is None:
            self.i += 1
            if self.i >= len(self.paths):
                return None
            val = next(self.paths[self.i])
        self.joints = self.paths[self.i].joints
        return val

