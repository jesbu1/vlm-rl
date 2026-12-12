"""A generic reference program: close the gripper, go 4 cm behind the object (away from the goal, in x-y), lower to its height, push it to the goal.
ML10 0.36 / 0.53, ML45 0.40 / 0.44 (training / held-out).

    python scripts/xap_evolve.py --eval_program examples/xap_programs/push_behind.py --benchmark ML10 --out <dir>
"""
import math
class Program:
    def set_task(self, instruction, obs, vision):
        self.goal = obs["goal"]["xyz"]
        self.o = obs["scene_graph"]["objects"][0]["xyz"]
        dx, dy = self.goal[0] - self.o[0], self.goal[1] - self.o[1]
        n = math.hypot(dx, dy) or 1.0
        self.u = (dx / n, dy / n)
        b = [self.o[0] - 4 * self.u[0], self.o[1] - 4 * self.u[1]]
        self.plan = [{"control": "gripper", "value": -1},
                     {"control": "move", "xyz": [b[0], b[1], self.o[2] + 8]},
                     {"control": "move", "xyz": [b[0], b[1], self.o[2]]},
                     {"control": "move", "xyz": [self.goal[0] - 1.5 * self.u[0], self.goal[1] - 1.5 * self.u[1], self.o[2]]}]
    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "done"}
    def update_step(self, outcome, obs, vision):
        pass
