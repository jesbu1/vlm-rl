"""A generic reference program (no per-task code): open, hover 10 cm above the task's object, descend to it, close, lift, carry it over the goal, lower it there.
ML10 0.70 / 0.61, ML45 0.54 / 0.50 (training / held-out).

    python scripts/xap_evolve.py --eval_program examples/xap_programs/grab_and_carry.py --benchmark ML10 --out <dir>
"""
class Program:
    def set_task(self, instruction, obs, vision):
        self.goal = obs["goal"]["xyz"]
        o = obs["scene_graph"]["objects"][0]["xyz"]
        self.plan = [{"control": "move", "xyz": [o[0], o[1], o[2] + 10], "gripper": 1},
                     {"control": "move", "xyz": [o[0], o[1], o[2] - 0.5]},
                     {"control": "gripper", "value": -1},
                     {"control": "move", "xyz": [o[0], o[1], o[2] + 10]},
                     {"control": "move", "xyz": [self.goal[0], self.goal[1], self.goal[2] + 10]},
                     {"control": "move", "xyz": self.goal}]

    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "move", "xyz": self.goal}

    def update_step(self, outcome, obs, vision):
        pass
