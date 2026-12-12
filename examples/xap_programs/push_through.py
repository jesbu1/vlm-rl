"""A generic reference program: close the gripper, go 1.5x the object-to-goal offset behind the object, then 1.5x past it (presses, slides, turns).
ML10 0.45 / 0.34, ML45 0.44 / 0.29 (training / held-out).

    python scripts/xap_evolve.py --eval_program examples/xap_programs/push_through.py --benchmark ML10 --out <dir>
"""
class Program:
    def set_task(self, instruction, obs, vision):
        self.goal = obs["goal"]["xyz"]
        self.o = obs["scene_graph"]["objects"][0]["xyz"]
        d = [self.goal[i] - self.o[i] for i in range(3)]
        self.plan = [{"control": "gripper", "value": -1},
                     {"control": "move", "xyz": [self.o[i] - 1.5 * d[i] for i in range(3)]},
                     {"control": "move", "xyz": [self.o[i] + 1.5 * d[i] for i in range(3)]}]
    def get_action(self):
        return self.plan.pop(0) if self.plan else {"control": "done"}
    def update_step(self, outcome, obs, vision):
        pass
