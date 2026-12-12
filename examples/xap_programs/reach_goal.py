"""A generic reference program: move the hand to the goal.
ML10 0.18 / 0.31, ML45 0.26 / 0.03 (training / held-out).

    python scripts/xap_evolve.py --eval_program examples/xap_programs/reach_goal.py --benchmark ML10 --out <dir>
"""
class Program:
    def set_task(self, instruction, obs, vision):
        self.goal = obs["goal"]["xyz"]

    def get_action(self):
        return {"control": "move", "xyz": self.goal}

    def update_step(self, outcome, obs, vision):
        pass
