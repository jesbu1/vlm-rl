"""Metaworld skill library for the code-as-policy harness (vlmrl.harness.aspire_metaworld).

Written by the coding agent during ASPIRE's iterative-debugging loop on ML10's training tasks; each function was
validated in the simulator (evidence in its docstring). The file follows the program rules (only `import math`, no
underscore names): it is executed into every program's namespace before the program, so programs call these functions
directly. Primitives (move_to, move_by, open_gripper, close_gripper, get_observation, Vec3) are globals there.
"""
import math
