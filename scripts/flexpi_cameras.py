"""Export LIBERO's camera geometry (the agentview camera's pose and intrinsics, the wrist camera's pose on the hand)
for command maps (``vlmrl.flexpi.cond``), and check it: the hand projected into both cameras, drawn on the frames.

Runs in Flex-π's environment (the simulator). Writes ``--out`` (JSON: per suite, ``K`` at the render size and
``cam_to_world`` of the agentview camera in OpenCV axes, x right / y down / z forward; ``eef_to_wrist`` the wrist
camera's pose in the hand's frame) and ``<out>_check_<suite>.png`` (the agentview frame as the VLM sees it, upright,
after a few moves, with the hand's projection marked in red as a pixel of the upright image and in blue as one of the
raw, vertically flipped render: whichever sits on the gripper is the convention).
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", required=True)
    p.add_argument("--libero-root", default=None)
    p.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from vlmrl.flexpi.runtime import add_paths
    add_paths(a.repo, a.libero_root)
    from PIL import Image, ImageDraw
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix
    from robosuite.utils.transform_utils import quat2mat

    from vlmrl.flexpi.command import project
    from vlmrl.flexpi.libero_sim import eef, libero_task, settle
    out = {}
    for suite in a.suites:
        env, _, inits = libero_task(suite, 0)
        env.reset()
        obs = settle(env, env.set_init_state(inits[0]), 10)
        sim = env.env.sim
        rec, frames = {}, []
        for k, d in enumerate([np.zeros(3), np.array([0.06, 0.0, 0.0]), np.array([0.0, 0.06, -0.04])]):
            for _ in range(15 if k else 0):
                obs, _, _, _ = env.step([*(np.clip(d / 0.15, -1, 1)), 0, 0, 0, -1.0])
            K = get_camera_intrinsic_matrix(sim, "agentview", a.size, a.size)
            T = get_camera_extrinsic_matrix(sim, "agentview")
            Tw = get_camera_extrinsic_matrix(sim, "robot0_eye_in_hand")
            Te = np.eye(4)
            Te[:3, :3], Te[:3, 3] = quat2mat(obs["robot0_eef_quat"]), eef(obs)
            if k == 0:
                Kw = get_camera_intrinsic_matrix(sim, "robot0_eye_in_hand", a.size, a.size)
                rec = {"K": K.tolist(), "cam_to_world": T.tolist(), "K_wrist": Kw.tolist(),
                       "eef_to_wrist": (np.linalg.inv(Te) @ Tw).tolist(), "size": a.size}
            hand = eef(obs)
            uv = project(hand[None], K, T)[0]                 # raw render: row = v, col = u
            img = Image.fromarray(np.ascontiguousarray(obs["agentview_image"][::-1]))   # upright (the VLM's view)
            dr = ImageDraw.Draw(img)
            x, y = uv[0], uv[1]                                    # red: the pinhole's pixel in the upright image
            dr.ellipse([x - 4, y - 4, x + 4, y + 4], outline=(255, 0, 0))
            y2 = a.size - 1 - uv[1]                                # blue: the same in the raw (flipped) render
            dr.ellipse([x - 6, y2 - 6, x + 6, y2 + 6], outline=(0, 0, 255))
            frames.append(np.asarray(img))
            print(suite, k, "hand", hand.round(3).tolist(), "agentview pixel (u, v)", uv.round(1).tolist(), flush=True)
        out[suite] = rec
        Image.fromarray(np.concatenate(frames, 1)).save(f"{a.out}_check_{suite}.png")
        env.close()
    same = {s: float(np.abs(np.array(out[s]["cam_to_world"]) - np.array(out[a.suites[0]]["cam_to_world"])).max())
            for s in out}
    print("agentview pose difference to the first suite (max abs):", same)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
