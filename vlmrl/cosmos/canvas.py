"""The conditioning frame Cosmos3 sees, tiled from LIBERO camera renders, and the views cut back out of its output.

A layout places camera views on one canvas (sizes in pixels, multiples of 16 so that no content is lost to the VAE's
16-pixel grid: the pipeline crops its latents to the content and decodes ``content // 16 * 16`` pixels):

* ``droid``: DROID's ``concat_view`` (the domain's training layout): the wrist camera on top at full width, two
  third-person views below at half size (LIBERO's ``agentview`` and ``sideview``); 640 x 528;
* ``third``: the agentview alone (``third_person_view``), 832 x 480, exactly one of the 480-tier canvases (no padding).

Cameras are rendered at each slot's size directly (MuJoCo renders any aspect ratio with the camera's vertical field of
view), so nothing is cropped or stretched.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Slot:
    camera: str
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class Layout:
    name: str
    width: int
    height: int
    slots: tuple[Slot, ...]
    view_point: str                          # Cosmos3's caption framing for the layout
    resolution_tier: int = 480

    def slot(self, camera: str) -> Slot:
        return next(s for s in self.slots if s.camera == camera)

    @property
    def cameras(self) -> tuple[str, ...]:
        return tuple(s.camera for s in self.slots)


LAYOUTS = {
    "droid": Layout("droid", 640, 528, (Slot("robot0_eye_in_hand", 0, 0, 640, 352),
                                        Slot("agentview", 0, 352, 320, 176),
                                        Slot("sideview", 320, 352, 320, 176)), "concat_view"),
    "third": Layout("third", 832, 480, (Slot("agentview", 0, 0, 832, 480),), "third_person_view"),
}
VIEW_NAMES = {"robot0_eye_in_hand": "wrist", "agentview": "agentview", "sideview": "sideview"}


def compose(layout: Layout, views: dict[str, np.ndarray]) -> np.ndarray:
    """``views``: camera -> (h, w, 3) uint8 at the slot's size -> the (H, W, 3) canvas."""
    out = np.zeros((layout.height, layout.width, 3), np.uint8)
    for s in layout.slots:
        im = np.asarray(views[s.camera])
        assert im.shape[:2] == (s.h, s.w), (s.camera, im.shape, (s.h, s.w))
        out[s.y:s.y + s.h, s.x:s.x + s.w] = im
    return out


def split(layout: Layout, frame: np.ndarray) -> dict[str, np.ndarray]:
    """A generated (H', W', 3) frame (the canvas' content, top-left aligned; resized back to the canvas size if the
    pipeline returned another size) -> camera -> its view."""
    frame = np.asarray(frame)
    if frame.shape[:2] != (layout.height, layout.width):
        from PIL import Image
        frame = np.asarray(Image.fromarray(frame).resize((layout.width, layout.height), Image.BICUBIC))
    return {s.camera: frame[s.y:s.y + s.h, s.x:s.x + s.w] for s in layout.slots}
