"""NVIDIA Cosmos3-Edge as a world-action model on LIBERO (docs/environments/libero.md, *Cosmos3-Edge*).

* ``actions``: LIBERO hand poses -> the 10-D action rows of a trained Cosmos embodiment (the Franka / DROID domain);
* ``canvas``: the conditioning frame (camera views tiled as in the domain's training data) and its views back;
* ``metrics``: how much an imagined future depends on its actions (own-vs-other closeness, spread);
* ``model``: the diffusers pipeline (forward dynamics), loaded lazily.
"""
