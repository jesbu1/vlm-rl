"""A small world-action model (WAM) for turn-level Metaworld: a policy and a learned simulator in one network.

``model`` (VAE + DiT), ``data`` (episode format, loader, collector), ``train`` (VAE / WAM / fine-tuning), ``adapter``
(``MetaWorldWAM``: the ``WorldActionModel`` protocol + ``predict_action``), ``eval`` (closed loop, frame prediction).
See docs/wam.md.
"""
