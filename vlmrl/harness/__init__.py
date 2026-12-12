"""Code-as-policy harnesses: a model writes a program against a primitive API, the harness runs it in the simulator.

* ``aspire_metaworld``: ASPIRE's program rules and primitive API on Metaworld (``env=metaworld_code``).
* ``xap_metaworld``: Metaworld as a benchmark of X-as-Policies (google-research/x-as-policies, the ``x_harness``
  package): facts, action contract, episode, perception, an optional base policy, and one-episode runs of a program
  (``env=xap_metaworld``).
* ``runner``: worker subprocesses that run X-as-Policies episodes in parallel under hard timeouts (a crashing or
  hanging program cannot take the trainer down).
"""
