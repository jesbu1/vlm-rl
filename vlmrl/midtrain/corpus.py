"""The dataset-SFT corpus (``TrainConfig.sft``): collected LIBERO episodes (``scripts/midtrain_collect.py``) as
per-turn protocol samples, plus perception question-answer samples and general vision-language replay, mixed and
served to the trainer in random order.

* **Protocol samples** are exactly what the policy trains on in behaviour cloning and RL: the system prompt, every
  earlier turn's text (older images replaced by a placeholder, ``max_images``), the current frame and observation
  line, and the expert's reply (``LiberoTextInterface.expert_reply``: ``reason=motion`` writes the motion rationale
  from the scene facts, ``none`` the bare JSON move). One sample per turn, as ``rollout.to_samples`` makes them.
* **Perception samples** (``perception`` per protocol sample) ask about any collected frame (``vlmrl.midtrain.
  perception``), failed episodes' frames included: the facts are exact either way.
* **Replay samples** (``replay_frac`` of the whole corpus) are general vision-language conversations stored in the
  same shard format (``scripts/midtrain_replay.py``).

Shards: ``<name>.jsonl`` (episodes, or replay conversations) next to ``<name>.npz`` (``png`` + ``offsets``: every frame
as PNG bytes). Paths may be local directories or ``s3://`` prefixes (synced once into ``VLMRL_S3_CACHE`` or
``~/.cache/vlmrl_sft``). Every episode's task and demonstration are checked against the data rules
(``vlmrl.midtrain.tasks.check_allowed``) when the corpus is built.
"""
from __future__ import annotations

import collections
import glob
import hashlib
import io
import json
import os
from dataclasses import dataclass, field

import numpy as np

from vlmrl.midtrain.perception import KINDS, question


@dataclass
class CorpusConfig:
    episodes: list = field(default_factory=list)       # dirs / s3:// prefixes of collected episodes (protocol samples)
    tasks: list | None = None                           # keep only these tasks ("suite:ids" specs; default: all)
    reason: str = "motion"                              # the protocol's reason mode (motion | none | always | ...)
    success_only: bool = True                           # protocol samples from successful episodes only
    max_turn: int = 48                                  # turns per episode used
    weighting: str = "turn"                             # turn: every protocol turn weighs the same; episode: every
                                                        # episode does (a turn weighs mean length / its episode's
                                                        # length), as behaviour cloning's loss_agg=traj_mean
    recovery: float = 0.0                               # failed-grasp recovery samples per protocol sample, from failed
                                                        # episodes' turns after a missed grasp (vlmrl.midtrain.recovery)
    paraphrase: bool = False                            # motion rationales rewritten by an LLM where a check passed
                                                        # (scripts/midtrain_paraphrase.py's <shard>.para.jsonl)
    perception: float = 0.0                             # perception samples per protocol sample (M2)
    perception_episodes: list | None = None             # their episodes (default: ``episodes``)
    perception_kinds: list = field(default_factory=lambda: list(KINDS))
    replay: list = field(default_factory=list)          # dirs / s3:// prefixes of replay conversations (M3)
    replay_frac: float = 0.0                            # replay's share of the whole corpus
    interface: dict = field(default_factory=lambda: {"object_text": True})   # LiberoTextInterface kwargs
    max_images: int | None = 1                          # the protocol's context view (as TrainConfig's)
    max_frames: int | None = None
    seed: int = 0


def local_dir(uri: str) -> str:
    """A local directory for ``uri``: ``s3://`` prefixes are synced once into a cache (shared by runs on a node; a
    lock file serializes concurrent syncs)."""
    if not str(uri).startswith("s3://"):
        return uri
    import fcntl
    import subprocess
    root = os.environ.get("VLMRL_S3_CACHE") or os.path.expanduser("~/.cache/vlmrl_sft")
    dst = os.path.join(root, hashlib.sha1(uri.encode()).hexdigest()[:16])
    os.makedirs(root, exist_ok=True)
    with open(dst + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        if not os.path.exists(dst + ".done"):
            subprocess.run(["aws", "s3", "sync", "--only-show-errors", uri.rstrip("/") + "/", dst], check=True)
            open(dst + ".done", "w").close()
    return dst


class Shard:
    """One ``<name>.jsonl`` + ``<name>.npz`` pair: records, and frames decoded on demand."""

    def __init__(self, base: str):
        self.base = base
        with open(base + ".jsonl") as f:
            self.records = [json.loads(line) for line in f if line.strip()]
        self._png = self._off = None
        self.para: dict[int, list] = {}                 # record -> per-turn paraphrased rationale (or None)
        if os.path.exists(base + ".para.jsonl"):
            with open(base + ".para.jsonl") as f:
                for line in f:
                    if line.strip():
                        d = json.loads(line)
                        self.para[int(d["record"])] = d["para"]

    def frame(self, i: int) -> np.ndarray:
        from PIL import Image
        if self._png is None:
            with np.load(self.base + ".npz") as z:
                self._png, self._off = z["png"], z["offsets"]
        b = self._png[self._off[i]:self._off[i + 1]].tobytes()
        return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def load_shards(paths) -> list[Shard]:
    out = []
    for p in paths or []:
        d = local_dir(p)
        for j in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            if not j.endswith(".para.jsonl"):                # sidecars (paraphrases), not shards
                out.append(Shard(j[:-len(".jsonl")]))
    return out


_DUMMY = np.zeros((1, 1, 3), np.uint8)       # earlier turns' images: replaced by the context view's placeholder


class Corpus:
    """Items ``(kind, shard, record, turn, extra)`` over protocol / perception / replay samples; ``build(ids)`` makes
    the trainer's ``Sample``s (advantage +1: maximum likelihood on the replies)."""

    def __init__(self, cfg: CorpusConfig | dict):
        from vlmrl.envs.libero import LiberoTextInterface, parse_tasks
        from vlmrl.midtrain.tasks import check_allowed
        self.cfg = cfg = cfg if isinstance(cfg, CorpusConfig) else CorpusConfig(**cfg)
        self.interface = LiberoTextInterface(**{**cfg.interface, "reason": cfg.reason})
        keep = {f"{s}:{t}" for s, t in parse_tasks(cfg.tasks)} if cfg.tasks else None
        rng = np.random.default_rng(cfg.seed)
        self.shards: list[Shard] = []
        self.items: list[tuple] = []
        self.stats = collections.Counter()

        def episodes(paths):
            for sh in load_shards(paths):
                si = len(self.shards)
                self.shards.append(sh)
                for ri, r in enumerate(sh.records):
                    st = r["start"]
                    if keep is not None and st["env_name"] not in keep:
                        continue
                    check_allowed(st["suite"], st["task_id"], st.get("demo"))
                    yield si, ri, r

        proto, rec = [], []
        for si, ri, r in episodes(cfg.episodes):
            self.stats[f"episodes/{r.get('source', '?')}"] += 1
            if cfg.recovery > 0 and not r["success"]:
                from vlmrl.midtrain.recovery import missed_grasp_turns
                rec += [(si, ri, t, a.tolist()) for t, a in missed_grasp_turns(r) if t < cfg.max_turn]
            if cfg.success_only and not r["success"]:
                continue
            self.stats[f"episodes_used/{r.get('source', '?')}"] += 1
            n = min(len(r["turns"]), cfg.max_turn)
            for t in range(n):
                proto.append(("protocol", si, ri, t, n))
                self.stats[f"protocol/{r.get('source', '?')}/{r['start']['suite']}"] += 1
        assert cfg.weighting in ("turn", "episode"), cfg.weighting
        self.mean_len = len(proto) / max(1, sum(1 for it in proto if it[3] == 0))
        self.items += proto
        if rec:
            n = int(round(cfg.recovery * len(proto)))
            for j in rng.choice(len(rec), size=n, replace=n > len(rec)):
                si, ri, t, a = rec[int(j)]
                self.items.append(("recovery", si, ri, t, a))
            self.stats["recovery"] += n
            self.stats["recovery_candidates"] += len(rec)
        if cfg.perception > 0:
            frames = []
            src = cfg.perception_episodes if cfg.perception_episodes is not None else cfg.episodes
            for si, ri, r in episodes(src):
                frames += [(si, ri, t) for t in range(min(len(r["turns"]), cfg.max_turn))]
                if r.get("final"):
                    frames.append((si, ri, -1))
            n = int(round(cfg.perception * len(proto)))
            kinds = list(cfg.perception_kinds)
            for j in (rng.choice(len(frames), size=n, replace=n > len(frames)) if frames else []):
                si, ri, t = frames[int(j)]
                k = kinds[int(rng.integers(len(kinds)))]
                if k == "success" and rng.random() < 0.5:       # success frames are rare: ask on finals half the time
                    t = -1
                self.items.append(("perception", si, ri, t, k))
                self.stats[f"perception/{k}"] += 1
        if cfg.replay and cfg.replay_frac > 0:
            conv = []
            for sh in load_shards(cfg.replay):
                si = len(self.shards)
                self.shards.append(sh)
                conv += [(si, ri) for ri in range(len(sh.records))]
            n = int(round(cfg.replay_frac / (1 - cfg.replay_frac) * len(self.items))) if conv else 0
            for j in (rng.choice(len(conv), size=n, replace=n > len(conv)) if n else []):
                si, ri = conv[int(j)]
                self.items.append(("replay", si, ri, None, None))
            self.stats["replay"] += n
        self.stats["items"] = len(self.items)

    def __len__(self):
        return len(self.items)

    # -- samples
    def protocol_messages(self, sh: Shard, r: dict, t: int, ri: int | None = None, final_action=None) -> list[dict]:
        """The turn-``t`` sample of an episode; ``final_action``: the trained reply's move instead of the recorded
        one (a recovery label), its rationale from the same facts."""
        from vlmrl.rollout import context_view
        from vlmrl.types import Obs
        itf = self.interface
        msgs = [{"role": "system", "content": [{"type": "text", "text": itf.system_prompt(r["start"])}]}]
        for j in range(t + 1):
            tu = r["turns"][j]
            obs = Obs(image=sh.frame(tu["frame"]) if j == t else _DUMMY, state=np.asarray(tu["state"], np.float32),
                      extras=tu["extras"])
            msgs.append({"role": "user", "content": itf.observation_message(obs, j, None, False)})
            act = np.asarray(final_action if (j == t and final_action is not None) else tu["action"], float)
            para = (sh.para.get(ri) or [None] * (j + 1))[j] if self.cfg.paraphrase and ri is not None else None
            if final_action is not None and j == t:
                para = None
            reply = para + "\n" + itf.format_action(act) if para else itf.expert_reply(act, obs)
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": reply}]})
        return context_view(msgs[:-1], self.cfg.max_images, self.cfg.max_frames) + [msgs[-1]]

    def perception_messages(self, sh: Shard, r: dict, t: int, kind: str, rng) -> list[dict] | None:
        from PIL import Image
        rec = r["final"] if t < 0 else r["turns"][t]
        ex = rec["extras"]
        move = None if t < 0 else rec["action"]
        closed = float(ex["grip"]) > 0 if ex.get("grip") is not None else False
        qa = question(kind, ex["facts"], r["start"]["instruction"], move, closed, rng)
        if qa is None:
            return None
        img = Image.fromarray(sh.frame(rec["frame"]))
        return [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": qa[0]}]},
                {"role": "assistant", "content": [{"type": "text", "text": qa[1]}]}]

    def replay_messages(self, sh: Shard, r: dict) -> list[dict]:
        from PIL import Image
        out = []
        for m in r["messages"]:
            content = []
            for c in m["content"]:
                if c.get("type") == "image":
                    content.append({"type": "image", "image": Image.fromarray(sh.frame(int(c["frame"])))})
                else:
                    content.append({"type": "text", "text": c["text"]})
            out.append({"role": m["role"], "content": content})
        return out

    def messages(self, i: int, rng=None) -> list[dict] | None:
        kind, si, ri, t, extra = self.items[i]
        sh = self.shards[si]
        r = sh.records[ri]
        if kind == "protocol":
            return self.protocol_messages(sh, r, t, ri)
        if kind == "recovery":
            return self.protocol_messages(sh, r, t, ri, final_action=extra)
        if kind == "perception":
            return self.perception_messages(sh, r, t, extra, rng if rng is not None else np.random.default_rng(i))
        return self.replay_messages(sh, r)

    def build(self, ids, rng=None) -> list:
        """``Sample``s for items ``ids`` (each its own trajectory for ``loss_agg=traj_mean``); items that yield no
        sample (a perception kind with nothing to ask) are skipped."""
        from vlmrl.policy import Sample
        out = []
        for i in ids:
            m = self.messages(int(i), rng)
            if m is None:
                continue
            last = len(m) - 1
            assert m[last]["role"] == "assistant"
            kind, _, _, _, extra = self.items[int(i)]
            w = self.mean_len / extra if kind == "protocol" and self.cfg.weighting == "episode" and extra else 1.0
            out.append(Sample(m, [last], float(w), {"traj": f"sft{int(i)}", "group": int(i),
                                               "kind": self.items[int(i)][0]}))
        return out
