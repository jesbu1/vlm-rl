"""AWS Batch (ECS) path: sweep sharding, the in-container job config / S3 sync, and the submit requests. No AWS calls."""
import importlib.util
import json
import os
import re

import pytest
import yaml

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sweep = _load("sweep")
entry = _load("job_entry")
batch = _load("batch_submit")

CFG = {"region": "us-east-1", "queue": "gpu-q", "ecr_repository": "me-vlm-rl", "job_role_arn": "arn:job",
       "execution_role_arn": "arn:exec", "s3_output": "s3://b/p/", "gpus": 4, "vcpus": 48, "memory_mib": 262144,
       "tags": {"owner": "me"}, "env": {"WANDB_BASE_URL": "https://x"}, "secret_env": ["WANDB_API_KEY"]}
SWEEP = "configs/sweeps/batch_small_fft.yaml"


def test_select_shards_partition_the_sweep():
    runs = [{"name": f"r{i}"} for i in range(7)]
    parts = [sweep.select(runs, f"{i}/3") for i in range(3)]
    assert sorted(r["name"] for p in parts for r in p) == sorted(r["name"] for r in runs)
    assert [r["name"] for r in parts[1]] == ["r1", "r4"]
    assert [r["name"] for r in sweep.select(runs, "", "r[25]")] == ["r2", "r5"]
    with pytest.raises(AssertionError):
        sweep.select(runs, "3/3")


def test_job_config_from_env_with_array_shard(tmp_path):
    env = {"VLMRL_SWEEP": SWEEP, "VLMRL_LANES": "2", "VLMRL_SHARDS": "4", "VLMRL_OVERRIDES": '["steps=2"]',
           "VLMRL_GROUP": "smoke", "VLMRL_S3_OUTPUT": "s3://b/p/job/", "AWS_BATCH_JOB_ARRAY_INDEX": "3"}
    hp = entry.job_config(str(tmp_path / "none.json"), env)
    assert hp == {"sweep": SWEEP, "lanes": 2, "shards": 4, "overrides": ["steps=2"], "group": "smoke",
                  "s3_output": "s3://b/p/job/", "shard": "3/4"}
    cmd = entry.sweep_command(hp, 4, "/scratch/runs", "/scratch/sync")
    assert cmd[2:] == [SWEEP, "--lanes", "2", "--gpus_per_lane", "2", "--out_root", "/scratch/runs", "--sync_root",
                       "/scratch/sync", "--group", "smoke", "--set", "steps=2", "--shard", "3/4"]
    one = entry.sweep_command({"sweep": SWEEP}, 1, "o", "s")       # 1-GPU machine: one shared lane
    assert one[3:7] == ["--lanes", "1", "--gpus_per_lane", "1"]
    # the SageMaker hyperparameters file wins over the environment
    p = tmp_path / "hp.json"
    p.write_text(json.dumps({"sweep": "other.yaml"}))
    assert entry.job_config(str(p), env) == {"sweep": "other.yaml"}
    assert "shard" not in entry.job_config(str(tmp_path / "none.json"), {"VLMRL_SWEEP": SWEEP})


def test_models_downloaded_are_only_this_shards():
    hp = {"sweep": SWEEP, "shards": 4, "shard": "1/4"}
    assert entry.models_in(os.path.join(ROOT, SWEEP), hp) == ["Qwen/Qwen3-VL-2B-Instruct", "openbmb/MiniCPM-V-4.6"]
    assert len(entry.models_in(os.path.join(ROOT, SWEEP), {"sweep": SWEEP})) == 4


def test_s3_syncer_restores_pushes_periodically_and_at_stop(tmp_path):
    calls = []
    s = entry.S3Syncer(str(tmp_path / "runs"), "s3://b/p/job", every=0.05, run=lambda cmd: calls.append(cmd) or 0)
    s.restore()
    assert calls[0][:5] == ["aws", "s3", "sync", "s3://b/p/job/", str(tmp_path / "runs")]
    s.start()
    import time
    time.sleep(0.3)
    s.stop()
    pushes = [c for c in calls[1:] if c[3] == str(tmp_path / "runs")]
    assert len(pushes) >= 2 and all(c[4] == "s3://b/p/job/" and "*.tmp" in c for c in pushes)


def test_job_definition_and_submit_request():
    jd = batch.job_definition(CFG, "acct.dkr.ecr/me-vlm-rl:abc")
    cp = jd["containerProperties"]
    assert jd["jobDefinitionName"] == "me-vlm-rl-gpu4" and cp["command"] == ["train"]
    assert {r["type"]: r["value"] for r in cp["resourceRequirements"]} == {"GPU": "4", "VCPU": "48", "MEMORY": "262144"}
    assert cp["linuxParameters"]["sharedMemorySize"] == 65536 and cp["jobRoleArn"] == "arn:job"
    req = batch.submit_request(CFG, "arn:jd:1", "job-1", SWEEP, 4, 2, "smoke", ["steps=2"], "", 2.0,
                               {"WANDB_API_KEY": "secret"})
    env = {e["name"]: e["value"] for e in req["containerOverrides"]["environment"]}
    assert env["VLMRL_SWEEP"] == SWEEP and env["VLMRL_SHARDS"] == "4" and env["VLMRL_LANES"] == "2"
    assert env["VLMRL_S3_OUTPUT"] == "s3://b/p/job-1/" and json.loads(env["VLMRL_OVERRIDES"]) == ["steps=2"]
    assert env["WANDB_BASE_URL"] == "https://x" and env["WANDB_API_KEY"] == "secret"
    assert req["arrayProperties"] == {"size": 4} and req["timeout"]["attemptDurationSeconds"] == 7200
    assert "arrayProperties" not in batch.submit_request(CFG, "a", "j", SWEEP, 1, 2, "", [], "", 1, {})
    shown = batch.redacted(req, ["WANDB_API_KEY"])
    assert "secret" not in json.dumps(shown) and env["WANDB_API_KEY"] == "secret"


def test_count_runs_and_default_shards():
    assert batch.count_runs(os.path.join(ROOT, SWEEP), [], "", "") == 8
    assert batch.count_runs(os.path.join(ROOT, SWEEP), [], "umaze", "") == 4


def test_example_batch_config_complete_and_generic():
    path = os.path.join(ROOT, "configs", "sagemaker", "example_batch.yaml")
    cfg = yaml.safe_load(open(path))
    assert all(cfg.get(k) for k in batch.REQUIRED)
    assert not re.search(r"\b\d{12}\b", open(path).read())


def test_shipped_small_fft_sweep():
    runs = sweep.expand(yaml.safe_load(open(os.path.join(ROOT, SWEEP))))
    assert len(runs) == 8 and all(r["cfg"].lora_rank == 0 and r["cfg"].fp32_master for r in runs)
    assert {r["cfg"].model for r in runs} == {"Qwen/Qwen3-VL-2B-Instruct", "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
                                              "openbmb/MiniCPM-V-4.6", "HuggingFaceTB/SmolVLM-256M-Instruct"}
    assert all(r["cfg"].env_kwargs["prompt_style"] == "simple" and r["cfg"].rollout_backend == "vllm" for r in runs)


def test_shared_gpu_lanes(monkeypatch, tmp_path):
    lanes = sweep.lanes_for(2, {"vllm_port": 9000}, gpus_per_lane=1)
    assert lanes == [{"train_gpu": 0, "vllm_gpu": 0, "vllm_port": 9000, "shared": True},
                     {"train_gpu": 1, "vllm_gpu": 1, "vllm_port": 9001, "shared": True}]
    runs = sweep.expand(yaml.safe_load(open(os.path.join(ROOT, SWEEP))), out_root=str(tmp_path))
    runs = [r for r in runs if "minicpm" in r["name"]][:1]
    seen = {}

    class P:
        pid = 0

        def poll(self):
            return None
    monkeypatch.setattr(sweep.subprocess, "Popen", lambda cmd, env, **kw: seen.update(server=(cmd, env)) or P())
    monkeypatch.setattr(sweep.subprocess, "call", lambda cmd, env, **kw: seen.update(train=(cmd, env)) or 0)
    monkeypatch.setattr(sweep, "wait_ready", lambda url, proc, **kw: None)
    monkeypatch.setattr(sweep, "stop_server", lambda proc: None)
    sweep.run_lane(runs, {"vllm_port": 9000, "vllm_gpu_util_shared": 0.25}, lanes[1], 1, str(tmp_path), "_shard0")
    assert seen["server"][0][3] == "1" and seen["server"][1]["GPU_UTIL"] == "0.25"
    assert seen["train"][1]["CUDA_VISIBLE_DEVICES"] == "1"
    assert (tmp_path / "vllm_MiniCPM-V-4.6_lane1_shard0_9001.log").exists()


def test_one_gpu_submit_request():
    req = batch.submit_request({**CFG, "gpus": 1}, "a", "j", SWEEP, 8, 1, "", [], "", 1, {}, gpus_per_lane=1)
    env = {e["name"]: e["value"] for e in req["containerOverrides"]["environment"]}
    assert env["VLMRL_GPUS_PER_LANE"] == "1" and env["VLMRL_LANES"] == "1" and req["arrayProperties"] == {"size": 8}
    jd = batch.job_definition({**CFG, "gpus": 1, "vcpus": 16, "memory_mib": 120000}, "img")
    assert jd["jobDefinitionName"] == "me-vlm-rl-gpu1"


def test_each_shard_syncs_only_its_own_runs():
    """Machines of one array job share an S3 prefix; a shard must never restore or upload another shard's runs."""
    hp = {"sweep": SWEEP, "shards": 4, "shard": "1/4", "group": "g"}
    paths = entry.own_paths(os.path.join(ROOT, SWEEP), hp)
    assert paths == ["g/policy=qwen3vl2b_full__env_kwargs.maze=medium/*",
                     "g/policy=minicpmv46_full__env_kwargs.maze=medium/*", "g/vllm_*_shard1_*"]
    other = set(entry.own_paths(os.path.join(ROOT, SWEEP), {**hp, "shard": "0/4"}))
    assert not other & set(paths)
    cmd = entry.s3_sync_command("/runs", "s3://b/p/", paths)
    assert cmd[cmd.index("--exclude"):cmd.index("--exclude") + 2] == ["--exclude", "*"]
    assert cmd[-2:] == ["--exclude", "*.tmp"] and cmd.count("--include") == 3
    assert "--include" not in entry.s3_sync_command("/runs", "s3://b/p/")


def test_queue_settings_override_machine_size():
    cfg = {**CFG, "queues": {"big": {"gpus": 8, "vcpus": 192}}}
    big = batch.sm.for_queue(cfg, "big")
    assert big["queue"] == "big" and big["gpus"] == 8 and big["vcpus"] == 192 and big["memory_mib"] == 262144
    assert batch.job_definition(big, "img")["jobDefinitionName"] == "me-vlm-rl-gpu8"


def test_host_scratch_is_mounted_at_the_entry_scratch_path():
    cp = batch.job_definition({**CFG, "host_scratch": "/scratch"}, "img")["containerProperties"]
    assert cp["volumes"] == [{"name": "scratch", "host": {"sourcePath": "/scratch"}}]
    assert cp["mountPoints"] == [{"sourceVolume": "scratch", "containerPath": "/opt/ml/scratch"}]
    assert "/opt/ml/scratch" in entry.pick_scratch.__defaults__[0]
    assert "volumes" not in batch.job_definition(CFG, "img")["containerProperties"]


def test_free_port_base_returns_consecutive_free_ports():
    import random
    import socket
    base = entry.free_port_base(3, rng=random.Random(0))
    assert base + 3 <= 32768                       # below the ephemeral range vLLM's internal sockets draw from
    for p in range(base, base + 3):
        s = socket.socket()
        s.bind(("127.0.0.1", p))
        s.close()
    cmd = entry.sweep_command({"sweep": SWEEP}, 4, "o", "s", vllm_port=base)
    assert cmd[-2:] == ["--vllm_port", str(base)]


def test_wait_ready_rejects_another_jobs_server(monkeypatch):
    """On a shared host the port may already serve another model; ours then exits -> clear error, not silence."""
    import io

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(sweep.urllib.request, "urlopen",
                        lambda url, timeout=5: Resp(json.dumps({"data": [{"id": "other/model"}]}).encode()))
    monkeypatch.setattr(sweep.time, "sleep", lambda s: None)

    class Exits:
        def __init__(self):
            self.n = 0

        def poll(self):
            self.n += 1
            return None if self.n < 3 else 1
    with pytest.raises(RuntimeError, match="port taken"):
        sweep.wait_ready("http://localhost:1", Exits(), model="google/gemma-4-E2B-it")

    class Alive:
        def poll(self):
            return None
    sweep.wait_ready("http://localhost:1", Alive(), model="other/model")   # the right model: returns


def test_four_gpu_lanes_split_trainer_and_server():
    lanes = sweep.lanes_for(2, {"vllm_port": 9000}, gpus_per_lane=4)
    assert lanes == [{"train_gpu": "0,1", "vllm_gpu": "2,3", "vllm_port": 9000},
                     {"train_gpu": "4,5", "vllm_gpu": "6,7", "vllm_port": 9001}]
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/sweeps/metaworld_pear.yaml")))
    assert "--tensor-parallel-size" in cfg["vllm_args"]["mit-han-lab/Qwen3.8-27B-PEAR"]
