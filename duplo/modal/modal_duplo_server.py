"""DUPLO models on a Modal GPU (30 Nov), instead of the Google Cloud VM.

Same idea as the teacher's station-lite/docs/MODAL_DEPLOYMENT_GUIDE.md (modal_server.py): a Modal container runs
HIS server file station_lite_smolvla_right7_server.py, unchanged, with the checkpoint on a Modal Volume. Two
changes for us: two models (right + left, one GPU container each), and no laptop proxy (the robot has internet
now and calls the https URL directly).

    modal deploy "C:\\intern\\Lego Sorting\\modal\\modal_duplo_server.py"

URLs (printed by deploy): https://<workspace>--duplo-models-serve-right.modal.run  and  ...-serve-left.modal.run
A container starts on the first request (cold start ~1-2 min) and stops 10 min after the last one (no idle cost).

Volume layout (upload with `modal volume put duplo-models ...`, see duplo/docs/old/MODAL_30NOV.md):
    /duplo_right7_10k/pretrained_model/...     right model
    /duplo_left_10k/pretrained_model/...       left model (64 demos)
    /duplo_left84_10k/pretrained_model/...     left model with the middle strip (after training)
Which left model: DUPLO_LEFT_MODEL at deploy time (default duplo_left_10k). GPU: DUPLO_MODAL_GPU (default L4,
the VM's GPU; the teacher used T4).
"""
import json
import os
import subprocess
from pathlib import Path

import modal

SERVER_FILE = Path(__file__).resolve().parents[2] / "src" / "station_lite_smolvla_right7_server.py"   # the teacher's, unchanged (this repo)
RIGHT_MODEL = os.environ.get("DUPLO_RIGHT_MODEL", "duplo_right7_10k")
LEFT_MODEL = os.environ.get("DUPLO_LEFT_MODEL", "duplo_left_10k")
GPU = os.environ.get("DUPLO_MODAL_GPU", "L4")

image = (
    modal.Image.debian_slim(python_version="3.12")       # lerobot 0.7.0 needs Python >= 3.12 (3.11 build failed 30 Nov)
    .apt_install("git")
    # the VM server runs lerobot 0.7.0 (the server's own --expected-lerobot default): same version here
    .pip_install("lerobot[smolvla]==0.7.0", "pillow", "numpy")
    .env({"HF_HOME": "/data/hf_cache", "PYTHONUNBUFFERED": "1"})
    .add_local_file(str(SERVER_FILE), remote_path="/repo/station_lite_smolvla_right7_server.py")
)

app = modal.App("duplo-models")
volume = modal.Volume.from_name("duplo-models", create_if_missing=True)


def _prepare(ckpt_dir: Path) -> None:
    """The two fixes from the teacher's modal_server.py: drop pretrained_revision, point a relative tokenizer
    path at the real one."""
    cfg_path = ckpt_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        if "pretrained_revision" in cfg:
            del cfg["pretrained_revision"]
            cfg_path.write_text(json.dumps(cfg, indent=2))
    pre_path = ckpt_dir / "policy_preprocessor.json"
    if pre_path.exists():
        pre = json.loads(pre_path.read_text())
        local_tok = ckpt_dir / "tokenizer"
        target = str(local_tok) if local_tok.exists() else "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
        for step in pre.get("steps", []):
            c = step.get("config", {})
            if c.get("tokenizer_name") == "tokenizer":
                c["tokenizer_name"] = target
        pre_path.write_text(json.dumps(pre, indent=2))


def _start(model: str, port: int) -> None:
    ckpt = Path("/data") / model / "pretrained_model"
    if not ckpt.is_dir():
        raise RuntimeError(f"checkpoint not on the volume: {ckpt} (upload it: see duplo/docs/old/MODAL_30NOV.md)")
    _prepare(ckpt)
    # same arguments as start_models.sh on the VM (seed 42, fixed); online, so the SmolVLM backbone/tokenizer can
    # be fetched into /data/hf_cache the first time
    subprocess.Popen(["python3", "/repo/station_lite_smolvla_right7_server.py", "--checkpoint", str(ckpt),
                      "--host", "0.0.0.0", "--port", str(port), "--seed", "42", "--seed-mode", "fixed",
                      "--no-verify-env"], cwd="/repo")


@app.function(image=image, gpu=GPU, volumes={"/data": volume}, timeout=24 * 3600,
              scaledown_window=600, max_containers=1)
@modal.web_server(port=8011, startup_timeout=600)
def serve_right():
    _start(RIGHT_MODEL, 8011)


@app.function(image=image, gpu=GPU, volumes={"/data": volume}, timeout=24 * 3600,
              scaledown_window=600, max_containers=1)
@modal.web_server(port=8012, startup_timeout=600)
def serve_left():
    _start(LEFT_MODEL, 8012)
