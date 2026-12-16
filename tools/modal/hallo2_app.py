"""Hallo2 on Modal (A10G): audio-driven long-video inference at the repository defaults.

Run from the project root with the .venv-modal environment:
  .venv-modal/Scripts/python.exe -m modal run tools/modal/hallo2_app.py::setup
  .venv-modal/Scripts/python.exe -m modal run tools/modal/hallo2_app.py::render
  .venv-modal/Scripts/python.exe -m modal run tools/modal/hallo2_app.py::render --seed 7

The source image is prepared by tools/prepare_hallo2_input.py. The optional video
super-resolution stage (scripts/video_sr.py) is not run and its weights are not downloaded.
"""
import modal

REPO = "https://github.com/fudan-generative-vision/hallo2.git"
COMMIT = "58a9aa6c9f66817a6e084f3874cfc01ac24fed3e"
GPU = "A10G"
NVRTC = "/usr/local/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib"
image = (
    # The README asks for Python 3.10; Modal 1.7 no longer builds 3.10 images.
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "build-essential")
    .run_commands(f"git clone {REPO} /hallo2 && cd /hallo2 && git checkout {COMMIT}")
    # The README's install: torch 2.2.2 for CUDA 11.8, then requirements.txt. The lint
    # tools and gradio are dropped; pydub is imported by scripts/inference_long.py but
    # missing from requirements.txt.
    .run_commands(
        "pip install torch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cu118",
        # mediapipe 0.10.14 has no installable Python 3.11 build here; 0.10.15 is the nearest.
        "cd /hallo2 && grep -v -E '^(isort|pylint|pre-commit|gradio)' requirements.txt"
        " | sed 's/^mediapipe.*/mediapipe==0.10.15/' > /requirements.txt"
        " && pip install -r /requirements.txt pydub huggingface_hub"
        " --extra-index-url https://download.pytorch.org/whl/cu118",
        # cuDNN 8 dlopens the unversioned libnvrtc.so, which the pip CUDA 11.8 wheels
        # do not ship; without it the process aborts at the first convolution.
        f"cd {NVRTC} && ls && ln -s $(ls libnvrtc.so.* | head -1) libnvrtc.so",
    )
    .env({"LD_LIBRARY_PATH": NVRTC})
)
weights = modal.Volume.from_name("hallo2-weights", create_if_missing=True)
app = modal.App("hallo2-portrait", image=image)

SEED_LINE = "generator = torch.manual_seed(42)"


@app.function(volumes={"/weights": weights}, timeout=3600)
def setup():
    import os
    import subprocess
    from huggingface_hub import snapshot_download
    if not os.path.exists("/weights/hallo2/net.pth"):
        snapshot_download("fudan-generative-ai/hallo2", local_dir="/weights",
                          ignore_patterns=["CodeFormer/*", "facelib/*", "realesrgan/*", "hallo2/net_g.pth"])
        weights.commit()
    print(subprocess.run("cd /hallo2 && git log -1 --format=%H%n%cd && ls && ls configs/inference scripts && "
                         "pip freeze | grep -i -E 'torch|diffusers|transformers|mediapipe|xformers|onnx|numpy|"
                         "insightface|moviepy|audio-separator|huggingface|opencv'; du -sh /weights; "
                         "find /weights -type f -not -path '*/.cache/*' | sort; "
                         f"grep -n '{SEED_LINE}' scripts/inference_long.py",
                         shell=True, capture_output=True, text=True).stdout)


@app.function(volumes={"/weights": weights}, gpu=GPU, timeout=3600)
def audio2vid(image: bytes, audio: bytes, seed: int = 42) -> dict:
    """scripts/inference_long.py with configs/inference/long.yaml; only the three paths change.

    The script hard-codes torch.manual_seed(42); a copy with that one line reading
    the seed from the environment is run instead (identical at seed 42).
    """
    import glob
    import os
    import subprocess
    import time
    from omegaconf import OmegaConf
    os.chdir("/hallo2")
    if not os.path.exists("pretrained_models"):
        os.symlink("/weights", "pretrained_models")
    os.makedirs("/job", exist_ok=True)
    open("/job/portrait.png", "wb").write(image)
    open("/job/audio.wav", "wb").write(audio)
    config = OmegaConf.load("configs/inference/long.yaml")
    config.source_image, config.driving_audio, config.save_path = "/job/portrait.png", "/job/audio.wav", "/job/out"
    OmegaConf.save(config, "/job/long.yaml")
    script = open("scripts/inference_long.py").read()
    assert script.count(SEED_LINE) == 1
    open("scripts/inference_long_seed.py", "w").write(
        script.replace(SEED_LINE, 'generator = torch.manual_seed(int(os.environ["HALLO2_SEED"]))'))
    command = ["python", "-u", "scripts/inference_long_seed.py", "--config", "/job/long.yaml"]
    started = time.time()
    run = subprocess.run(command, capture_output=True, text=True, env=dict(os.environ, HALLO2_SEED=str(seed)))
    elapsed = time.time() - started

    def read(pattern):
        paths = sorted(glob.glob(pattern))
        return open(paths[-1], "rb").read() if paths else None

    def shell(text):
        return subprocess.run(text, shell=True, capture_output=True, text=True).stdout.strip()

    settings = OmegaConf.to_container(config)
    return dict(returncode=run.returncode, seconds=elapsed, command=command, seed=seed,
                settings={key: settings[key] for key in (
                    "weight_dtype", "data", "inference_steps", "cfg_scale", "use_mask", "mask_rate", "use_cut",
                    "face_expand_ratio", "pose_weight", "face_weight", "lip_weight", "enable_zero_snr",
                    "noise_scheduler_kwargs", "sampler")},
                repository="fudan-generative-vision/hallo2@" + shell("git rev-parse HEAD"),
                gpu_name=shell("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
                packages=shell("pip freeze | grep -i -E '^(torch|diffusers|transformers|xformers|onnxruntime|numpy)'"),
                face_detected="No faces detected" not in run.stdout,
                output_files=shell("cd /job/out && find . -type f | sort"),
                stdout=run.stdout[-6000:], stderr=run.stderr[-6000:],
                # seg_video: encoded once from the frames, AAC audio. merge_video: the
                # script's final file, a libx264 re-encode of the segment(s).
                video=read("/job/out/portrait/seg_video/*.mp4"), merged=read("/job/out/portrait/merge_video.mp4"),
                masks={os.path.basename(path): open(path, "rb").read()
                       for path in sorted(glob.glob("/job/out/portrait/*.png"))})


@app.local_entrypoint()
def render(source: str = "runs/hallo2-modal-v1/input/portrait.png",
           audio: str = "runs/hallo2-modal-v1/input/driving_audio.wav",
           output: str = "runs/hallo2-modal-v1", seed: int = 42, tag: str = ""):
    import json
    from pathlib import Path
    tag = tag or f"seed{seed}"
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    result = audio2vid.remote(Path(source).read_bytes(), Path(audio).read_bytes(), seed=seed)
    for key, name in (("video", f"hallo2_vermeer_{tag}.mp4"), ("merged", f"hallo2_vermeer_{tag}_merge_video.mp4")):
        data = result.pop(key)
        if data:
            (out / name).write_bytes(data)
    masks = result.pop("masks")
    if masks:
        (out / f"preprocess_{tag}").mkdir(exist_ok=True)
        for name, data in masks.items():
            (out / f"preprocess_{tag}" / name).write_bytes(data)
    result.update(source=source, audio=audio, tag=tag, gpu=GPU, super_resolution="not run",
                  seed_patch="scripts/inference_long.py hard-codes torch.manual_seed(42); the run uses a copy "
                             "whose only change is reading that seed from HALLO2_SEED")
    (out / f"run_{tag}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["returncode"], round(result["seconds"]), "s", "face detected:", result["face_detected"])
    print(result["stdout"][-1500:])
    print(result["stderr"][-2500:])
