"""EchoMimic V1 on Modal (A100): audio-driven baseline and mesh-guided (pose-driven) runs.

Run from the project root with the .venv-modal environment, for example:
  .venv-modal/Scripts/python.exe -m modal run tools/modal/echomimic_app.py::setup
"""
import modal

REPO = "https://github.com/antgroup/echomimic.git"
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .run_commands(f"git clone --depth 1 {REPO} /echomimic")
    # The repository's requirements, with av unpinned (11.0.0 has no Python 3.11
    # wheel), gradio dropped, and hub/numpy held at versions diffusers 0.24 accepts.
    .pip_install("torch==2.2.2", "torchvision==0.17.2", "torchaudio==2.2.2", "mediapipe", "transformers==4.38.2",
                 "diffusers==0.24.0", "huggingface_hub==0.25.2", "numpy<2", "torchmetrics", "torchtyping", "tqdm",
                 "ffmpeg-python==0.2.0", "facenet_pytorch==2.5.0", "moviepy==1.0.3", "einops==0.4.1",
                 "omegaconf==2.3.0", "opencv-python-headless", "av", "accelerate")
)
weights = modal.Volume.from_name("echomimic-weights", create_if_missing=True)
app = modal.App("echomimic-portrait", image=image)


@app.function(volumes={"/weights": weights}, timeout=3600)
def setup():
    import os
    import subprocess
    from huggingface_hub import snapshot_download
    if not os.path.exists("/weights/denoising_unet.pth"):
        snapshot_download("BadToBest/EchoMimic", local_dir="/weights")
        weights.commit()
    print(subprocess.run("cd /echomimic && git log -1 --format=%H%n%cd && ls && ls configs configs/prompts && pip freeze | grep -i -E 'torch|diffusers|transformers|mediapipe|xformers'",
                         shell=True, capture_output=True, text=True).stdout)
    print(subprocess.run("ls -la /weights /weights/audio_processor 2>&1 | head -60; du -sh /weights", shell=True, capture_output=True, text=True).stdout)
    for name in ("configs/prompts/animation.yaml", "configs/prompts/animation_pose.yaml"):
        print("=====", name)
        print(open(f"/echomimic/{name}").read())
    for name in ("infer_audio2vid.py", "infer_audio2vid_pose.py"):
        print("=====", name)
        print(subprocess.run(f"grep -n -E 'add_argument|pose_dir|pkl|test_cases|save_videos|fps|def |L =|context' /echomimic/{name} | head -90",
                             shell=True, capture_output=True, text=True).stdout)
    print(subprocess.run("ls /echomimic/assets /echomimic/assets/* | head -60; ls /echomimic/*.py /echomimic/src/utils", shell=True, capture_output=True, text=True).stdout)


@app.function(volumes={"/weights": weights}, gpu="A10G", timeout=1800)
def audio2vid(image: bytes, audio: bytes, steps: int = 30, cfg: float = 2.5, seed: int = 420, fps: int = 25,
              frames: int = 163) -> dict:
    """Audio-driven EchoMimic V1 at the repository's default sampler settings.

    The face crop is disabled (dilation ratio large enough that the crop
    rectangle clamps to the whole image) so the output keeps the source framing.
    """
    import glob
    import os
    import subprocess
    import time
    os.chdir("/echomimic")
    if not os.path.exists("pretrained_weights"):
        os.symlink("/weights", "pretrained_weights")
    os.makedirs("/job", exist_ok=True)
    open("/job/portrait.png", "wb").write(image)
    open("/job/audio.wav", "wb").write(audio)
    text = open("configs/prompts/animation.yaml").read().split("test_cases:")[0]
    open("/job/config.yaml", "w").write(text + 'test_cases:\n  "/job/portrait.png":\n    - "/job/audio.wav"\n')
    command = ["python", "-u", "infer_audio2vid.py", "--config", "/job/config.yaml", "-W", "512", "-H", "512",
               "-L", str(frames), "--steps", str(steps), "--cfg", str(cfg), "--seed", str(seed), "--fps", str(fps),
               "--facecrop_dilation_ratio", "10"]
    started = time.time()
    run = subprocess.run(command, capture_output=True, text=True)
    elapsed = time.time() - started
    videos = sorted(glob.glob("output/*/*/*_withaudio.mp4"))
    silent = sorted(set(glob.glob("output/*/*/*.mp4")) - set(videos))
    return dict(returncode=run.returncode, seconds=elapsed, command=command, stdout=run.stdout[-6000:],
                stderr=run.stderr[-6000:], video=open(videos[-1], "rb").read() if videos else None,
                silent=open(silent[-1], "rb").read() if silent else None)


@app.local_entrypoint()
def render(source: str = "runs/hallo2-comparison-input-001/portrait.png",
           audio: str = "runs/hallo2-comparison-input-001/driving_audio.wav",
           output: str = "runs/echomimic-modal-v1", steps: int = 30, cfg: float = 2.5, seed: int = 420):
    import json
    from pathlib import Path
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    result = audio2vid.remote(Path(source).read_bytes(), Path(audio).read_bytes(), steps=steps, cfg=cfg, seed=seed)
    for key, name in (("video", "echomimic_v1_vermeer.mp4"), ("silent", "echomimic_v1_vermeer_silent.mp4")):
        data = result.pop(key)
        if data:
            (out / name).write_bytes(data)
    result.update(source=source, audio=audio, steps=steps, cfg=cfg, seed=seed, gpu="A10G", face_crop="disabled",
                  repository="antgroup/echomimic@c32b3a557003f84ead1483a2d2386035685d984d")
    (out / "run.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["returncode"], round(result["seconds"]), "s")
    print(result["stdout"][-1500:])
    print(result["stderr"][-2500:])
