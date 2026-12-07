# EchoMimic V1 ComfyUI low-VRAM pilot

## Run

- Device: NVIDIA RTX 2060 with 6 GB VRAM; Windows.
- Runner: ComfyUI with the `ComfyUI_EchoMimic` custom node, V1 `audio_drived` mode.
- Low-VRAM mode: enabled; the node uses Diffusers sequential CPU offload.
- Input: the same Vermeer portrait and 6.52-second driving audio used by the local mesh/SadTalker comparison.
- Canvas and timing: 512 × 512, 25 fps, 163 generated frames.
- Quick preview settings: CFG 2.5, seed 413813, 4 denoising steps.
- Output: `runs/echomimic-comfyui-v1/echomimic_v1_vermeer_quick4.mp4`.

The four-step run completed without a VRAM out-of-memory error. Sampling took
about 5 minutes 28 seconds. A normal 20-step run was started, then stopped
after its first step took about 82 seconds; completing it at that rate would
take roughly 25 minutes on this machine.

## Limitations

The four-step video is only a low-VRAM execution check. The face is badly
degraded at this step count, so this output is not suitable for a visual-quality
or brushstroke-preservation comparison against the mesh or SadTalker.

The ComfyUI node needed local compatibility work to run here: its old Lambda
Labs UNet URL returned 401, so the same base UNet files were sourced from the
EchoMimic author's Hugging Face repository; `accelerate` and an FFmpeg binary
were needed; and the node's sampler was adjusted to avoid moving a sequentially
offloaded pipeline back to CUDA. Its PyAV video writer also rejects the float
frame rate, so the generated frame batch was muxed with audio using FFmpeg.
These environment-only changes live under `.tools/` and are not part of the
project source. Model weights are not included in this repository.
