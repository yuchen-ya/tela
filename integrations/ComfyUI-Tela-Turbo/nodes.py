import base64
import json
import os
import shutil
import struct
import tempfile
import time
from typing import Any

import comfy.utils
import folder_paths

from .media_io import (
    load_mp4_to_comfy,
    load_png_bytes_to_tensor,
    save_audio_to_wav,
    save_image_tensor,
    save_video_frames_to_mp4,
)
from .server_manager import (
    check_health,
    ensure_server_running,
    free_tela_vram,
    http_request,
    json_request,
    unload_comfy_vram,
)

DEFAULT_SERVER_URL = "http://127.0.0.1:8765"

SPEED_PRESETS = [
    "极速 NVFP4 (W4A4 + FP4注意力 + Spark)",
    "均衡 NVFP4 (W4A4 + FP8注意力 + Spark)",
    "高画质 NVFP4A8 (W4A8 + FP8注意力 + Spark)",
    "原版精度 (INT8/BF16 + FP8注意力 + Spark)",
    "自定义 (仅用额外参数)",
]

LIGHTX2V_FL2V_8STEP_KNOTS = (
    "1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0"
)


def _parse_shift_video(shift_str: str) -> float:
    s = (shift_str or "").strip()
    if not s:
        return 12.0
    part = s.split("/", 1)[0].strip()
    try:
        v = float(part)
        return v if v > 0.0 else 12.0
    except ValueError:
        return 12.0


def _compute_comfy_beta_knots(steps: int, shift_video: float, alpha: float = 0.6, beta: float = 0.6) -> str:
    n = max(1, int(steps))
    try:
        import comfy.model_sampling as ms
        import comfy.samplers as cs

        sampling = ms.ModelSamplingAV()
        sampling.set_parameters(shift=float(shift_video), audio_shift=3.0)
        sigs = [float(x) for x in cs.beta_scheduler(sampling, n, alpha=alpha, beta=beta)]
    except Exception:
        import numpy as np
        import scipy.stats

        t_grid = np.arange(1, 1001, dtype=np.float64) / 1000.0
        table = (shift_video * t_grid) / (1.0 + (shift_video - 1.0) * t_grid)
        ts = 1.0 - np.linspace(0.0, 1.0, n, endpoint=False)
        ts = np.rint(scipy.stats.beta.ppf(ts, alpha, beta) * (len(table) - 1))
        sigs = []
        last_t = -1
        for t in ts:
            ti = int(t)
            if ti != last_t:
                sigs.append(float(table[ti]))
            last_t = ti
        sigs.append(0.0)

    # Guarantee strictly decreasing positive sigmas ending at 0.0 for Tela parse_knots
    dedup: list[float] = []
    for v in sigs:
        if not dedup or v < dedup[-1] - 1e-7:
            dedup.append(v)
    if dedup[-1] != 0.0:
        dedup.append(0.0)
    return ",".join(f"{v:.7g}" for v in dedup)


class _AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False


ANY_TYPE = _AnyType("*")


def _list_h3_checkpoints() -> list[str]:
    all_ckpts = folder_paths.get_filename_list("diffusion_models")
    h3 = [
        f
        for f in all_ckpts
        if any(k in f.lower() for k in ("minimax_h3", "minimax-h3", "viggle_remake", "h3_"))
        and f.lower().endswith(".safetensors")
    ]
    if not h3:
        h3 = [f for f in all_ckpts if f.lower().endswith(".safetensors")]
    # Put Pika 6 NVFP4 checkpoints at the very top
    h3.sort(
        key=lambda x: (
            0 if ("pika6" in x.lower() and "nvfp4" in x.lower()) else (1 if "nvfp4" in x.lower() else 2),
            x.lower(),
        )
    )
    return h3 or ["minimax_h3_ref2va_pika6_nvfp4.safetensors"]


def _list_loras() -> list[str]:
    loras = [f for f in folder_paths.get_filename_list("loras") if f.lower().endswith(".safetensors")]
    loras.sort(key=lambda x: (0 if ("h3" in x.lower() or "pika" in x.lower()) else 1, x.lower()))
    return ["none"] + loras


def _detect_checkpoint_format(ckpt_name: str) -> str:
    low = ckpt_name.lower()
    if "nvfp4" in low:
        return "nvfp4"
    if "int4" in low or "w4a4" in low or "w4a8" in low:
        return "int4"
    full_path = folder_paths.get_full_path("diffusion_models", ckpt_name)
    if full_path and os.path.isfile(full_path):
        try:
            with open(full_path, "rb") as fp:
                n = struct.unpack("<Q", fp.read(8))[0]
                if 0 < n < 32 * 1024 * 1024:
                    hdr = json.loads(fp.read(n))
                    fmt = str((hdr.get("__metadata__") or {}).get("format", "")).lower()
                    if fmt in ("nvfp4", "int4", "w4a4"):
                        return "nvfp4" if fmt == "nvfp4" else "int4"
        except Exception:
            pass
    if "int8" in low:
        return "int8"
    return "bf16"


def _build_quant_and_spark_options(
    checkpoint: str,
    speed_preset: str,
    spark_mode: str,
    spark_warmup: float,
    spark_topk: float,
) -> tuple[list[str], list[str]]:
    fmt = _detect_checkpoint_format(checkpoint)
    quant: list[str] = []
    opts: list[str] = []

    if speed_preset == SPEED_PRESETS[0]:
        if fmt == "nvfp4":
            quant = ["dit=nvfp4", "attn=fp4", "vae-video-dec=int8"]
        elif fmt == "int4":
            quant = ["dit=w4a8", "attn=fp4", "vae-video-dec=int8"]
        elif fmt == "int8":
            quant = ["dit=int8", "attn=fp4", "vae-video-dec=int8"]
        else:
            quant = ["dit=bf16", "attn=fp4", "vae-video-dec=int8"]
        eff_spark = "on" if spark_mode == "auto" else spark_mode
    elif speed_preset == SPEED_PRESETS[1]:
        if fmt == "nvfp4":
            quant = ["dit=nvfp4", "attn=fp8", "vae-video-dec=int8"]
        elif fmt == "int4":
            quant = ["dit=w4a8", "attn=fp8", "vae-video-dec=int8"]
        elif fmt == "int8":
            quant = ["dit=int8", "attn=fp8", "vae-video-dec=int8"]
        else:
            quant = ["dit=bf16", "attn=fp8", "vae-video-dec=int8"]
        eff_spark = "on" if spark_mode == "auto" else spark_mode
    elif speed_preset == SPEED_PRESETS[2]:
        if fmt == "nvfp4":
            quant = ["dit=nvfp4a8", "attn=fp8", "vae-video-dec=int8"]
        elif fmt == "int4":
            quant = ["dit=w4a8", "attn=fp8", "vae-video-dec=int8"]
        elif fmt == "int8":
            quant = ["dit=int8", "attn=fp8", "vae-video-dec=int8"]
        else:
            quant = ["dit=bf16", "attn=fp8", "vae-video-dec=int8"]
        eff_spark = "on" if spark_mode == "auto" else spark_mode
    elif speed_preset == SPEED_PRESETS[3]:
        if fmt == "nvfp4":
            quant = ["dit=nvfp4a8", "attn=fp8", "vae-video-dec=int8"]
        elif fmt == "int4":
            quant = ["dit=w4a8", "attn=fp8", "vae-video-dec=int8"]
        elif fmt == "int8":
            quant = ["dit=int8", "attn=fp8", "vae-video-dec=int8"]
        else:
            quant = ["dit=bf16", "attn=fp8", "vae-video-dec=int8"]
        eff_spark = "on" if spark_mode == "auto" else spark_mode
    else:
        eff_spark = spark_mode

    if eff_spark == "on":
        opts.append("spark=on")
        if spark_warmup >= 0.0:
            opts.append(f"spark-warmup={spark_warmup:.4g}")
        if spark_topk > 0.0:
            opts.append(f"spark-topk={spark_topk:.4g}")
    elif eff_spark == "off":
        opts.append("spark=off")

    return quant, opts


def _build_lora_options(checkpoint: str, lora_stack: list[dict] | None) -> list[str]:
    fmt = _detect_checkpoint_format(checkpoint)
    is_quantized_ckpt = fmt in ("nvfp4", "int4")
    opts = ["lora=none"]
    if not lora_stack:
        return opts

    for item in lora_stack:
        if not item.get("enabled", True):
            continue
        name = (item.get("lora_name") or "").strip()
        if not name or name.lower() == "none":
            continue
        strength = float(item.get("strength", 1.0))
        if abs(strength) < 1e-6:
            continue
        mode_raw = str(item.get("apply_mode", "auto")).lower()
        if mode_raw.startswith("auto"):
            mode = "branch" if is_quantized_ckpt else "fold"
        elif mode_raw in ("branch", "fold", "ref"):
            mode = mode_raw
        else:
            mode = "branch" if is_quantized_ckpt else "fold"

        # Pre-quantized NVFP4/INT4 checkpoints only allow :branch or :ref at runtime
        if is_quantized_ckpt and mode == "fold":
            mode = "branch"

        full = folder_paths.get_full_path("loras", name) or name
        if mode == "fold":
            opts.append(f"lora={full}:{strength:.4g}")
        else:
            opts.append(f"lora={full}:{strength:.4g}:{mode}")
    return opts


def _parse_extra_options(extra_options: str) -> list[str]:
    out: list[str] = []
    if not extra_options:
        return out
    for raw in extra_options.replace(";", "\n").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            out.append(line)
    return out


class TelaLoRAStack:
    @classmethod
    def INPUT_TYPES(cls):
        loras = _list_loras()
        return {
            "required": {
                "lora_1": (loras, {"default": "none"}),
                "strength_1": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05}),
                "lora_2": (loras, {"default": "none"}),
                "strength_2": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05}),
                "lora_3": (loras, {"default": "none"}),
                "strength_3": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05}),
                "apply_mode": (
                    ["auto (NVFP4用branch / INT8用fold)", "branch", "fold", "ref"],
                    {"default": "auto (NVFP4用branch / INT8用fold)"},
                ),
            },
            "optional": {
                "prev_stack": ("TELA_LORA_STACK",),
            },
        }

    RETURN_TYPES = ("TELA_LORA_STACK",)
    RETURN_NAMES = ("lora_stack",)
    FUNCTION = "append"
    CATEGORY = "Tela 极速版"

    def append(
        self,
        lora_1,
        strength_1,
        lora_2,
        strength_2,
        lora_3,
        strength_3,
        apply_mode,
        prev_stack=None,
    ):
        stack = list(prev_stack) if prev_stack else []
        for name, strength in ((lora_1, strength_1), (lora_2, strength_2), (lora_3, strength_3)):
            if name and name != "none" and abs(float(strength)) >= 1e-6:
                stack.append(
                    {
                        "lora_name": name,
                        "strength": float(strength),
                        "apply_mode": apply_mode,
                        "enabled": True,
                    }
                )
        return (stack,)


class TelaRefStack:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "split_batch": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "prev_refs": ("TELA_REF_STACK",),
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("TELA_REF_STACK",)
    RETURN_NAMES = ("ref_stack",)
    FUNCTION = "append"
    CATEGORY = "Tela 极速版"

    def append(self, split_batch=False, prev_refs=None, image_1=None, image_2=None, image_3=None, image_4=None):
        refs = list(prev_refs) if prev_refs else []
        for img in (image_1, image_2, image_3, image_4):
            if img is None:
                continue
            if split_batch and img.shape[0] > 1:
                for i in range(img.shape[0]):
                    refs.append(img[i : i + 1])
            else:
                refs.append(img[0:1])
        return (refs,)


class TelaFreeVRAM:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "any_in": (ANY_TYPE,),
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
                "unload_comfy_models": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = (ANY_TYPE,)
    RETURN_NAMES = ("any_out",)
    FUNCTION = "free"
    CATEGORY = "Tela 极速版"

    def free(self, any_in, server_url=DEFAULT_SERVER_URL, unload_comfy_models=False):
        free_tela_vram(server_url)
        if unload_comfy_models:
            unload_comfy_vram()
        return (any_in,)


class TelaH3Generate:
    @classmethod
    def INPUT_TYPES(cls):
        ckpts = _list_h3_checkpoints()
        return {
            "required": {
                "checkpoint": (ckpts, {"default": ckpts[0]}),
                "speed_preset": (SPEED_PRESETS, {"default": SPEED_PRESETS[0]}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1312, "min": 64, "max": 3840, "step": 32}),
                "height": ("INT", {"default": 736, "min": 64, "max": 3840, "step": 32}),
                "frames": ("INT", {"default": 107, "min": 5, "max": 1440, "step": 1}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
                "sampler": (["auto", "lcm", "euler", "piflow"], {"default": "auto"}),
                "scheduler": (["auto", "simple", "beta"], {"default": "auto"}),
                "shift": ("STRING", {"default": "12/3"}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": 42, "min": -1, "max": 0xFFFFFFFF}),
                "audio_mode": (["generate", "forced", "none"], {"default": "generate"}),
                "sheet_megapixels": ("FLOAT", {"default": 0.45, "min": 0.0, "max": 4.0, "step": 0.05}),
                "auto_free_vram": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "lora_stack": ("TELA_LORA_STACK",),
                "ref_stack": ("TELA_REF_STACK",),
                "ref_image": ("IMAGE",),
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
                "guide_video_frames": ("IMAGE",),
                "guide_video_path": ("STRING", {"default": ""}),
                "ref_audio": ("AUDIO",),
                "canvas_frames": ("IMAGE",),
                "canvas_video_path": ("STRING", {"default": ""}),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05}),
                "prompt_neg": ("STRING", {"multiline": True, "default": ""}),
                "knots": ("STRING", {"default": ""}),
                "pins": ("STRING", {"default": ""}),
                "keyframe_until": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "window_frames": ("INT", {"default": 0, "min": 0, "max": 600, "step": 1}),
                "window_overlap": ("INT", {"default": 22, "min": 0, "max": 200, "step": 1}),
                "window_blend": (["auto", "pin", "average"], {"default": "auto"}),
                "spark_mode": (["auto", "on", "off"], {"default": "auto"}),
                "spark_warmup": ("FLOAT", {"default": 0.16, "min": 0.0, "max": 1.0, "step": 0.02}),
                "spark_topk": ("FLOAT", {"default": 0.12, "min": 0.01, "max": 1.0, "step": 0.01}),
                "extra_options": ("STRING", {"multiline": True, "default": ""}),
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "FLOAT")
    RETURN_NAMES = ("images", "audio", "video_path", "fps")
    FUNCTION = "generate"
    CATEGORY = "Tela 极速版"

    def generate(
        self,
        checkpoint,
        speed_preset,
        prompt,
        width,
        height,
        frames,
        steps,
        sampler,
        scheduler,
        shift,
        cfg,
        seed,
        audio_mode,
        sheet_megapixels,
        auto_free_vram,
        lora_stack=None,
        ref_stack=None,
        ref_image=None,
        first_frame=None,
        last_frame=None,
        guide_video_frames=None,
        guide_video_path="",
        ref_audio=None,
        canvas_frames=None,
        canvas_video_path="",
        denoise=1.0,
        prompt_neg="",
        knots="",
        pins="",
        keyframe_until=0.0,
        window_frames=0,
        window_overlap=22,
        window_blend="auto",
        spark_mode="auto",
        spark_warmup=0.16,
        spark_topk=0.12,
        extra_options="",
        server_url=DEFAULT_SERVER_URL,
    ):
        if not (prompt or "").strip():
            raise RuntimeError("Tela H3 推理需要非空的 prompt 提示词。")

        # Free ComfyUI GPU allocations before handing GPU to Tela
        unload_comfy_vram()
        ensure_server_running(server_url, initial_checkpoint=checkpoint)

        tmp_dir = tempfile.mkdtemp(prefix="tela_comfy_", dir=folder_paths.get_temp_directory())
        base = server_url.rstrip("/")
        try:
            refs: list[str] = []
            ref_tensors = list(ref_stack) if ref_stack else []
            if ref_image is not None:
                ref_tensors.insert(0, ref_image[0:1])

            for idx, r_img in enumerate(ref_tensors):
                p = os.path.join(tmp_dir, f"ref_{idx:02d}.png")
                save_image_tensor(r_img, p, 0)
                refs.append(p)

            gpath = (guide_video_path or "").strip()
            if gpath and os.path.isfile(gpath):
                refs.append(gpath)
            elif guide_video_frames is not None:
                gp = os.path.join(tmp_dir, "guide.mp4")
                save_video_frames_to_mp4(guide_video_frames, gp, fps=24.0, audio=ref_audio)
                refs.append(gp)

            if ref_audio is not None and not (guide_video_frames is not None and not gpath):
                ap = os.path.join(tmp_dir, "ref_audio.wav")
                save_audio_to_wav(ref_audio, ap)
                refs.append(ap)

            eff_scheduler = (scheduler or "auto").strip().lower()
            eff_spark_warmup = float(spark_warmup)
            eff_spark_topk = float(spark_topk)
            eff_preset = speed_preset

            # Beta scheduler clusters early steps near sigma~0.99; keep first ~40% steps dense + FP8 attn
            # when the user leaves spark_mode on "auto", preventing premature sparse-attention object loss.
            if eff_scheduler == "beta" and spark_mode == "auto":
                eff_spark_warmup = max(eff_spark_warmup, 0.40)
                eff_spark_topk = max(eff_spark_topk, 0.18)
                if eff_preset == SPEED_PRESETS[0]:
                    eff_preset = SPEED_PRESETS[1]

            quant, opts = _build_quant_and_spark_options(
                checkpoint, eff_preset, spark_mode, eff_spark_warmup, eff_spark_topk
            )
            opts.extend(_build_lora_options(checkpoint, lora_stack))

            if sheet_megapixels > 0.0:
                opts.append(f"sheet-megapixels={sheet_megapixels:.4g}")

            # Schedule / sampler auto-matching
            ckpt_low = checkpoint.lower()
            lora_names_low = " ".join(
                (it.get("lora_name") or "").lower()
                for it in (lora_stack or [])
                if it.get("enabled", True)
            )
            is_fl2v_turbo8 = (
                "fl2va_turbo8" in ckpt_low
                or "fl2v_turbo_8step" in lora_names_low
            )
            is_pika6 = "pika" in ckpt_low or "pika" in lora_names_low

            knots_clean = (knots or "").strip()
            shift_clean = (shift or "").strip()
            eff_sampler = sampler
            eff_steps = int(steps)

            if eff_sampler == "auto":
                if is_fl2v_turbo8 and not knots_clean and eff_steps == 0 and eff_scheduler == "auto":
                    eff_sampler = "euler"
                    knots_clean = LIGHTX2V_FL2V_8STEP_KNOTS
                    if not shift_clean or shift_clean == "12/3":
                        shift_clean = "6/3"
                elif is_pika6 and not knots_clean and eff_steps == 0 and eff_scheduler == "auto":
                    eff_sampler = "lcm"
                elif eff_scheduler == "beta" or eff_steps > 0:
                    eff_sampler = "euler"
                else:
                    eff_sampler = "lcm"

            if not knots_clean and eff_scheduler == "beta":
                beta_steps = eff_steps if eff_steps > 0 else 18
                knots_clean = _compute_comfy_beta_knots(beta_steps, _parse_shift_video(shift_clean))
                eff_steps = 0
            elif not knots_clean and eff_scheduler == "simple" and eff_steps == 0:
                eff_steps = 18

            if shift_clean:
                opts.append(f"shift={shift_clean}")
            if knots_clean:
                opts.append(f"knots={knots_clean}")
                eff_steps = 0

            # First / last frames (mutually exclusive with refs/pins in Tela)
            first_path = ""
            last_path = ""
            if first_frame is not None and not refs:
                first_path = os.path.join(tmp_dir, "first_frame.png")
                save_image_tensor(first_frame, first_path, 0)
            if last_frame is not None and not refs:
                last_path = os.path.join(tmp_dir, "last_frame.png")
                save_image_tensor(last_frame, last_path, 0)

            # Canvas + denoise (Scheme 2 / V2V refine)
            cpath = (canvas_video_path or "").strip()
            if not cpath and canvas_frames is not None:
                cpath = os.path.join(tmp_dir, "canvas.mp4")
                save_video_frames_to_mp4(canvas_frames, cpath, fps=24.0)
            if cpath and os.path.isfile(cpath):
                opts.append(f"canvas={cpath}")
                opts.append(f"denoise={float(denoise):.4g}")

            opts.extend(_parse_extra_options(extra_options))

            payload: dict[str, Any] = {
                "model": checkpoint,
                "prompt": prompt,
                "width": int(width),
                "height": int(height),
                "frames": int(frames),
                "seed": int(seed),
                "audio": audio_mode,
                "sampler": eff_sampler,
                "cfg": float(cfg),
                "options": opts,
            }
            if quant:
                payload["quant"] = quant
            if eff_steps > 0:
                payload["steps"] = eff_steps
            if (prompt_neg or "").strip():
                payload["prompt_neg"] = prompt_neg
            if refs:
                payload["refs"] = refs
            if first_path:
                payload["first_frame"] = first_path
            if last_path:
                payload["last_frame"] = last_path
            if (pins or "").strip():
                payload["pins"] = pins.strip()
                if keyframe_until > 0.0:
                    payload["keyframe_until"] = float(keyframe_until)
            if int(window_frames) > 0:
                payload["window_frames"] = int(window_frames)
                payload["window_overlap"] = int(window_overlap)
                payload["window_blend"] = window_blend

            job = json_request(f"{base}/v1/videos", method="POST", payload=payload, timeout=120.0)
            job_id = job["id"]
            pbar = comfy.utils.ProgressBar(100)
            last_pct = 0
            out_dir = os.path.join(folder_paths.get_temp_directory(), "tela_outputs")
            os.makedirs(out_dir, exist_ok=True)
            out_mp4 = os.path.join(out_dir, f"{job_id}.mp4")

            try:
                while job.get("status") in ("queued", "in_progress"):
                    pct = int(job.get("progress") or 0)
                    if pct > last_pct:
                        pbar.update_absolute(pct, 100)
                        last_pct = pct
                    time.sleep(0.4)
                    job = json_request(f"{base}/v1/videos/{job_id}", timeout=30.0)
                if job.get("status") != "completed":
                    err = (job.get("error") or {}).get("message", "unknown error")
                    raise RuntimeError(f"Tela 视频生成失败 ({job_id}): {err}")
                pbar.update_absolute(100, 100)
                _, mp4_bytes = http_request(f"{base}/v1/videos/{job_id}/content", timeout=120.0)
                with open(out_mp4, "wb") as fp:
                    fp.write(mp4_bytes)
            finally:
                try:
                    http_request(f"{base}/v1/videos/{job_id}", method="DELETE", timeout=10.0)
                except Exception:
                    pass
                if auto_free_vram:
                    free_tela_vram(base)

            images, audio, fps = load_mp4_to_comfy(out_mp4)
            return (images, audio, out_mp4, float(fps))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class TelaImageGenerate:
    @classmethod
    def INPUT_TYPES(cls):
        ckpts = _list_h3_checkpoints()
        return {
            "required": {
                "checkpoint": (ckpts, {"default": ckpts[0]}),
                "speed_preset": (SPEED_PRESETS, {"default": SPEED_PRESETS[0]}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 4800, "step": 32}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 4800, "step": 32}),
                "steps": ("INT", {"default": 0, "min": 0, "max": 100, "step": 1}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "seed": ("INT", {"default": 42, "min": -1, "max": 0xFFFFFFFF}),
                "auto_free_vram": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "lora_stack": ("TELA_LORA_STACK",),
                "ref_stack": ("TELA_REF_STACK",),
                "ref_image": ("IMAGE",),
                "prompt_neg": ("STRING", {"multiline": True, "default": ""}),
                "extra_options": ("STRING", {"multiline": True, "default": ""}),
                "server_url": ("STRING", {"default": DEFAULT_SERVER_URL}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "generate"
    CATEGORY = "Tela 极速版"

    def generate(
        self,
        checkpoint,
        speed_preset,
        prompt,
        width,
        height,
        steps,
        cfg,
        seed,
        auto_free_vram,
        lora_stack=None,
        ref_stack=None,
        ref_image=None,
        prompt_neg="",
        extra_options="",
        server_url=DEFAULT_SERVER_URL,
    ):
        unload_comfy_vram()
        ensure_server_running(server_url, initial_checkpoint=checkpoint)

        tmp_dir = tempfile.mkdtemp(prefix="tela_img_", dir=folder_paths.get_temp_directory())
        base = server_url.rstrip("/")
        try:
            refs: list[str] = []
            ref_tensors = list(ref_stack) if ref_stack else []
            if ref_image is not None:
                ref_tensors.insert(0, ref_image[0:1])
            for idx, r_img in enumerate(ref_tensors):
                p = os.path.join(tmp_dir, f"ref_{idx:02d}.png")
                save_image_tensor(r_img, p, 0)
                refs.append(p)

            quant, opts = _build_quant_and_spark_options(checkpoint, speed_preset, "off", 0.0, 0.15)
            opts.extend(_build_lora_options(checkpoint, lora_stack))
            opts.extend(_parse_extra_options(extra_options))

            payload: dict[str, Any] = {
                "model": checkpoint,
                "prompt": prompt,
                "size": f"{int(width)}x{int(height)}",
                "seed": int(seed),
                "cfg": float(cfg),
                "response_format": "b64_json",
                "options": opts,
            }
            if quant:
                payload["quant"] = quant
            if int(steps) > 0:
                payload["steps"] = int(steps)
            if (prompt_neg or "").strip():
                payload["prompt_neg"] = prompt_neg
            if refs:
                payload["refs"] = refs

            endpoint = "/v1/images/edits" if refs else "/v1/images/generations"
            try:
                resp = json_request(base + endpoint, method="POST", payload=payload, timeout=600.0)
            finally:
                if auto_free_vram:
                    free_tela_vram(base)

            png_bytes = base64.b64decode(resp["data"][0]["b64_json"])
            return (load_png_bytes_to_tensor(png_bytes),)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


NODE_CLASS_MAPPINGS = {
    "TelaH3Generate": TelaH3Generate,
    "TelaImageGenerate": TelaImageGenerate,
    "TelaLoRAStack": TelaLoRAStack,
    "TelaRefStack": TelaRefStack,
    "TelaFreeVRAM": TelaFreeVRAM,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "TelaH3Generate": "Tela H3 极速推理引擎 (NVFP4)",
    "TelaImageGenerate": "Tela H3 极速出图/编辑 (NVFP4)",
    "TelaLoRAStack": "Tela LoRA 堆叠器 (任意叠加)",
    "TelaRefStack": "Tela 参考素材堆叠器 (多图/关键帧)",
    "TelaFreeVRAM": "Tela 释放显存",
}
