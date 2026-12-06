import io
import os
import shutil
import subprocess
import wave

import av
import numpy as np
import torch
from PIL import Image


def save_image_tensor(image_tensor: torch.Tensor, path: str, frame_index: int = 0) -> str:
    arr = image_tensor[frame_index].detach().cpu().numpy()
    rgb = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(path, format="PNG")
    return path


def load_png_bytes_to_tensor(png_bytes: bytes) -> torch.Tensor:
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None, ...]


def save_audio_to_wav(audio: dict, path: str) -> str:
    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])
    wav = waveform[0].detach().cpu().float().numpy()  # [C, S]
    if wav.ndim == 1:
        wav = wav[None, :]
    if wav.shape[0] == 1:
        wav = np.repeat(wav, 2, axis=0)
    elif wav.shape[0] > 2:
        wav = wav[:2]
    pcm = (np.clip(wav.T, -1.0, 1.0) * 32767.0).round().astype(np.int16)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(pcm.shape[1])
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def save_video_frames_to_mp4(
    images: torch.Tensor,
    path: str,
    fps: float = 24.0,
    audio: dict | None = None,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n, h, w, _ = images.shape
    # libx264 requires even dimensions
    enc_w = w - (w % 2)
    enc_h = h - (h % 2)
    frames_u8 = (images[:, :enc_h, :enc_w, :3].detach().cpu().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)

    video_only = path if audio is None else path + ".video_only.mp4"
    fps_int = max(1, int(round(fps)))

    container = av.open(video_only, mode="w")
    try:
        stream = container.add_stream("libx264", rate=fps_int)
        stream.width = enc_w
        stream.height = enc_h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "12", "preset": "veryfast"}
        for i in range(n):
            frame = av.VideoFrame.from_ndarray(frames_u8[i], format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()

    if audio is not None:
        wav_path = path + ".audio.wav"
        save_audio_to_wav(audio, wav_path)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                video_only,
                "-i",
                wav_path,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                path,
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode != 0:
                shutil.move(video_only, path)
            else:
                try:
                    os.remove(video_only)
                except OSError:
                    pass
        else:
            shutil.move(video_only, path)
        try:
            os.remove(wav_path)
        except OSError:
            pass
    return path


def load_mp4_to_comfy(mp4_path: str) -> tuple[torch.Tensor, dict, float]:
    container = av.open(mp4_path)
    frames = []
    fps = 24.0
    audio_chunks = []
    audio_rate = 32000

    try:
        if container.streams.video:
            vstream = container.streams.video[0]
            if vstream.average_rate:
                fps = float(vstream.average_rate)
            for frame in container.decode(video=0):
                frames.append(frame.to_ndarray(format="rgb24"))

        if container.streams.audio:
            astream = container.streams.audio[0]
            audio_rate = int(astream.rate or 32000)
            container.seek(0)
            for aframe in container.decode(audio=0):
                arr = aframe.to_ndarray()
                # Convert packed/planar to float32 [C, S]
                if arr.dtype == np.int16:
                    arr = arr.astype(np.float32) / 32768.0
                elif arr.dtype == np.int32:
                    arr = arr.astype(np.float32) / 2147483648.0
                else:
                    arr = arr.astype(np.float32)

                if aframe.format.is_planar:
                    # shape is [C, S]
                    if arr.ndim == 1:
                        arr = arr[None, :]
                else:
                    # packed: shape is [1, S*C] or [S, C]
                    ch = aframe.layout.nb_channels
                    arr = arr.reshape(-1, ch).T
                audio_chunks.append(arr)
    finally:
        container.close()

    if not frames:
        raise RuntimeError(f"解码视频失败（0 帧）: {mp4_path}")

    video_np = np.stack(frames, axis=0).astype(np.float32) / 255.0
    video_tensor = torch.from_numpy(video_np)

    if audio_chunks:
        audio_np = np.concatenate(audio_chunks, axis=1)
        if audio_np.shape[0] == 1:
            audio_np = np.repeat(audio_np, 2, axis=0)
        waveform = torch.from_numpy(audio_np).unsqueeze(0).contiguous()
    else:
        n_samples = max(1, int(round(len(frames) / max(fps, 1.0) * audio_rate)))
        waveform = torch.zeros((1, 2, n_samples), dtype=torch.float32)

    audio_dict = {"waveform": waveform, "sample_rate": audio_rate}
    return video_tensor, audio_dict, fps
