import atexit
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

import folder_paths

_NODE_DIR = os.path.dirname(os.path.abspath(__file__))

_LOCK = threading.Lock()
_MANAGED_PROCS: dict[str, subprocess.Popen] = {}


def _read_local_config() -> dict:
    cfg_path = os.path.join(_NODE_DIR, "tela_local.json")
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def resolve_tela_binary() -> str:
    local_cfg = _read_local_config()
    repo_root = os.path.abspath(os.path.join(_NODE_DIR, "..", ".."))
    candidates = (
        os.environ.get("TELA_BIN", "").strip(),
        str(local_cfg.get("tela_bin", "")).strip(),
        os.path.join(repo_root, "build", "tela.exe"),
        os.path.join(repo_root, "build", "tela"),
        shutil.which("tela") or "",
        shutil.which("tela.exe") or "",
    )
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand
    raise RuntimeError(
        "未找到 tela 可执行文件。请设置环境变量 TELA_BIN，或在节点目录创建 tela_local.json "
        '（例如 {"tela_bin": "/path/to/tela.exe"}），或将 tela 加入 PATH。'
    )


def resolve_models_dir() -> str:
    env_dir = os.environ.get("TELA_MODELS", "").strip()
    if env_dir and os.path.isdir(env_dir):
        return env_dir
    return folder_paths.models_dir


def http_request(
    url: str,
    method: str = "GET",
    body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = 600.0,
) -> tuple[int, bytes]:
    headers = {}
    if content_type:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"tela serve HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"tela serve 无法连接 ({url}): {exc.reason}") from exc


def json_request(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
    timeout: float = 600.0,
) -> dict:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    _, data = http_request(
        url,
        method=method,
        body=raw,
        content_type="application/json" if raw is not None else None,
        timeout=timeout,
    )
    return json.loads(data.decode("utf-8"))


def check_health(server_url: str, timeout: float = 2.0) -> dict | None:
    try:
        data = json_request(f"{server_url.rstrip('/')}/health", timeout=timeout)
        if data.get("status") == "ok" or data.get("ok"):
            return data
    except Exception:
        return None
    return None


def free_tela_vram(server_url: str) -> dict | None:
    try:
        return json_request(f"{server_url.rstrip('/')}/free", method="POST", timeout=30.0)
    except Exception:
        return None


def unload_comfy_vram() -> None:
    try:
        import comfy.model_management as mm

        mm.unload_all_models()
        mm.soft_empty_cache()
    except Exception:
        pass


def _is_local_url(server_url: str) -> tuple[bool, str, int]:
    parsed = urlparse(server_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8765
    is_local = host in ("127.0.0.1", "localhost")
    return is_local, host, port


def ensure_server_running(server_url: str, initial_checkpoint: str = "") -> dict:
    base = server_url.rstrip("/")
    health = check_health(base, timeout=1.5)
    if health is not None:
        return health

    is_local, host, port = _is_local_url(base)
    if not is_local:
        raise RuntimeError(f"远程 tela serve 未响应: {base}/health")

    with _LOCK:
        health = check_health(base, timeout=1.5)
        if health is not None:
            return health

        old = _MANAGED_PROCS.get(base)
        if old is not None and old.poll() is None:
            try:
                old.terminate()
                old.wait(timeout=5)
            except Exception:
                pass

        unload_comfy_vram()
        tela_bin = resolve_tela_binary()
        models_dir = resolve_models_dir()

        cmd = [
            tela_bin,
            "serve",
            "--models",
            models_dir,
            "--listen",
            f"127.0.0.1:{port}",
            "--preload-codecs",
            "off",
            "--lora",
            "none",
        ]
        if initial_checkpoint:
            cmd.extend(["--checkpoint", initial_checkpoint])

        log_dir = folder_paths.get_temp_directory()
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f"tela_serve_{port}.log")
        log_fp = open(log_path, "ab")
        log_fp.write(f"\n=== Starting tela serve: {' '.join(cmd)} ===\n".encode("utf-8"))
        log_fp.flush()

        creationflags = 0
        if os.name == "nt":
            creationflags = subprocess.CREATE_NO_WINDOW

        env = os.environ.copy()
        env.setdefault("TELA_MODELS", models_dir)
        proc = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=creationflags,
        )
        _MANAGED_PROCS[base] = proc

        deadline = time.time() + 180.0
        while time.time() < deadline:
            if proc.poll() is not None:
                log_fp.close()
                tail = ""
                try:
                    with open(log_path, "r", encoding="utf-8", errors="replace") as rf:
                        tail = rf.read()[-2000:]
                except Exception:
                    pass
                raise RuntimeError(
                    f"自动启动 tela serve 失败 (exit={proc.returncode})。\n日志 ({log_path}):\n{tail}"
                )
            health = check_health(base, timeout=1.5)
            if health is not None:
                return health
            time.sleep(0.5)

        raise RuntimeError(f"等待 tela serve 启动超时 (180s)。请查看日志: {log_path}")


def _cleanup_managed_servers() -> None:
    with _LOCK:
        for proc in _MANAGED_PROCS.values():
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
        _MANAGED_PROCS.clear()


atexit.register(_cleanup_managed_servers)
