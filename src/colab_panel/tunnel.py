"""Managed HTTPS tunnel controller (Cloudflare Quick Tunnel with automatic localhost.run SSH fallback)."""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
from typing import Any

from .config import AppConfig
from .gateway import GatewayService

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
LHR_LIFE_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.lhr\.life")


class TunnelManager:
    """Starts and stops the local gateway + managed public HTTPS tunnel together."""

    def __init__(self, config: AppConfig, gateway: GatewayService) -> None:
        self.config = config
        self.gateway = gateway
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._reader_thread: threading.Thread | None = None
        self._url_ready = threading.Event()
        self._public_url: str | None = None
        self._provider: str | None = None  # cloudflared | localhost_run
        self._state: str = "closed"  # closed | starting | open | error
        self._error: str | None = None
        self._started_at: int | None = None

    @staticmethod
    def _find_cloudflared() -> str | None:
        found = shutil.which("cloudflared")
        if found:
            return found
        fallback = r"C:\Program Files (x86)\cloudflared\cloudflared.exe"
        if shutil.which(fallback):
            return fallback
        return None

    @staticmethod
    def _find_ssh() -> str | None:
        found = shutil.which("ssh")
        if found:
            return found
        fallback = r"C:\Windows\System32\OpenSSH\ssh.exe"
        if shutil.which(fallback):
            return fallback
        return None

    def open_channel(self, timeout_seconds: float = 20.0, provider: str = "auto") -> dict[str, Any]:
        """Start the local OpenAI gateway and an HTTPS tunnel (auto-falls back on Cloudflare 429)."""
        plan: list[str]
        if provider == "auto":
            plan = ["cloudflared", "localhost_run"]
        elif provider in ("cloudflared", "localhost_run"):
            plan = [provider]
        else:
            raise ValueError(f"不支持的隧道类型：{provider}")

        with self._lock:
            if self._state == "open" and self._proc is not None and self._proc.poll() is None:
                return self.status()
            if self._state == "starting":
                return self.status()
            self._state = "starting"
            self._error = None
            self._public_url = None
            self._provider = None

        try:
            self.gateway.start()
        except Exception:
            with self._lock:
                if self._proc is None and self._state == "starting":
                    self._state = "closed"
            raise
        port = self.gateway.bound_port or self.config.gateway_port

        errors: list[str] = []
        for candidate in plan:
            try:
                if candidate == "cloudflared":
                    return self._start_cloudflared(port, timeout_seconds=min(timeout_seconds, 12.0))
                if candidate == "localhost_run":
                    return self._start_localhost_run(port, timeout_seconds=timeout_seconds)
            except RuntimeError as exc:
                errors.append(f"{candidate}: {exc}")
                self._stop_tunnel_proc_only(next_state="starting")

        self.close_channel()
        raise RuntimeError("公网隧道开启失败：" + "；".join(errors))

    def _start_cloudflared(self, port: int, *, timeout_seconds: float) -> dict[str, Any]:
        cloudflared = self._find_cloudflared()
        if not cloudflared:
            raise RuntimeError("未找到 cloudflared")
        local_url = f"http://{self.config.gateway_host}:{port}"
        cmd = [cloudflared, "tunnel", "--url", local_url, "--no-autoupdate"]
        return self._launch_and_wait(cmd, provider="cloudflared", pattern=TRYCLOUDFLARE_RE, timeout_seconds=timeout_seconds)

    def _start_localhost_run(self, port: int, *, timeout_seconds: float) -> dict[str, Any]:
        ssh = self._find_ssh()
        if not ssh:
            raise RuntimeError("未找到系统 ssh.exe")
        cmd = [
            ssh,
            "-T",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ExitOnForwardFailure=yes",
            "-R",
            f"80:{self.config.gateway_host}:{port}",
            "nokey@localhost.run",
        ]
        return self._launch_and_wait(cmd, provider="localhost_run", pattern=LHR_LIFE_RE, timeout_seconds=timeout_seconds)

    def _launch_and_wait(
        self,
        cmd: list[str],
        *,
        provider: str,
        pattern: re.Pattern[str],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        with self._lock:
            self._state = "starting"
            self._provider = provider
            self._error = None
            self._public_url = None
            self._url_ready.clear()

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=NO_WINDOW,
            )
            self._proc = proc
            self._reader_thread = threading.Thread(
                target=self._watch_tunnel_output,
                args=(proc, provider, pattern),
                name=f"colab-tunnel-{provider}",
                daemon=True,
            )
            self._reader_thread.start()

        if not self._url_ready.wait(timeout=timeout_seconds):
            self._stop_tunnel_proc_only()
            raise RuntimeError("启动超时，未能获取公网 HTTPS 地址")

        with self._lock:
            if self._state != "open" or not self._public_url:
                err = self._error or "隧道进程异常退出"
                raise RuntimeError(err)
            return self.status()

    def _watch_tunnel_output(
        self,
        proc: subprocess.Popen[str],
        provider: str,
        pattern: re.Pattern[str],
    ) -> None:
        assert proc.stdout is not None
        last_lines: list[str] = []
        try:
            for line in proc.stdout:
                cleaned = line.strip()
                if cleaned:
                    last_lines.append(cleaned)
                    if len(last_lines) > 10:
                        last_lines.pop(0)
                match = pattern.search(line)
                if match:
                    with self._lock:
                        if self._proc is proc:
                            self._public_url = match.group(0)
                            self._provider = provider
                            self._state = "open"
                            self._started_at = int(time.time())
                            self._error = None
                            self._url_ready.set()
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass
            code = proc.wait()
            with self._lock:
                if self._proc is proc:
                    self._proc = None
                    if self._state != "closed":
                        self._state = "error" if code != 0 else "closed"
                        if code != 0:
                            tail = last_lines[-1] if last_lines else f"exit={code}"
                            self._error = f"{provider} 已退出（{tail}）"
                        self._public_url = None
                        self._started_at = None
                    self._url_ready.set()

    def _stop_tunnel_proc_only(self, *, next_state: str = "closed") -> None:
        with self._lock:
            proc = self._proc
            reader = self._reader_thread
            self._proc = None
            self._state = next_state
            self._public_url = None
            self._started_at = None
            self._url_ready.set()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
        if reader is not None and reader.is_alive() and reader is not threading.current_thread():
            reader.join(timeout=2.0)

    def close_channel(self) -> dict[str, Any]:
        """Stop the active tunnel process and shut down the local gateway."""
        self._stop_tunnel_proc_only()
        with self._lock:
            self._error = None
            self._provider = None
        self.gateway.stop()
        return self.status()

    def status(self, *, pool: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is not None
                and (self._reader_thread is None or not self._reader_thread.is_alive())
            ):
                code = self._proc.returncode
                self._proc = None
                self._public_url = None
                self._started_at = None
                if self._state != "closed":
                    self._state = "error" if code else "closed"
                    if code and not self._error:
                        self._error = f"{self._provider or 'tunnel'} 已退出（exit={code}）"
            return {
                "state": self._state,
                "provider": self._provider,
                "public_url": self._public_url,
                "error": self._error,
                "started_at": self._started_at,
                "gateway": self.gateway.status(pool=pool),
            }
