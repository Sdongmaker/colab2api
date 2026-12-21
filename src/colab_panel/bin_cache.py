"""Signed, size-capped binary cache for compiled llama-server CUDA artifacts per SM architecture."""
from __future__ import annotations

import hashlib
import hmac
import io
import os
import re
import tarfile
import tempfile
import time
from functools import lru_cache
from pathlib import Path

ARCH_RE = re.compile(r"^(?:joyai_)?sm_[0-9]{2,3}$")
MAX_ARTIFACT_BYTES = 160 * 1024 * 1024  # 160 MiB safety cap
MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MiB decompression-bomb cap
MAX_TAR_ENTRIES = 2048
LLAMA_TAG = "b13019"
TOKEN_TTL_SECONDS = 1800  # 30 minutes


def validate_arch(arch: str) -> str:
    if not ARCH_RE.fullmatch(arch):
        raise ValueError("无效的 CUDA 架构标识（仅支持 sm_XX 或 joyai_sm_XX 格式）。")
    return arch


@lru_cache(maxsize=64)
def _artifact_digest(path: Path, _inode: int, _size: int, _mtime_ns: int) -> str:
    """Atomic replacements change the cache key, including after a manual restore."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class BinaryCacheManager:
    """Manages local bin-cache artifacts and short-lived HMAC access tokens."""

    def __init__(self, cache_dir: Path, signing_secret: str) -> None:
        self.cache_dir = cache_dir
        seed = f"colab-bin-cache:{signing_secret}".encode()
        self._key = hashlib.sha256(seed).digest()

    def issue_token(self, *, ttl_seconds: int = TOKEN_TTL_SECONDS, now: int | None = None) -> str:
        exp = (int(time.time()) if now is None else now) + ttl_seconds
        payload = f"bin-cache:{exp}".encode("ascii")
        sig = hmac.new(self._key, payload, hashlib.sha256).hexdigest()
        return f"{exp}.{sig}"

    def verify_token(self, token: str | None, *, now: int | None = None) -> bool:
        if not token or not token.isascii() or "." not in token:
            return False
        exp_str, sig = token.split(".", 1)
        if not exp_str.isdigit():
            return False
        current = int(time.time()) if now is None else now
        if current > int(exp_str):
            return False
        expected = hmac.new(self._key, f"bin-cache:{exp_str}".encode("ascii"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, expected)

    def artifact_path(self, arch: str) -> Path:
        validate_arch(arch)
        if arch.startswith("joyai_"):
            return self.cache_dir / f"{arch}.tar.gz"
        return self.cache_dir / f"llama-{LLAMA_TAG}-{arch}.tar.gz"

    def get_artifact(self, arch: str) -> tuple[Path, str] | None:
        path = self.artifact_path(arch)
        if not path.is_file():
            return None
        stat = path.stat()
        digest = _artifact_digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return path, digest

    def save_artifact(self, arch: str, data: bytes) -> dict[str, object]:
        validate_arch(arch)
        if not data or len(data) > MAX_ARTIFACT_BYTES:
            raise ValueError(f"缓存包体积无效（上限 {MAX_ARTIFACT_BYTES // (1024 * 1024)} MiB）。")

        # Validate gzip tarball integrity and confirm expected artifact without path traversal, links, or zip-bombs.
        is_joyai = arch.startswith("joyai_")
        try:
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
                members = tf.getmembers()
                if len(members) > MAX_TAR_ENTRIES:
                    raise ValueError(f"压缩包内文件数量超过上限（{MAX_TAR_ENTRIES}）。")
                names = [m.name for m in members]
                has_expected = False
                total_uncompressed = 0
                for member in members:
                    if member.issym() or member.islnk():
                        raise ValueError("压缩包不允许包含符号链接或硬链接。")
                    if not (member.isfile() or member.isdir()):
                        raise ValueError("压缩包包含不支持的特殊文件类型。")
                    if (
                        member.name.startswith(("/", "\\"))
                        or ".." in Path(member.name).parts
                        or Path(member.name).is_absolute()
                    ):
                        raise ValueError("压缩包包含非法路径。")
                    if member.size < 0:
                        raise ValueError("压缩包包含非法文件大小。")
                    total_uncompressed += member.size
                    if total_uncompressed > MAX_UNCOMPRESSED_BYTES:
                        raise ValueError(
                            f"压缩包解压后体积超过上限（{MAX_UNCOMPRESSED_BYTES // (1024 * 1024)} MiB）。"
                        )
                    fname = Path(member.name).name
                    if member.isfile():
                        if is_joyai and fname.startswith("joyomni_ops") and fname.endswith(".whl"):
                            has_expected = True
                        elif not is_joyai and fname == "llama-server":
                            has_expected = True
                if not has_expected:
                    raise ValueError(
                        "压缩包中缺少 joyomni_ops*.whl 文件。" if is_joyai else "压缩包中缺少 llama-server 可执行文件。"
                    )
        except tarfile.TarError as exc:
            raise ValueError("上传的不是有效的 tar.gz 压缩包。") from exc

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        target = self.artifact_path(arch)
        fd, tmp_name = tempfile.mkstemp(dir=self.cache_dir)
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as tmp:
                tmp.write(data)
            os.replace(tmp_path, target)
        finally:
            tmp_path.unlink(missing_ok=True)

        digest = hashlib.sha256(data).hexdigest()
        return {
            "arch": arch,
            "filename": target.name,
            "size_bytes": len(data),
            "sha256": digest,
            "entries": len(names),
        }

    def list_cached(self) -> list[dict[str, object]]:
        if not self.cache_dir.is_dir():
            return []
        items: list[dict[str, object]] = []
        for path in sorted(
            [*self.cache_dir.glob(f"llama-{LLAMA_TAG}-sm_*.tar.gz"), *self.cache_dir.glob("joyai_sm_*.tar.gz")]
        ):
            items.append({"filename": path.name, "size_bytes": path.stat().st_size})
        return items
