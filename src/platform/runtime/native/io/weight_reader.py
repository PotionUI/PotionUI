from __future__ import annotations

import json
import logging
import os
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import torch

from src.platform.runtime.system_memory import get_system_memory
from src.platform.settings.runtime_flags import is_remote_worker, runtime_flag

logger = logging.getLogger(__name__)

MODE_MMAP = "mmap"
MODE_EAGER = "eager"

DEFAULT_THREADS = 16
CHUNK_BYTES = 128 * 1024 * 1024
GROUP_GAP_BYTES = 1024 * 1024
RAM_HEADROOM_GB = 2.0
_GIB = 1024 ** 3
_MIB = 1024 ** 2

MOUNTINFO_PATH = "/proc/self/mountinfo"

_NETWORK_FSTYPES = frozenset({
    "nfs", "nfs3", "nfs4", "cifs", "smb", "smb2", "smb3", "smbfs", "9p", "ceph", "glusterfs",
    "lustre", "beegfs", "afs", "ncpfs", "davfs", "davfs2", "virtiofs", "gpfs", "orangefs", "fuse",
})
_LOCAL_FUSE_FSTYPES = frozenset({"fuseblk", "fuse.overlayfs", "fuse.gvfsd-fuse", "fuse.portal", "fuse.lxcfs"})

_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "U16": getattr(torch, "uint16", None),
    "U32": getattr(torch, "uint32", None),
    "U64": getattr(torch, "uint64", None),
    "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
    "F8_E5M2": getattr(torch, "float8_e5m2", None),
    "F8_E8M0": getattr(torch, "float8_e8m0fnu", None),
}


@dataclass(frozen=True)
class ReadPlan:
    mode: str
    threads: int
    reason: str


@dataclass(frozen=True)
class _Segment:
    file_start: int
    length: int
    buffer: torch.Tensor


def read_header(path: str | Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    return header, 8 + header_len


def _unescape_mount_field(field: str) -> str:
    out = []
    i = 0
    while i < len(field):
        if field[i] == "\\" and i + 3 < len(field) and field[i + 1 : i + 4].isdigit():
            out.append(chr(int(field[i + 1 : i + 4], 8)))
            i += 4
        else:
            out.append(field[i])
            i += 1
    return "".join(out)


def _mount_table(mountinfo_path: str) -> list[tuple[str, str]]:
    table: list[tuple[str, str]] = []
    with open(mountinfo_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            left, sep, right = line.partition(" - ")
            if not sep:
                continue
            left_fields = left.split()
            right_fields = right.split()
            if len(left_fields) < 5 or not right_fields:
                continue
            table.append((_unescape_mount_field(left_fields[4]), right_fields[0]))
    return table


def filesystem_type(path: str | Path, mountinfo_path: str = MOUNTINFO_PATH) -> Optional[str]:
    try:
        real = os.path.realpath(path)
        best_point = ""
        best_type: Optional[str] = None
        for point, fstype in _mount_table(mountinfo_path):
            prefix = point if point.endswith("/") else point + "/"
            if (real == point or real.startswith(prefix)) and len(point) >= len(best_point):
                best_point, best_type = point, fstype
        return best_type
    except OSError:
        return None


def is_network_fstype(fstype: Optional[str]) -> bool:
    if not fstype:
        return False
    name = fstype.lower()
    if name in _LOCAL_FUSE_FSTYPES:
        return False
    return name in _NETWORK_FSTYPES or name.startswith("fuse.") or name.startswith("nfs")


def _windows_is_network(path: str | Path) -> bool:
    text = os.fspath(path)
    if text.startswith("\\\\") and not text.startswith("\\\\?\\"):
        return True
    try:
        import ctypes

        drive = os.path.splitdrive(os.path.abspath(text))[0]
        if not drive:
            return False
        return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == 4
    except Exception:
        return False


def is_network_path(path: str | Path, mountinfo_path: str = MOUNTINFO_PATH) -> bool:
    if sys.platform == "win32":
        return _windows_is_network(path)
    return is_network_fstype(filesystem_type(path, mountinfo_path))


def plan_read(path: str | Path, nbytes: int, *, mountinfo_path: str = MOUNTINFO_PATH) -> ReadPlan:
    requested = str(runtime_flag("native_weight_read_mode"))
    if requested == MODE_MMAP:
        return ReadPlan(MODE_MMAP, 1, "mode set to mmap")
    if requested == MODE_EAGER:
        why = "mode set to eager"
    elif is_remote_worker():
        why = "remote worker"
    elif is_network_path(path, mountinfo_path):
        why = f"network filesystem ({filesystem_type(path, mountinfo_path) or 'unc'})"
    else:
        return ReadPlan(MODE_MMAP, 1, "local filesystem")
    available_gb = get_system_memory().available_gb
    needed_gb = nbytes / _GIB + RAM_HEADROOM_GB
    if available_gb < needed_gb:
        return ReadPlan(
            MODE_MMAP, 1,
            f"{why}, but {available_gb:.1f}GB RAM free is below the {needed_gb:.1f}GB needed to read it eagerly",
        )
    threads = int(runtime_flag("native_weight_read_threads")) or DEFAULT_THREADS
    return ReadPlan(MODE_EAGER, threads, why)


_seek_lock = threading.Lock()


def _pread_into(fd: int, view: memoryview, offset: int) -> int:
    if hasattr(os, "preadv"):
        return os.preadv(fd, [view], offset)
    with _seek_lock:
        os.lseek(fd, offset, os.SEEK_SET)
        data = os.read(fd, len(view))
    view[: len(data)] = data
    return len(data)


def _read_full(fd: int, view: memoryview, offset: int) -> None:
    done = 0
    total = len(view)
    while done < total:
        got = _pread_into(fd, view[done:], offset + done)
        if got <= 0:
            raise EOFError(f"unexpected end of file at byte {offset + done}")
        done += got


def _plan_segments(entries: list[tuple[str, int, int]]) -> list[tuple[int, int, list[int]]]:
    segments: list[tuple[int, int, list[int]]] = []
    start = end = 0
    members: list[int] = []
    for idx, (_, begin, finish) in enumerate(entries):
        size = finish - begin
        if size >= CHUNK_BYTES:
            if members:
                segments.append((start, end, members))
                members = []
            segments.append((begin, finish, [idx]))
            continue
        if members and (begin - end > GROUP_GAP_BYTES or finish - start > CHUNK_BYTES):
            segments.append((start, end, members))
            members = []
        if not members:
            start = begin
        members.append(idx)
        end = finish
    if members:
        segments.append((start, end, members))
    return segments


def _tensor_from(segment: _Segment, begin: int, finish: int, dtype: torch.dtype, shape: list[int]) -> torch.Tensor:
    rel = begin - segment.file_start
    raw = segment.buffer[rel : rel + (finish - begin)]
    if finish == begin:
        return torch.empty(shape, dtype=dtype)
    if dtype == torch.uint8:
        return raw.reshape(shape)
    try:
        return raw.view(dtype).reshape(shape)
    except RuntimeError:
        return raw.clone().view(dtype).reshape(shape)


def read_tensors(
    path: str | Path,
    header: dict,
    data_start: int,
    keys: Iterable[str],
    *,
    threads: int = DEFAULT_THREADS,
) -> dict[str, torch.Tensor]:
    entries: list[tuple[str, int, int]] = []
    for key in keys:
        info = header[key]
        begin, finish = info["data_offsets"]
        entries.append((key, data_start + begin, data_start + finish))
    entries.sort(key=lambda item: item[1])

    segments: list[_Segment] = []
    tasks: list[tuple[int, memoryview, int]] = []
    seg_of: dict[int, _Segment] = {}
    for seg_start, seg_end, members in _plan_segments(entries):
        length = seg_end - seg_start
        buffer = torch.empty(length, dtype=torch.uint8)
        segment = _Segment(seg_start, length, buffer)
        segments.append(segment)
        for idx in members:
            seg_of[idx] = segment
        if length:
            view = memoryview(buffer.numpy())
            for rel in range(0, length, CHUNK_BYTES):
                piece = view[rel : min(rel + CHUNK_BYTES, length)]
                tasks.append((seg_start + rel, piece, len(piece)))

    fd = os.open(os.fspath(path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        def run(task: tuple[int, memoryview, int]) -> None:
            offset, piece, length = task
            _read_full(fd, piece, offset)
            if hasattr(os, "posix_fadvise"):
                try:
                    os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass

        if threads <= 1 or len(tasks) <= 1:
            for task in tasks:
                run(task)
        else:
            with ThreadPoolExecutor(max_workers=min(threads, len(tasks)), thread_name_prefix="weight-read") as pool:
                for _ in pool.map(run, tasks):
                    pass
    finally:
        os.close(fd)

    out: dict[str, torch.Tensor] = {}
    for idx, (key, begin, finish) in enumerate(entries):
        info = header[key]
        dtype = _DTYPES.get(info["dtype"])
        if dtype is None:
            raise ValueError(f"unsupported safetensors dtype {info['dtype']!r} for tensor {key!r}")
        out[key] = _tensor_from(seg_of[idx], begin, finish, dtype, list(info["shape"]))
    return out


def tensor_bytes(header: dict, keys: Iterable[str]) -> int:
    total = 0
    for key in keys:
        begin, finish = header[key]["data_offsets"]
        total += finish - begin
    return total


def log_read(path: str | Path, nbytes: int, plan: ReadPlan, seconds: float) -> None:
    if plan.mode == MODE_EAGER:
        rate = f"{nbytes / _MIB / max(seconds, 1e-9):.0f}MB/s"
    else:
        rate = "lazy"
    logger.info(
        "[WEIGHT_READ] path=%s size=%.2fGB mode=%s threads=%d seconds=%.1f rate=%s (%s)",
        path, nbytes / _GIB, plan.mode, plan.threads, seconds, rate, plan.reason,
    )
