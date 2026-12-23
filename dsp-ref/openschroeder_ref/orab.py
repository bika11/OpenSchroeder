# SPDX-License-Identifier: MIT OR Apache-2.0
"""Deterministic .orab (Open Room Acoustics Bundle) serializer & verifier.

Clean-room reference implementation of OpenSchroeder Spec 0006 §2.1 & §4.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import stat
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import soundfile as sf

_FIXED_ZIP_DATE = (2026, 1, 1, 0, 0, 0)
_SAFE_CHANNEL_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_MEDIA_TYPE = "application/vnd.openschroeder.roombundle+zip"


def _canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _validate_channel_name(channel: str) -> str:
    if (
        not channel
        or "/" in channel
        or "\\" in channel
        or ".." in channel
        or not _SAFE_CHANNEL_RE.match(channel)
    ):
        raise ValueError(f"Unsafe channel name for .orab archive: {channel!r}")
    return channel


def _validate_zip_member_path(name: str, info: zipfile.ZipInfo) -> None:
    if not name or name.startswith("/") or name.startswith("\\") or "\\" in name:
        raise ValueError(f"Rejected unsafe archive member path: {name!r}")
    if ":" in name.split("/", 1)[0]:
        raise ValueError(f"Rejected drive-qualified archive member path: {name!r}")
    parts = PurePosixPath(name).parts
    if any(p in ("..", "") for p in parts):
        raise ValueError(f"Rejected path-traversal archive member: {name!r}")
    mode = (info.external_attr >> 16) & 0o170000
    if mode == stat.S_IFLNK:
        raise ValueError(f"Rejected symlink archive member: {name!r}")


def _write_deterministic_entry(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
    zi = zipfile.ZipInfo(filename=arcname, date_time=_FIXED_ZIP_DATE)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = 0o644 << 16
    zf.writestr(zi, data)


def write_orab_bundle(
    path: str | Path,
    manifest: dict[str, Any],
    environment: dict[str, Any],
    speakers: dict[str, Any] | list[dict[str, Any]],
    rirs_by_channel: dict[str, np.ndarray],
    fs: int | float,
    drc_correction: dict[str, Any] | None = None,
    placement_trace: dict[str, Any] | None = None,
    audit_log: dict[str, Any] | None = None,
) -> Path:
    """Write a deterministic, checksum-verified .orab ZIP bundle.

    Stores RIRs as 32-bit IEEE float WAV mirrors in measurements/fallback_wav/
    so lossless reload SNR exceeds 120 dB and bundles open directly in REW/Audacity.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fs_int = int(round(float(fs)))
    if fs_int <= 0:
        raise ValueError(f"Invalid sample rate: {fs}")
    if not rirs_by_channel:
        raise ValueError("rirs_by_channel must not be empty")

    members: dict[str, bytes] = {}
    members["environment.json"] = _canonical_json_bytes(environment)
    members["setup/speakers.json"] = _canonical_json_bytes(speakers)

    for ch in sorted(rirs_by_channel.keys()):
        safe_ch = _validate_channel_name(ch)
        ir = np.asarray(rirs_by_channel[ch], dtype=np.float32)
        if ir.ndim != 1 or not np.all(np.isfinite(ir)):
            raise ValueError(f"RIR for channel {ch!r} must be a finite 1D array")
        buf = io.BytesIO()
        sf.write(buf, ir, samplerate=fs_int, format="WAV", subtype="FLOAT")
        members[f"measurements/fallback_wav/{safe_ch}.wav"] = buf.getvalue()

    if drc_correction is not None:
        members["solutions/drc_correction.json"] = _canonical_json_bytes(drc_correction)
    if placement_trace is not None:
        members["solutions/placement_trace.json"] = _canonical_json_bytes(placement_trace)

    audit_payload = (
        dict(audit_log)
        if audit_log is not None
        else {
            "openschroeder_ref_version": "0.1.0",
            "sample_rate_hz": fs_int,
            "channels": sorted(rirs_by_channel.keys()),
            "deterministic_format": True,
        }
    )
    members["provenance/audit_log.json"] = _canonical_json_bytes(audit_payload)

    files_index = {
        name: {"sha256": _sha256_hex(data), "size_bytes": len(data)}
        for name, data in sorted(members.items())
    }
    full_manifest = {
        "schema_version": "1.0.0",
        "format": "orab",
        "media_type": _MEDIA_TYPE,
        "license": "CC0-1.0",
        "sample_rate_hz": fs_int,
        **manifest,
        "files": files_index,
    }
    manifest_bytes = _canonical_json_bytes(full_manifest)

    with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        _write_deterministic_entry(zf, "manifest.json", manifest_bytes)
        for name in sorted(members.keys()):
            _write_deterministic_entry(zf, name, members[name])

    return out_path


def verify_and_read_orab(path: str | Path) -> dict[str, Any]:
    """Validate path safety, SHA-256 integrity, and load an .orab bundle."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f".orab bundle not found: {in_path}")

    with zipfile.ZipFile(in_path, mode="r") as zf:
        seen: set[str] = set()
        infos = zf.infolist()
        for info in infos:
            _validate_zip_member_path(info.filename, info)
            if info.filename in seen:
                raise ValueError(f"Duplicate entry in .orab archive: {info.filename!r}")
            seen.add(info.filename)

        if "manifest.json" not in seen:
            raise ValueError("Missing manifest.json in .orab archive")

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
            raise ValueError("Invalid manifest.json structure: missing 'files' object")

        declared = set(manifest["files"].keys())
        actual = seen - {"manifest.json"}
        if declared != actual:
            missing = sorted(declared - actual)
            extra = sorted(actual - declared)
            raise ValueError(
                f".orab manifest mismatch: missing={missing}, undeclared={extra}"
            )

        payloads: dict[str, bytes] = {}
        for name in sorted(actual):
            raw = zf.read(name)
            meta = manifest["files"][name]
            expected_sha = meta.get("sha256")
            expected_size = meta.get("size_bytes")
            actual_sha = _sha256_hex(raw)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"SHA-256 mismatch for {name!r}: expected {expected_sha}, got {actual_sha}"
                )
            if expected_size is not None and len(raw) != int(expected_size):
                raise ValueError(
                    f"Size mismatch for {name!r}: expected {expected_size}, got {len(raw)}"
                )
            payloads[name] = raw

    environment = json.loads(payloads["environment.json"].decode("utf-8"))
    speakers = json.loads(payloads["setup/speakers.json"].decode("utf-8"))
    audit_log = json.loads(payloads["provenance/audit_log.json"].decode("utf-8"))
    drc_correction = (
        json.loads(payloads["solutions/drc_correction.json"].decode("utf-8"))
        if "solutions/drc_correction.json" in payloads
        else None
    )
    placement_trace = (
        json.loads(payloads["solutions/placement_trace.json"].decode("utf-8"))
        if "solutions/placement_trace.json" in payloads
        else None
    )

    rirs_by_channel: dict[str, np.ndarray] = {}
    fs_out: int | None = None
    wav_prefix = "measurements/fallback_wav/"
    for name in sorted(payloads.keys()):
        if name.startswith(wav_prefix) and name.endswith(".wav"):
            ch = name[len(wav_prefix) : -4]
            data, sr = sf.read(io.BytesIO(payloads[name]), dtype="float64")
            if fs_out is None:
                fs_out = int(sr)
            elif int(sr) != fs_out:
                raise ValueError(f"Sample rate mismatch for channel {ch!r}: {sr} != {fs_out}")
            rirs_by_channel[ch] = np.asarray(data, dtype=np.float64)

    if fs_out is None or not rirs_by_channel:
        raise ValueError(".orab bundle contains no fallback WAV RIR measurements")

    return {
        "manifest": manifest,
        "environment": environment,
        "speakers": speakers,
        "rirs_by_channel": rirs_by_channel,
        "fs": fs_out,
        "drc_correction": drc_correction,
        "placement_trace": placement_trace,
        "audit_log": audit_log,
        "verified": True,
    }
