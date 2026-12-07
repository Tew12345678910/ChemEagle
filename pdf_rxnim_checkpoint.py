"""Re-use complete offline RxnIM image results for a matching local runtime."""

import fcntl
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import platform
from pathlib import Path

from pdf_targeted import _file_sha256, _write_cache


@lru_cache(maxsize=64)
def _fingerprint(path, size, mtime_ns, ctime_ns):
    return _file_sha256(path)


def _local_hash(path):
    replacement = path.resolve(strict=True)
    stat = replacement.stat()
    return _fingerprint(replacement, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=1)
def _runtime_versions():
    packages = ("torch", "torchvision", "timm", "transformers", "numpy", "Pillow",
                "opencv-python", "opencv-python-headless", "albumentations", "easyocr", "rdkit", "SmilesPE")
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    root = Path(__file__).resolve().parent
    code = {str(path.relative_to(root)): _local_hash(path)
            for name in ("rxnim", "molnextr") for path in sorted((root / name).rglob("*.py"))}
    return platform.node(), platform.platform(), platform.python_version(), versions, code


def native_checkpoint_scope(device):
    """Fingerprint the local weights without constructing either neural reader."""
    import torch
    from easyocr.config import MODULE_PATH, detection_models, recognition_models
    from huggingface_hub import try_to_load_from_cache

    weights = try_to_load_from_cache("CYF200127/ChemEAGLEModel", "molnextr.pth")
    if not isinstance(weights, str):
        return None
    try:
        graph_weights = Path(weights).resolve(strict=True)
        ocr_root = Path(MODULE_PATH) / "model"
        paths = (Path("rxn.ckpt"), graph_weights, ocr_root / detection_models["craft"]["filename"],
                 ocr_root / recognition_models["gen2"]["english_g2"]["filename"])
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        accelerator = (torch.cuda.get_device_name(), torch.cuda.get_device_capability()) if device == "cuda" else None
        identity = (_runtime_versions(), device, accelerator, torch.get_num_threads(),
                    torch.get_num_interop_threads(), torch.__config__.show(),
                    tuple(_local_hash(path) for path in paths))
    except OSError:
        return None
    return graph_weights, identity


def _content_key(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _valid_templates(value):
    return isinstance(value, list) and all(
        isinstance(reaction, dict) and all(isinstance(reaction.get(side), list)
                                          for side in ("reactants", "conditions", "products"))
        for reaction in value
    )


def cached_native_templates(directory, image, scope_for, predict):
    """Checkpoint source-matched templates only after successful offline inference."""
    scope = scope_for()
    if scope is None:
        return predict(None), "uncached"
    _, runtime = scope
    try:
        directory = Path(directory) / "native-rxnim"
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        image_digest = _file_sha256(image)
        key = _content_key([1, image_digest, runtime])
        lock = (directory / f"{key}.lock").open("a")
    except OSError:
        return predict(scope), "uncached"
    with lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = directory / f"{key}.json"
        try:
            checkpoint = json.loads(path.read_text(encoding="utf-8"))
            templates = checkpoint["templates"]
            if (checkpoint["key"] == key and _valid_templates(templates)
                    and checkpoint["sha256"] == _content_key(templates)):
                return templates, "hit"
        except (OSError, ValueError, KeyError, TypeError):
            pass
        templates = predict(scope)
        try:
            if _valid_templates(templates) and scope_for() == scope and _file_sha256(image) == image_digest:
                if _write_cache(path, {"key": key, "sha256": _content_key(templates), "templates": templates}):
                    return templates, "miss"
        except OSError:
            pass
        return templates, "uncached"
