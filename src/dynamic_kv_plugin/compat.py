"""Fail closed on source changes at the reviewed private integration boundary."""

from functools import lru_cache
import hashlib
from importlib.metadata import distribution, version
import json
from pathlib import Path
import sys


@lru_cache(maxsize=2)
def runtime_profile(vllm_version=None):
    installed = vllm_version or version("vllm")
    name = "compatibility.json" if installed == "0.32.0" else f"compatibility-{installed}.json"
    path = Path(__file__).with_name(name)
    if not path.is_file():
        raise RuntimeError(f"Unsupported vLLM version {installed}")
    return json.loads(path.read_text())


@lru_cache(maxsize=1)
def verify_runtime():
    expected = runtime_profile()
    if list(sys.version_info[:2]) != expected["python_minor"]:
        raise RuntimeError("Unreviewed Python version")
    for name, pinned in expected["versions"].items():
        if version(name) != pinned:
            raise RuntimeError("Unreviewed runtime dependency: " + name)
    distributions = {}
    for name, digest in expected["files"].items():
        package = name.split("/", 1)[0]
        if package not in expected["versions"]:
            raise RuntimeError("Pinned source has no versioned distribution: " + package)
        if package not in distributions:
            distributions[package] = distribution(package)
        path = Path(distributions[package].locate_file(name)).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Changed native integration source: " + name)
        module_name = name.removesuffix(".py").replace("/", ".")
        module_name = module_name.removesuffix(".__init__")
        module = sys.modules.get(module_name)
        if module is not None and Path(module.__file__).resolve() != path:
            raise RuntimeError("Shadowed native integration source: " + name)
        if module is not None:
            loaded_origin = getattr(getattr(module, "__spec__", None), "origin", None)
            if (not isinstance(loaded_origin, str)
                    or Path(loaded_origin).resolve() != path):
                raise RuntimeError("Shadowed native integration source: " + name)


def verify_runtime_fresh():
    """Recheck loaded native identities at bounded lifecycle transitions."""
    verify_runtime.cache_clear()
    verify_runtime()
