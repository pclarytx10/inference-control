#!/usr/bin/env python3
"""What differs from box to box: engines, model folders, ports and the GPU. Read by the status page, the launcher and the installer.
File: $INFERENCE_CONTROL_CONFIG, else ~/.config/inference-control/config.json. Holds no secrets.
A top-level key in the file replaces that default as a whole; with no file the defaults below apply.
  boxconfig.py [KEY]        print the effective config (or one value) after validating the file"""
import json, os, re, subprocess, sys

KINDS = ("llama", "radiance", "strata")
MODEL_EXT = (".gguf", ".rad", ".strata", ".safetensors")
STRATA_VERSION = r"strata ([\d.]+) \(build ([\d.]+)"
LLAMA_VERSION = r"version: (.+)"


class ConfigError(SystemExit):
    pass


def path():
    return os.environ.get("INFERENCE_CONTROL_CONFIG") or os.path.expanduser("~/.config/inference-control/config.json")


def ex(s):
    return os.path.expandvars(os.path.expanduser(str(s)))


def defaults():
    """The first deployment's box."""
    def strata(name, d):
        return {"name": name, "kind": "strata", "path": f"$HOME/{d}", "probe": ["terminal/bin/strata", "--version"], "regex": STRATA_VERSION, "match": d}

    def llama(name, build):
        return {"name": name, "kind": "llama", "path": "$HOME/llama.cpp-qwen4", "probe": [f"{build}/bin/llama-server", "--version"],
                "regex": LLAMA_VERSION, "match": f"llama.cpp-qwen4/{build}"}

    def radiance(name, d):
        return {"name": name, "kind": "radiance", "path": f"$HOME/{d}", "cmake": True, "match": f"{d}/build"}

    return {
        "engines": [strata("Strata", "Strata-0224"), strata("Strata (previous)", "Strata-new"),
                    llama("llama.cpp qwen4 (Vulkan)", "build-vulkan"), llama("llama.cpp qwen4 (HIP)", "build-hip"),
                    radiance("Radiance 2.8", "radiance-280"), radiance("Radiance 2.9", "radiance-290")],
        "model_dirs": [{"path": f"/opt/models/{d}", "label": label, "extensions": list(MODEL_EXT)}
                       for d, label in (("gguf", "llama.cpp"), ("rad", "Radiance"), ("strata", "Strata / llama.cpp"))],
        "search_roots": ["$HOME", "/opt", "/usr/local"],
        "port": 8081,            # the port profiles serve on
        "extra_ports": [8097],   # also asked for /v1/models by the status page
        "page_port": 8090,
        "gpu_pci": None,         # e.g. "0000:03:00.0"; null = autodetect
        "gpus": None,            # list of PCI addresses to show and control, in this order; null = gpu_pci, else every GPU
    }


def _need(ok, what):
    if not ok:
        raise ConfigError(f"config {path()}: {what}")


def _is_port(v):
    return isinstance(v, int) and not isinstance(v, bool) and 0 < v < 65536


def _is_pci(v):
    return isinstance(v, str) and bool(re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", v))


def _strings(v):
    return isinstance(v, list) and all(isinstance(x, str) and x for x in v)


def validate(c):
    _need(isinstance(c["engines"], list), "engines must be a list")
    for e in c["engines"]:
        _need(isinstance(e, dict), "each engine must be an object")
        for k in ("name", "path", "match"):
            _need(isinstance(e.get(k), str) and e[k], f"engine {e.get('name', '?')!r}: {k} is required")
        _need(e.get("kind") in KINDS, f"engine {e['name']!r}: kind must be one of {', '.join(KINDS)}")
        if e.get("probe") is not None:
            _need(_strings(e["probe"]) and e["probe"], f"engine {e['name']!r}: probe must be a list of strings")
            first = e["probe"][0]
            _need(not os.path.isabs(first) and ".." not in first.split("/"), f"engine {e['name']!r}: probe program must be inside path")
            try:
                groups = re.compile(e.get("regex") or "").groups
            except re.error:
                groups = 0
            _need(groups >= 1, f"engine {e['name']!r}: probe needs a regex with a group for the version")
        if e.get("version") is not None:
            _need(isinstance(e["version"], str) and re.fullmatch(r"[\w.+() -]{1,40}", e["version"]),
                  f"engine {e['name']!r}: version must be a short plain string such as \"2.9.0\"")
    _need(isinstance(c["model_dirs"], list), "model_dirs must be a list")
    for d in c["model_dirs"]:
        _need(isinstance(d, dict) and isinstance(d.get("path"), str) and os.path.isabs(ex(d["path"])), "each model_dirs entry needs an absolute path")
        d.setdefault("label", os.path.basename(d["path"].rstrip("/")))
        d.setdefault("extensions", list(MODEL_EXT))
        _need(_strings(d["extensions"]) and set(d["extensions"]) <= set(MODEL_EXT), f"model_dirs extensions must be among {', '.join(MODEL_EXT)}")
    _need(_strings(c["search_roots"]), "search_roots must be a list of folders")
    _need(_is_port(c["port"]) and _is_port(c["page_port"]), "port and page_port must be port numbers")
    _need(isinstance(c["extra_ports"], list) and all(map(_is_port, c["extra_ports"])), "extra_ports must be a list of port numbers")
    _need(c["gpu_pci"] is None or _is_pci(c["gpu_pci"]), 'gpu_pci must look like "0000:03:00.0" or be null')
    _need(c["gpus"] is None or (isinstance(c["gpus"], list) and c["gpus"] and all(map(_is_pci, c["gpus"])) and len(set(c["gpus"])) == len(c["gpus"])),
          'gpus must be a list of different addresses like "0000:03:00.0", or null')
    return c


def load():
    c = defaults()
    try:
        with open(path()) as f:
            user = json.load(f)
    except FileNotFoundError:
        user = {}
    except (OSError, ValueError) as e:
        raise ConfigError(f"config {path()}: {e}")
    _need(isinstance(user, dict), "must be a JSON object")
    unknown = sorted(set(user) - set(c))
    _need(not unknown, "unknown key: " + ", ".join(unknown))
    c.update(user)
    return validate(c)


def version(engine, timeout=10):
    """(version or "?", installed) for one engine entry. An entry's own "version" is the fallback for an installed engine
    that cannot report one (the probe fails, or there is none: Radiance has no --version and an installed copy has no source tree)."""
    ver, installed = _read_version(engine, timeout)
    if ver == "?" and installed and engine.get("version"):
        return engine["version"], True
    return ver, installed


def _read_version(engine, timeout):
    root = ex(engine["path"])
    if not os.path.isdir(root):
        return "?", False
    if engine.get("cmake"):
        try:
            with open(os.path.join(root, "CMakeLists.txt")) as f:
                m = re.search(r"project\(\w+ VERSION ([\d.]+)", f.read())
        except OSError:
            m = None
        return (m.group(1) if m else "?"), True
    if not engine.get("probe"):
        return "?", True
    exe = os.path.join(root, engine["probe"][0])
    if not os.path.exists(exe):
        return "?", False
    try:
        p = subprocess.run([exe] + engine["probe"][1:], capture_output=True, text=True, errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return "?", True
    m = re.search(engine["regex"], (p.stdout or "") + (p.stderr or ""))
    if not m:
        return "?", True
    build = f" (build {m.group(2)})" if m.re.groups == 2 and m.group(2) else ""
    return (m.group(1) + build).strip(), True


if __name__ == "__main__":
    c = load()
    if len(sys.argv) > 1:
        v = c[sys.argv[1]]
        print("" if v is None else v if isinstance(v, (str, int)) else json.dumps(v))
    else:
        print(json.dumps(c, indent=1))
