"""Propose a config and profiles for this box (`launcher.py detect`). Read-only unless write=True (create the missing files) or
move_models=True (see consolidate.py); never starts, stops, enables or edits a service, and never overwrites a file. Profiles come
first from the engine services already on the box (see unitscan.py), then from model files in the model folders. The only programs
run are engine binaries with these exact names, found under the configured search roots or named by a service, owned by root or the
current user and not world-writable, with --version and a short timeout (and systemctl, for queries)."""
import glob, hashlib, json, os, re, stat
import boxconfig, consolidate, unitscan

BINARIES = {"llama-server": "llama", "radiance": "radiance", "strata": "strata"}
SKIP_DIRS = {"node_modules", "site-packages", "venv", "__pycache__", "models"}
MAX_DEPTH = 5
MIN_MODEL = 200 * 1024 * 1024          # smaller files are helpers, not models
MIN_PROJECTOR = 1024 * 1024
SPLIT = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
HELPER_MODEL = re.compile(r"^trunk\d+|(^|[-_])ple([-_.]|$)|-mtp\.strata$", re.I)     # parts of a Strata model, never run alone
OLD_COPY = re.compile(r"(^|[._-])(bak|backup|old|orig)([._-]|$)", re.I)                 # a saved copy of an engine, not an install
EXT_KIND = {".gguf": "llama", ".rad": "radiance", ".strata": "strata"}
BACKENDS = (("vulkan", "Vulkan"), ("hip", "HIP"), ("rocm", "HIP"), ("cuda", "CUDA"))


def under(p, root):
    return p == root or p.startswith(root.rstrip("/") + "/")


def trusted(p):
    try:
        s = os.stat(p)
    except OSError:
        return False
    return stat.S_ISREG(s.st_mode) and os.access(p, os.X_OK) and s.st_uid in (0, os.getuid()) and not s.st_mode & stat.S_IWOTH


def under_terminal(p):
    return p.endswith(os.sep + os.path.join("terminal", "bin", "strata"))


_digests = {}


def digest(p):
    s = os.stat(p)
    key = (p, s.st_size, s.st_mtime_ns)
    if key not in _digests:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _digests[key] = h.hexdigest()
    return _digests[key]


def beside(p):
    """Names and sizes of the other files in a llama-server's folder: llama.cpp's backend libraries (libggml-hip.so, ...) live there and
    make two copies of the same llama-server different engines. Radiance and Strata binaries stand alone, and a build folder holds
    other build outputs beside them, so for those nothing is compared."""
    if os.path.basename(p) != "llama-server":
        return []
    d = os.path.dirname(p)
    try:
        return sorted((n, os.path.getsize(os.path.join(d, n))) for n in os.listdir(d) if os.path.isfile(os.path.join(d, n)))
    except OSError:
        return None


def same_binary(a, b):
    """The same file, or a copy of it: identical bytes (and, for llama-server, the same files beside it). A file is hashed only when
    sizes already match. It looks no further than that, so two Radiance builds that differ only in their kernels look alike."""
    ra, rb = os.path.realpath(boxconfig.ex(a)), os.path.realpath(boxconfig.ex(b))
    if ra == rb:
        return True
    try:
        return (os.path.getsize(ra) == os.path.getsize(rb) and beside(ra) == beside(rb) and beside(ra) is not None
                and digest(ra) == digest(rb))
    except OSError:
        return False


def in_build_tree(p):
    return any(part.startswith("build") for part in p.split(os.sep))


def find_binaries(roots, skip=()):
    """[(path, kind)] for engine binaries under the roots. A link that leads outside every root is ignored. A binary that is a copy
    of one already listed (see same_binary) is left out, keeping the installed copy over one inside a build folder, so one engine
    installed at several paths is one engine."""
    roots = [boxconfig.ex(r) for r in roots]
    real_roots = [os.path.realpath(r) for r in roots]
    skip = [os.path.realpath(boxconfig.ex(s)) for s in skip]
    found, seen = [], set()
    for root in roots:
        for d, dirs, files in os.walk(root):
            depth = len(os.path.relpath(d, root).split(os.sep)) if d != root else 0
            dirs[:] = sorted(x for x in dirs if depth < MAX_DEPTH and not x.startswith(".") and x not in SKIP_DIRS
                             and not OLD_COPY.search(x) and os.path.realpath(os.path.join(d, x)) not in skip)
            for f in sorted(files):
                p = os.path.join(d, f)
                real = os.path.realpath(p)
                if f == "strata" and not under_terminal(p):       # Strata's own native engines and build outputs, not an install
                    continue
                if f in BINARIES and real not in seen and any(under(real, r) for r in real_roots) and trusted(real):
                    seen.add(real)
                    found.append((p, BINARIES[f]))
    chosen = []
    for p, kind in sorted(found, key=lambda x: in_build_tree(x[0])):         # stable: installed copies first, else the order found
        if not any(same_binary(p, q) for q, _ in chosen):
            chosen.append((p, kind))
    keep = {p for p, _ in chosen}
    return [x for x in found if x[0] in keep]


def llama_backend(binary, build):
    near = [os.path.basename(x).lower() for x in glob.glob(os.path.join(glob.escape(os.path.dirname(binary)), "*ggml-*"))]
    for text in (near, [build.lower()]):
        for key, label in BACKENDS:
            if any(key in t for t in text):
                return label
    return None


def engine_entry(binary, kind):
    bindir = os.path.dirname(binary)
    top = os.path.dirname(bindir) if os.path.basename(bindir) == "bin" else bindir
    build, root = "", top
    if kind == "strata":                                    # always <root>/terminal/bin/strata
        root = os.path.dirname(top)
    elif os.path.basename(top).startswith("build"):
        build, root = os.path.basename(top), os.path.dirname(top)
    folder = os.path.basename(root)
    e = {"kind": kind, "path": root, "match": binary}
    if kind == "llama":
        e.update(probe=[os.path.relpath(binary, root), "--version"], regex=boxconfig.LLAMA_VERSION)
    elif kind == "strata":
        e.update(probe=[os.path.relpath(binary, root), "--version"], regex=boxconfig.STRATA_VERSION, match=folder)
    else:
        e.update(cmake=True)
        if boxconfig.version(dict(e, name="", match=""))[0] == "?":      # an installed copy, without its source tree
            del e["cmake"]
            e.update(probe=[os.path.relpath(binary, root), "--version"], regex=r"(\d+\.\d+[\d.]*)")
    if build:
        e["match"] = f"{folder}/{build}"
    ver = boxconfig.version(e)[0]
    if kind == "llama":
        variant = folder[len("llama.cpp-"):] if folder.startswith("llama.cpp-") else ""
        backend = llama_backend(binary, build)
        e["name"] = " ".join(filter(None, ["llama.cpp", variant, backend and f"({backend})"]))
    else:
        label = "Radiance" if kind == "radiance" else "Strata"
        e["name"] = label if ver == "?" else f"{label} {'.'.join(ver.split()[0].split('.')[:2 if kind == 'radiance' else 3])}"
    return e, ver


def listed_engines(cfg):
    """The engine entries the config file itself lists. With no file, or none under "engines", the built-in defaults apply and are
    only a fallback: they must not rename what detection finds."""
    try:
        with open(boxconfig.path()) as f:
            return cfg["engines"] if "engines" in json.load(f) else []
    except (OSError, ValueError):
        return []


def detect_engines(cfg):
    """The engines installed on the box. One that is already listed in the config file keeps that entry's name (and fixed version),
    so the New profile list and the engine list agree; names from the config are taken first, then the others get a generated one."""
    in_config = {(boxconfig.ex(c["path"]), c["match"]): c for c in listed_engines(cfg)}
    found = []
    for binary, kind in find_binaries(cfg["search_roots"], [d["path"] for d in cfg["model_dirs"]]):
        e, ver = engine_entry(binary, kind)
        c = in_config.get((e["path"], e["match"]))
        if c:
            e["name"] = c["name"]
            if c.get("version"):
                e["version"] = c["version"]
                ver = boxconfig.version(e)[0]
        found.append((binary, e, ver, bool(c)))
    names = {e["name"] for _, e, _, from_config in found if from_config}
    out = []
    for binary, e, ver, from_config in found:
        if not from_config:
            if e["name"] in names:
                e["name"] += f" [{os.path.relpath(os.path.dirname(binary), os.path.dirname(e['path']))}]"
            names.add(e["name"])
        out.append({"entry": e, "binary": binary, "version": ver})
    return out


def scan_models(model_dirs, min_model=MIN_MODEL, min_projector=MIN_PROJECTOR):
    """(models, projectors). Split GGUF parts are one model, named by its first part; `missing` counts absent parts."""
    groups, projectors, seen = {}, [], set()
    for md in model_dirs:
        for root, dirs, files in os.walk(boxconfig.ex(md["path"])):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "hf")    # hf holds tokens
            for f in sorted(files):
                ext = os.path.splitext(f)[1].lower()
                p = os.path.join(root, f)
                if ext not in EXT_KIND or ext not in md["extensions"] or os.path.realpath(p) in seen:
                    continue
                seen.add(os.path.realpath(p))
                try:
                    size = os.path.getsize(p)
                except OSError:
                    continue
                if "mmproj" in f.lower() or (ext == ".strata" and "vision" in f.lower()):     # vision parts, not models
                    if size >= min_projector:
                        projectors.append(p)
                    continue
                if f.lower().startswith(("mtp-", "draft-")) or HELPER_MODEL.search(f):      # run beside a model, never alone
                    continue
                m = SPLIT.match(f)
                key = (root, m.group(1), int(m.group(3))) if m else (root, f, 1)
                g = groups.setdefault(key, {"parts": [], "size": 0, "kind": EXT_KIND[ext],
                                            "name": m.group(1) if m else os.path.splitext(f)[0]})
                g["parts"].append(p)
                g["size"] += size
    models = [{"name": g["name"], "kind": g["kind"], "path": g["parts"][0], "parts": g["parts"], "missing": key[2] - len(g["parts"])}
              for key, g in sorted(groups.items()) if g["size"] >= min_model]
    return models, projectors


def slug(*parts):
    s = "-".join(re.sub(r"[^a-z0-9._-]+", "-", p.lower()).strip("-._") for p in parts if p)
    return s[:56].strip("-._") or "profile"


def strata_config(root, parts):
    """An existing Strata config that already names this model (any part of a split one: Strata may name a later part). Its format belongs to Strata, so none is invented here."""
    for f in sorted(glob.glob(os.path.join(glob.escape(root), "terminal", "strata*.json"))):
        try:
            with open(f) as fh:
                args = json.load(fh).get("args", [])
            if {os.path.basename(str(a)) for a in args} & {os.path.basename(p) for p in parts}:
                return f
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    return None


def build_profile(name, eng, model, projectors, port, pd):
    """(profile, {path: content} to create beside it) or (None, reason)."""
    e, binary, kind = eng["entry"], eng["binary"], eng["entry"]["kind"]
    engine = {"llama": "llama.cpp", "radiance": "Radiance", "strata": "Strata"}[kind]
    if eng["version"] != "?":
        engine += f" {eng['version']}"
    if kind == "llama":
        backend = re.search(r"\((\w+)\)", e["name"])
        engine += f" ({backend.group(1)})" if backend else ""
    p = {"title": f"{model['name']} ({e['name']})", "engine": engine, "model": os.path.basename(model["path"]), "kind": kind, "port": port,
         "health": "/health" if kind == "llama" else "/v1/models", "ready_timeout_s": 900 if kind == "strata" else 600,
         "cwd": e["path"], "env": {}, "files": list(model["parts"]), "generated": True,
         "notes": "Generated by detect with the engine's default settings; not tested. Check the GPU device, context and slots."}
    create = {}
    if kind == "llama":
        p["argv"] = [binary, "-m", model["path"], "--host", "0.0.0.0", "--port", str(port), "--alias", model["name"],
                     "--metrics"]  # owner's standing preference: metrics always on for llama.cpp profiles
        near = [x for x in projectors if x.endswith(".gguf") and os.path.dirname(x) == os.path.dirname(model["path"])]
        if len(near) == 1:
            p["argv"] += ["--mmproj", near[0]]
            p["files"] += near
        elif near:
            p["notes"] += f" {len(near)} multimodal projectors in the model folder; none chosen."
    elif kind == "radiance":
        cfg = f"{pd}/radiance/{name}.yaml"
        create[cfg] = ("server:\n  host: 0.0.0.0\n"
                       f"  port: {port}\n"
                       "models:\n"
                       f"  {json.dumps(model['name'])}:\n"
                       f"    model: {model['path']}\n")
        p["argv"] = [binary, "--config", cfg]
        p["files"].append(cfg)
        home = os.path.join(os.path.dirname(os.path.dirname(binary)), "radiance_home")
        if not os.path.isdir(home):
            home = os.path.join(e["path"], "share", "radiance")
        if os.path.isdir(home):
            p["env"]["RADIANCE_HOME"] = home
        p["strict_port"] = True
    else:
        cfg = strata_config(e["path"], model["parts"])
        if not cfg:
            return None, "no Strata config names this model; create one, then write the profile by hand"
        term = os.path.join(e["path"], "terminal")
        p["cwd"] = term
        p["argv"] = [f"{term}/.venv/bin/python", f"{term}/serve/server.py", "--engine", "strata", "--config", cfg, "--port", str(port)]
        p["files"].append(cfg)
    return p, create


def unit_engine(u):
    """The engine entry for the program a unit runs, or None when it may not be run for its version."""
    binary = u["program"]
    if u["kind"] == "strata":                              # .../terminal/serve/server.py -> .../terminal/bin/strata
        binary = os.path.join(os.path.dirname(os.path.dirname(binary)), "bin", "strata")
    if not trusted(os.path.realpath(binary)):
        return None
    e, ver = engine_entry(binary, u["kind"])
    return {"entry": e, "binary": binary, "version": ver}


def unit_profile(u, eng):
    """A profile that runs what the unit runs."""
    kind = u["kind"]
    engine = {"llama": "llama.cpp", "radiance": "Radiance", "strata": "Strata"}[kind]
    if eng and eng["version"] != "?":
        engine += f" {eng['version']}"
    if eng and kind == "llama":
        backend = re.search(r"\((\w+)\)", eng["entry"]["name"])
        engine += f" ({backend.group(1)})" if backend else ""
    p = {"title": u["unit"].removesuffix(".service"), "engine": engine,
         "model": os.path.basename(u["models"][0]) if u["models"] else "?", "kind": kind, "port": u["port"],
         "health": "/health" if kind == "llama" else "/v1/models", "ready_timeout_s": 900 if kind == "strata" else 600,
         "cwd": u["cwd"], "env": u["env"], "argv": u["argv"], "files": u["files"], "generated": True,
         "source": {"unit": u["unit"], "scope": u["scope"], "active": u["active"], "enabled": u["enabled"]},
         "notes": " ".join([f"Copied from {u['unit']} ({'running' if u['active'] else 'not running'} when detected)."] + u["notes"])}
    if kind == "radiance":
        p["strict_port"] = True
    return p


def same_unit(profiles, u):
    """Name of an existing profile made from this unit, or running exactly its command."""
    for name, p in profiles.items():
        s = p.get("source") or {}
        if (s.get("unit"), s.get("scope")) == (u["unit"], u["scope"]):
            return name
        if [boxconfig.ex(a) for a in p.get("argv", [])] == u["argv"] and {k: boxconfig.ex(v) for k, v in p.get("env", {}).items()} == u["env"]:
            return name
    return None


def covered(profiles, eng, model):
    """Name of an existing profile that already runs this engine on this model."""
    def real(s):
        return os.path.realpath(boxconfig.ex(s))
    term = real(os.path.join(eng["entry"]["path"], "terminal")) + "/"
    for name, p in profiles.items():
        argv = [boxconfig.ex(a) for a in p.get("argv", [])]
        if not argv:
            continue
        same_engine = any(same_binary(eng["binary"], a) for a in argv if os.path.isabs(a))
        if eng["entry"]["kind"] == "strata":
            same_engine = any(real(a).startswith(term) for a in argv[1:])
        if same_engine and real(model["path"]) in {real(f) for f in p.get("files", []) + argv}:
            return name
    return None


def compatible(engines, model):
    """Engines that can run this model, newest build first. Strata needs a config that already names the model."""
    def build(eng):
        m = re.search(r"build (\d+)", eng["version"])
        return int(m.group(1)) if m else 0
    out = []
    for eng in engines:
        if eng["entry"]["kind"] == "strata":
            if strata_config(eng["entry"]["path"], model["parts"]):
                out.append(eng)
        elif eng["entry"]["kind"] == model["kind"]:
            out.append(eng)
    return sorted(out, key=build, reverse=True)


def found(cfg, min_model, min_projector):
    engines = detect_engines(cfg)
    models, projectors = scan_models(cfg["model_dirs"], min_model, min_projector)
    return engines, [m for m in models if not m["missing"]], projectors


def choices(min_model=MIN_MODEL, min_projector=MIN_PROJECTOR):
    """What a new profile can be made from: each engine with the models it can run."""
    engines, models, _ = found(boxconfig.load(), min_model, min_projector)
    out = []
    for eng in engines:
        ok = [{"name": m["name"], "path": m["path"]} for m in models if compatible([eng], m)]
        out.append({"name": eng["entry"]["name"], "kind": eng["entry"]["kind"], "models": ok})
    return {"engines": out}


def new_profile(pd, name, engine, model_path, problems, min_model=MIN_MODEL, min_projector=MIN_PROJECTOR):
    """Write one profile for an engine and model that detection found. Nothing from the request reaches the command."""
    cfg = boxconfig.load()
    engines, models, projectors = found(cfg, min_model, min_projector)
    eng = next((e for e in engines if e["entry"]["name"] == engine), None)
    model = next((m for m in models if m["path"] == model_path), None)
    if not eng or not model or not compatible([eng], model):
        raise SystemExit("choose an engine and a model it can run from the list")
    p, create = build_profile(name, eng, model, projectors, cfg["port"], pd)
    if p is None:
        raise SystemExit(create)
    p["title"] = f"{name}: {p['title']}"
    p["notes"] = p["notes"].replace("Generated by detect", "Created")
    bad = problems(dict(p, files=[f for f in p["files"] if f not in create]))
    if bad:
        raise SystemExit("; ".join(bad))
    for dest, content in create.items():
        if not create_file(dest, content):
            raise SystemExit(f"{dest} already exists")
    if not create_file(f"{pd}/{name}.json", json.dumps(p, indent=1) + "\n"):
        raise SystemExit(f"{name} already exists")


def add_engines():
    """Append engines that are installed but not in the config file. Existing entries and other keys are kept; a .bak is left."""
    path = boxconfig.path()
    if not os.path.exists(path):
        raise SystemExit(f"no config file at {path}: run `detect --write` first")
    cfg = boxconfig.load()
    with open(path) as fh:
        old = fh.read()
    raw = json.loads(old)
    engines = list(cfg["engines"])
    have = {(boxconfig.ex(e["path"]), e["match"]) for e in engines}
    names, added = {e["name"] for e in engines}, []
    for eng in detect_engines(cfg):
        e = eng["entry"]
        if (e["path"], e["match"]) in have:
            continue
        if e["name"] in names:
            e["name"] += f" [{os.path.basename(e['path'])}]"
        if e["name"] in names:
            continue
        names.add(e["name"])
        added.append(dict(name=e["name"], **{k: v for k, v in e.items() if k != "name"}))
    if added:
        raw["engines"] = raw.get("engines", engines) + added
        with open(path + ".bak", "w") as fh:
            fh.write(old)
        with open(path, "w") as fh:
            fh.write(json.dumps(raw, indent=1) + "\n")
    return {"config_path": path, "added": [e["name"] for e in added]}


def existing_profiles(pd):
    out = {}
    for f in sorted(glob.glob(os.path.join(glob.escape(pd), "*.json"))):
        name = os.path.basename(f)[:-5]
        if name == "state":
            continue
        try:
            with open(f) as fh:
                out[name] = json.load(fh)
        except (OSError, ValueError):
            out[name] = {}
    return out


def create_file(dest, content):
    """Write a new file; an existing one is left alone (returns False)."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        with open(dest, "x") as f:
            f.write(content)
    except FileExistsError:
        return False
    return True


def run(pd, problems, write=False, min_model=MIN_MODEL, min_projector=MIN_PROJECTOR, move_models=False):
    cfg = boxconfig.load()
    moves = consolidate.plan(cfg, min_model, min_projector)
    if move_models:                                     # first, so the profiles below name the new paths
        consolidate.apply(moves)
    engines = detect_engines(cfg)
    models, projectors = scan_models(cfg["model_dirs"], min_model, min_projector)
    have = existing_profiles(pd)
    proposed, skipped, taken = {}, [], set(have)

    def free(base):
        name, n = base, 2
        while name in taken or os.path.exists(f"{pd}/radiance/{name}.yaml"):
            name, n = f"{base}-{n}", n + 1
        return name

    units, unit_skips = unitscan.scan()
    skipped += unit_skips
    ports = []
    for u in units:
        old = same_unit(have, u)
        if old:
            skipped.append({"unit": u["unit"], "active": u["active"], "reason": f"profile {old} already covers it"})
            continue
        eng = unit_engine(u)
        if eng and not any(same_binary(eng["binary"], e["binary"]) for e in engines):
            if eng["entry"]["name"] in {e["entry"]["name"] for e in engines}:
                eng["entry"]["name"] += f" [{u['unit'].removesuffix('.service')}]"
            engines.append(eng)
        p = unit_profile(u, eng)
        name = free(slug(u["unit"].removesuffix(".service")))
        taken.add(name)
        have[name] = p                                  # so its model gets no second, default-settings profile below
        if p["port"] != cfg["port"]:
            p["notes"] += f" Serves on port {p['port']}, not the box's usual {cfg['port']}."
            ports.append(p["port"])
        proposed[name] = {"profile": p, "create": {}, "problems": problems(p), "unit": u["unit"], "unit_active": u["active"]}
    note = None
    if units:
        note = "This box has engine services, so no profile was made from model files. Create more with New profile on the page."
    for model in [] if units else models:
        if model["missing"]:
            skipped.append({"model": model["path"], "reason": f"{model['missing']} split part(s) missing"})
            continue
        usable = compatible(engines, model)
        if not usable:
            if model["kind"] == "strata" and any(e["entry"]["kind"] == "strata" for e in engines):
                skipped.append({"model": model["path"], "reason": "no Strata config names this model; create one, then make the profile"})
            continue
        old = next((n for n in (covered(have, e, model) for e in usable) if n), None)
        if old:
            skipped.append({"model": model["path"], "reason": f"profile {old} already covers it"})
            continue
        eng = usable[0]                                     # one per model; other engines through New profile
        base = slug(model["name"], os.path.basename(eng["entry"]["match"]) if eng["entry"]["kind"] == "llama" else eng["entry"]["kind"])
        name = free(base)
        p, extra = build_profile(name, eng, model, projectors, cfg["port"], pd)
        if p is None:
            skipped.append({"model": model["path"], "engine": eng["entry"]["name"], "reason": extra})
            continue
        taken.add(name)
        bad = problems(dict(p, files=[f for f in p["files"] if f not in extra]))    # as `check`, minus files not written yet
        proposed[name] = {"profile": p, "create": extra, "problems": bad}

    new_cfg = {k: cfg[k] for k in ("model_dirs", "search_roots", "port", "extra_ports", "page_port", "gpu_pci", "gpus")}
    new_cfg["extra_ports"] = list(dict.fromkeys(new_cfg["extra_ports"] + ports))
    new_cfg = dict(engines=[dict(name=e["entry"]["name"], **{k: v for k, v in e["entry"].items() if k != "name"}) for e in engines], **new_cfg)
    result = {"config_path": boxconfig.path(), "config": new_cfg, "moves": moves, "profiles": proposed, "skipped": skipped, "note": note, "written": [], "not_written": []}
    if not write:
        return result

    def put(dest, content):
        result["written" if create_file(dest, content) else "not_written"].append(dest)

    if engines:
        put(boxconfig.path(), json.dumps(new_cfg, indent=1) + "\n")
    else:
        result["not_written"].append(boxconfig.path())      # an empty engine list would only hide the defaults
    for name, item in proposed.items():
        if item["problems"]:
            result["not_written"].append(f"{pd}/{name}.json")
            continue
        for dest, content in item["create"].items():
            put(dest, content)
        put(f"{pd}/{name}.json", json.dumps(item["profile"], indent=1) + "\n")
    return result
