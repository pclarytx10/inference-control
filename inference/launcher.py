#!/usr/bin/env python3
"""Inference launcher: one service, many engines, chosen by a saved profile.
  launcher.py run                 start the engine named in ~/inference-profiles/active (exec'd, so systemd tracks it)
  launcher.py check [NAME ...]    validate profiles (files exist) and print the command each would run; starts nothing
  launcher.py list                profiles + active + service/health state as JSON (read by the status page)
  launcher.py switch NAME         make NAME active, restart inference.service, wait until healthy, roll back if it fails
A profile is ~/inference-profiles/NAME.json: title, engine, model, port, health, cwd, env, argv, files, ready_timeout_s, notes.
  launcher.py copy SRC NEW        duplicate a profile (and its own config file) under a new name
  launcher.py set NAME            change settings listed in catalog.py (value null = remove, the engine default applies); JSON on stdin
  launcher.py revert NAME         undo the last edit (the last 10 versions are kept in ~/inference-profiles/.backup)
  launcher.py delete NAME         delete a profile (never the active one); the file is moved to ~/inference-profiles/deleted/
  launcher.py choices             the engines found on this box and the models each can run, as JSON
  launcher.py new NAME            a new profile with default settings; reads {"engine": ..., "model": ...} from stdin, both from `choices`
  launcher.py detect [--write] [--consolidate]   propose a config, profiles and model moves for this box as JSON; --write creates the
                                  missing files, --consolidate moves stray model files into the model folders (see detect.py)
  launcher.py detect --add-engines   add newly installed engines to the existing config file
A profile made by detect from a systemd unit names it under "source". While such a unit is running or enabled, switch and run
refuse: the profile would start a second model beside it.
Web/CLI callers only ever pass a profile NAME and declared setting values; commands come from the saved files, never from a request.
Settings a profile exposes are listed under "params" (label, type int|enum|model, limits, and where the value lives: an argv flag,
a key in a Radiance YAML file, or a key in a Strata JSON file). Values are validated against those limits."""
import fcntl, json, os, re, shutil, socket, subprocess, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boxconfig, catalog, unitscan

HOME = os.path.expanduser("~")
PD = f"{HOME}/inference-profiles"
ACTIVE, STATE, LOCK, LOG = f"{PD}/active", f"{PD}/state.json", f"{PD}/.lock", f"{PD}/switch.log"
UNIT = "inference.service"
LEGACY = ["strata@inkling.service", "q27-bench.service", "radiance-bench.service"]
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,60}$")


def ex(s):
    return os.path.expandvars(os.path.expanduser(str(s)))


def names():
    return sorted(f[:-5] for f in os.listdir(PD) if f.endswith(".json") and f != "state.json" and NAME_RE.match(f[:-5]))


def load(name):
    if not NAME_RE.match(name or "") or name not in names():
        raise SystemExit(f"unknown profile: {name!r} (have: {', '.join(names())})")
    p = json.load(open(f"{PD}/{name}.json"))
    p["name"] = name
    return p


def problems(p):
    out = []
    argv = [ex(a) for a in p["argv"]]
    if not os.path.exists(argv[0]):
        out.append(f"missing program {argv[0]}")
    for f in p.get("files", []):
        if not os.path.exists(ex(f)):
            out.append(f"missing {ex(f)}")
    if p.get("cwd") and not os.path.isdir(ex(p["cwd"])):
        out.append(f"missing folder {ex(p['cwd'])}")
    return out


def unit_conflicts():
    sources = []
    for n in names():
        try:
            sources.append(load(n).get("source") or {})
        except (OSError, ValueError, AttributeError):
            pass
    return unitscan.conflicts(sources)


def active():
    try:
        return open(ACTIVE).read().strip()
    except OSError:
        return None


def health(p, timeout=3):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{p['port']}{p.get('health', '/v1/models')}", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def sctl(*a):
    return subprocess.run(["systemctl", *a], capture_output=True, text=True).stdout.strip()


def state(**kw):
    kw["time"] = time.strftime("%F %T")
    json.dump(kw, open(STATE, "w"))


def log(msg):
    with open(LOG, "a") as f:
        f.write(f"{time.strftime('%F %T')} {msg}\n")


def port_free(port, reuse):
    s = socket.socket()
    try:
        if reuse:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def wait_port(p):
    """The previous engine may still be shutting down, and some engines (Radiance) cannot bind while the old connections linger in TIME_WAIT."""
    for reuse, limit in ((True, 150), (False, 90) if p.get("strict_port") else (True, 0)):
        t0 = time.time()
        while not port_free(p["port"], reuse) and time.time() - t0 < limit:
            time.sleep(2)
        if time.time() - t0 > 2:
            print(f"inference: waited {time.time() - t0:.0f} s for port {p['port']}", flush=True)


def cmd_run():
    if not active():
        raise SystemExit("no active profile: choose one with `launcher.py switch NAME` or on the status page")
    p = load(active())
    found = unit_conflicts()
    if found:
        raise SystemExit("refusing to start: " + unitscan.advice(found))
    bad = problems(p)
    if bad:
        raise SystemExit("profile " + p["name"] + " cannot start: " + "; ".join(bad))
    argv = [ex(a) for a in p["argv"]]
    env = dict(os.environ)
    env.update({k: ex(v) for k, v in p.get("env", {}).items()})
    wait_port(p)
    os.chdir(ex(p.get("cwd", HOME)))
    print(f"inference: profile {p['name']} ({p.get('title', '')}): {' '.join(argv)}", flush=True)
    os.execvpe(argv[0], argv, env)


def cmd_check(sel):
    rc = 0
    for n in sel or names():
        p = load(n)
        bad = problems(p)
        print(f"{'OK  ' if not bad else 'FAIL'} {n}: {p.get('title', '')}  [{p.get('engine', '')}] port {p['port']}")
        print("     " + " ".join(ex(a) for a in p["argv"]))
        for b in bad:
            print("     !! " + b)
            rc = 1
    return rc


def model_files(ext):
    out = []
    for md in boxconfig.load()["model_dirs"]:
        if ext not in md["extensions"]:
            continue
        for root, dirs, files in os.walk(ex(md["path"])):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            out += [os.path.join(root, f) for f in files if f.endswith(ext) and os.path.getsize(os.path.join(root, f)) > 200 * 1024 * 1024]
    return sorted(out)


def cfg_path(p):
    argv = [ex(a) for a in p["argv"]]
    return argv[argv.index("--config") + 1] if "--config" in argv else None


def options(p):
    return catalog.KINDS.get(p.get("kind"), [])


# ---- reading and writing one option, wherever it lives -------------------------------------------------------------------------
def _yaml_lines(path):
    return open(path).read().split("\n")


def _yaml_find(lines, sec, key):
    """(line index of key or None, index to insert at) for key inside section sec (sec 'models' = the first model block's keys)."""
    start = next((i for i, l in enumerate(lines) if re.match(rf"^{sec}:\s*$", l)), None)
    if start is None:
        return None, None
    base = 0
    j = start + 1
    if sec == "models":                       # models: / NAME: / key: value
        while j < len(lines) and (not lines[j].strip() or lines[j].lstrip().startswith("#")):
            j += 1
        if j >= len(lines):
            return None, None
        base = len(lines[j]) - len(lines[j].lstrip())
        j += 1
    indent = None
    last = start if sec != "models" else j - 1
    for k in range(j, len(lines)):
        l = lines[k]
        if not l.strip() or l.lstrip().startswith("#"):
            continue
        ind = len(l) - len(l.lstrip())
        if ind <= (base if sec == "models" else 0):
            break
        indent = indent if indent is not None else ind
        last = k
        if ind == indent and re.match(rf"^\s*{re.escape(key)}:", l):
            return k, None
    return None, (last + 1, indent if indent is not None else (base + 2 if sec == "models" else 2))


def read_opt(p, o):
    w = o["where"]
    try:
        if "flags" in w:
            argv = [ex(a) for a in p["argv"]]
            for f in w["flags"]:
                if f in argv:
                    return (True, True) if o["type"] == "bool" else (True, argv[argv.index(f) + 1])
            return False, None
        if "yaml" in w:
            lines = _yaml_lines(cfg_path(p))
            k, _ = _yaml_find(lines, *w["yaml"])
            if k is None:
                return False, None
            v = lines[k].split(":", 1)[1].split(" #")[0].strip()
            return True, (v.lower() == "true") if o["type"] == "bool" else v
        d = json.load(open(cfg_path(p)))
        if "json" in w:
            return (w["json"] in d), d.get(w["json"])
        if "json_env" in w:
            v = (d.get("env") or {}).get(w["json_env"])
            return (v is not None), (v in ("1", "true", 1, True)) if v is not None else None
        if "arg" in w:
            a = d.get("args", [])
            if w["arg"] in a:
                return (True, True) if o["type"] == "bool" else (True, a[a.index(w["arg"]) + 1])
            return False, None
    except Exception:
        return False, None
    return False, None


def check_value(o, v):
    t = o["type"]
    lab = o["label"]
    if t == "bool":
        if v is not True:
            raise SystemExit(f"{lab}: on or off only")
        return True
    if t == "int":
        if isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()):
            v = int(v)
        if not isinstance(v, int) or isinstance(v, bool) or not o["min"] <= v <= o["max"]:
            raise SystemExit(f"{lab}: whole number {o['min']} to {o['max']}")
        return v
    if t == "float":
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise SystemExit(f"{lab}: a number {o['min']} to {o['max']}")
        if not o["min"] <= v <= o["max"]:
            raise SystemExit(f"{lab}: a number {o['min']} to {o['max']}")
        return v
    if t == "enum":
        if v not in o["values"]:
            raise SystemExit(f"{lab}: choose one of {', '.join(o['values'])}")
        return v
    if t == "text":
        if not isinstance(v, str) or not re.fullmatch(o["pattern"], v):
            raise SystemExit(f"{lab}: contains characters that are not allowed")
        return v
    if t == "model":
        if v not in model_files(o["ext"]):
            raise SystemExit(f"{lab}: not a model file found on this machine")
        return v
    raise SystemExit("unsupported setting type")


def _fmt(v):
    return "true" if v is True else "false" if v is False else str(v)


def write_opt(p, o, v):
    """v None removes the option (the engine's own default applies)."""
    w = o["where"]
    if "flags" in w:
        argv = p["argv"]
        idx = next((i for i, a in enumerate(argv) if ex(a) in w["flags"]), None)
        if idx is not None:
            del argv[idx:idx + (1 if o["type"] == "bool" else 2)]
        if v is not None:
            argv += [w["flags"][0]] if o["type"] == "bool" else [w["flags"][0], _fmt(v)]
            if idx is not None:                       # keep its place in the command
                add = argv[-1 if o["type"] == "bool" else -2:]
                del argv[-len(add):]
                argv[idx:idx] = add
        return
    if "yaml" in w:
        path = cfg_path(p)
        lines = _yaml_lines(path)
        k, ins = _yaml_find(lines, *w["yaml"])
        if v is None:
            if k is not None:
                del lines[k]
        elif k is not None:
            lines[k] = re.sub(r":.*$", ": " + _fmt(v), lines[k], count=1)
        else:
            if ins is None:
                sec = w["yaml"][0]
                if sec == "models":
                    raise SystemExit("this config has no model block")
                lines[len(lines) - (1 if lines and lines[-1] == "" else 0):0] = [f"{sec}:", f"  {w['yaml'][1]}: {_fmt(v)}"]
            else:
                lines.insert(ins[0], " " * ins[1] + f"{w['yaml'][1]}: {_fmt(v)}")
        open(path, "w").write("\n".join(lines))
        return
    path = cfg_path(p)
    d = json.load(open(path))
    if "json" in w:
        d.pop(w["json"], None) if v is None else d.__setitem__(w["json"], v)
    elif "json_env" in w:
        env = d.setdefault("env", {})
        env.pop(w["json_env"], None) if v is None else env.__setitem__(w["json_env"], "1" if v else "0")
    else:
        for key in ("args", "args_written"):
            a = d.get(key)
            if a is None:
                continue
            if w["arg"] in a:
                i = a.index(w["arg"])
                del a[i:i + (1 if o["type"] == "bool" else 2)]
            else:
                i = len(a)
            if v is not None:
                a[i:i] = [w["arg"]] if o["type"] == "bool" else [w["arg"], _fmt(v)]
    json.dump(d, open(path, "w"), indent=1)


# ---- backups, copy, set, revert, delete -----------------------------------------------------------------------------------------
BK = f"{PD}/.backup"


def backup(name, p):
    ts = time.strftime("%Y%m%d-%H%M%S")
    d = f"{BK}/{name}/{ts}"
    os.makedirs(d, exist_ok=True)
    shutil.copy(f"{PD}/{name}.json", d)
    cfg = cfg_path(p)
    if cfg and os.path.exists(cfg):
        shutil.copy(cfg, f"{d}/config{os.path.splitext(cfg)[1]}")
    for old in sorted(os.listdir(f"{BK}/{name}"))[:-10]:
        shutil.rmtree(f"{BK}/{name}/{old}", ignore_errors=True)


def own_config(name, p):
    """Give the profile its own config file, so edits never reach a file another service (e.g. production Strata) uses."""
    cfg = cfg_path(p)
    if cfg and not cfg.startswith(PD):
        sub = {"strata": "strata", "radiance": "radiance"}.get(p.get("kind"), "other")
        os.makedirs(f"{PD}/{sub}", exist_ok=True)
        dst = f"{PD}/{sub}/{name}{os.path.splitext(cfg)[1]}"
        shutil.copy(cfg, dst)
        p["argv"][p["argv"].index("--config") + 1] = dst


def is_copy(p):
    return bool(p.get("copy_of"))


def cmd_copy(src, new):
    if not NAME_RE.match(new or ""):
        raise SystemExit("name: lowercase letters, digits, . _ - only")
    if new in names():
        raise SystemExit(f"{new} already exists")
    p = load(src)
    del p["name"]
    cfg = cfg_path(p)
    if cfg:
        dst = f"{PD}/{os.path.basename(os.path.dirname(cfg)) if cfg.startswith(PD) else p.get('kind', 'other')}/{new}{os.path.splitext(cfg)[1]}"
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(cfg, dst)
        p["argv"][p["argv"].index("--config") + 1] = dst
    p["copy_of"] = src
    p["title"] = f"{p.get('title', src)} (copy)"
    json.dump(p, open(f"{PD}/{new}.json", "w"), indent=1)
    print(f"created {new}")


def cmd_set(name):
    p = load(name)
    req = json.load(sys.stdin)
    vals = req.get("values", {})
    opts = {o["key"]: o for o in options(p)}
    unknown = [k for k in vals if k not in opts]
    if unknown:
        raise SystemExit("unknown setting: " + ", ".join(unknown))
    clean = {k: (None if v is None else check_value(opts[k], v)) for k, v in vals.items()}   # validate everything first
    backup(name, p)
    own_config(name, p)
    for k, v in clean.items():
        write_opt(p, opts[k], v)
    if str(req.get("title") or "").strip():
        p["title"] = str(req["title"]).strip()[:80]
    del p["name"]
    json.dump(p, open(f"{PD}/{name}.json", "w"), indent=1)
    print("saved")


def cmd_revert(name):
    load(name)
    if not os.path.isdir(f"{BK}/{name}") or not os.listdir(f"{BK}/{name}"):
        raise SystemExit("nothing to undo")
    last = sorted(os.listdir(f"{BK}/{name}"))[-1]
    d = f"{BK}/{name}/{last}"
    prof = json.load(open(f"{d}/{name}.json"))
    cfgs = [f for f in os.listdir(d) if f.startswith("config")]
    if cfgs:
        cur = json.load(open(f"{PD}/{name}.json"))
        dst = cfg_path(cur)
        if dst and dst.startswith(PD):
            shutil.copy(f"{d}/{cfgs[0]}", dst)
    shutil.copy(f"{d}/{name}.json", f"{PD}/{name}.json")
    shutil.rmtree(d)
    print("restored the version from " + last)


def cmd_delete(name):
    load(name)
    if active() == name:
        raise SystemExit("this profile is active; switch to another first")
    p = load(name)
    cfg = cfg_path(p)
    gone = f"{PD}/deleted"
    os.makedirs(gone, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if cfg and cfg.startswith(PD) and os.path.basename(cfg).startswith(name + ".") and os.path.exists(cfg):
        os.replace(cfg, f"{gone}/{stamp}-{os.path.basename(cfg)}")
    os.replace(f"{PD}/{name}.json", f"{gone}/{stamp}-{name}.json")
    shutil.rmtree(f"{BK}/{name}", ignore_errors=True)
    print("deleted")


def cmd_new(name):
    import detect
    req = json.load(sys.stdin)
    if not NAME_RE.match(name or "") or name == "state":
        raise SystemExit("name: lowercase letters, digits, . _ - only")
    if name in names():
        raise SystemExit(f"{name} already exists")
    detect.new_profile(PD, name, str(req.get("engine", "")), str(req.get("model", "")), problems)
    print(f"created {name}")


def cmd_list():
    act = active()
    svc = sctl("is-active", UNIT)
    try:
        st = json.load(open(STATE))
    except Exception:
        st = None
    rows = []
    for n in names():
        p = load(n)
        rows.append({"name": n, "title": p.get("title"), "engine": p.get("engine"), "model": p.get("model"), "port": p["port"],
                     "notes": p.get("notes"), "problems": problems(p), "copy": is_copy(p), "copy_of": p.get("copy_of"),
                     "source_unit": (p.get("source") or {}).get("unit"),
                     "has_backup": os.path.isdir(f"{BK}/{n}") and bool(os.listdir(f"{BK}/{n}")),
                     "options": [dict(o, **dict(zip(("set", "value"), read_opt(p, o)))) for o in options(p)]})
    cur = next((r for r in rows if r["name"] == act), None)
    up = bool(cur and svc == "active" and health(load(act), 2))
    print(json.dumps({"active": act, "service": svc, "healthy": up, "switch": st, "profiles": rows,
                      "legacy_active": [u for u in LEGACY if sctl("is-active", u) == "active"],
                      "unit_conflicts": [{"unit": u, "scope": s, "why": w} for u, s, w in unit_conflicts()]}))


def wait_ready(p, limit):
    t0 = time.time()
    while time.time() - t0 < limit:
        if health(p):
            return True
        if sctl("is-active", UNIT) in ("failed", "inactive"):
            return False
        time.sleep(3)
    return False


def cmd_switch(name, force=False):
    new = load(name)
    lock = open(LOCK, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit("another switch is already running")
    leg = [u for u in LEGACY if sctl("is-active", u) == "active"]
    if leg:
        state(state="failed", profile=name, error=f"old service still running: {', '.join(leg)}; cut over first")
        raise SystemExit(f"refusing: {', '.join(leg)} is active (it would be stopped; cut over first)")
    found = unit_conflicts()
    if found:
        state(state="failed", profile=name, error=unitscan.advice(found))
        raise SystemExit("refusing: " + unitscan.advice(found))
    if sctl("is-active", UNIT) in ("inactive", "failed") and not port_free(new["port"], True):
        err = f"something other than {UNIT} is listening on port {new['port']}; stop it first"
        state(state="failed", profile=name, error=err)
        raise SystemExit("refusing: " + err)
    bad = problems(new)
    if bad:
        state(state="failed", profile=name, error="; ".join(bad))
        raise SystemExit("; ".join(bad))
    prev = active()
    if prev == name and not force and sctl("is-active", UNIT) == "active" and health(new):
        state(state="ready", profile=name)
        print("already running")
        return
    log(f"switch {prev} -> {name}")
    state(state="switching", profile=name, previous=prev)
    open(ACTIVE, "w").write(name + "\n")
    subprocess.run(["sudo", "-n", "/usr/bin/systemctl", "reset-failed", UNIT], check=False)   # a deliberate switch must not hit systemd's start-rate limit
    subprocess.run(["sudo", "-n", "/usr/bin/systemctl", "restart", UNIT], check=False)
    if wait_ready(new, new.get("ready_timeout_s", 600)):
        state(state="ready", profile=name, previous=prev)
        log(f"{name} ready")
        return
    err = f"{name} did not become healthy"
    log(err)
    if prev and prev != name:
        open(ACTIVE, "w").write(prev + "\n")
        subprocess.run(["sudo", "-n", "/usr/bin/systemctl", "reset-failed", UNIT], check=False)
        subprocess.run(["sudo", "-n", "/usr/bin/systemctl", "restart", UNIT], check=False)
        back = wait_ready(load(prev), load(prev).get("ready_timeout_s", 600))
        err += f"; went back to {prev}: {'ok' if back else 'ALSO FAILED'}"
        log(err)
    state(state="failed", profile=name, previous=prev, error=err)
    sys.exit(1)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        cmd_run()
    elif a[:1] == ["check"]:
        sys.exit(cmd_check(a[1:]))
    elif a[:1] == ["list"]:
        cmd_list()
    elif a == ["detect", "--add-engines"]:
        import detect
        print(json.dumps(detect.add_engines(), indent=1))
    elif a == ["choices"]:
        import detect
        print(json.dumps(detect.choices()))
    elif a[:1] == ["new"] and len(a) == 2:
        cmd_new(a[1])
    elif a[:1] == ["detect"] and set(a[1:]) <= {"--write", "--consolidate"}:
        import detect
        print(json.dumps(detect.run(PD, problems, write="--write" in a, move_models="--consolidate" in a), indent=1))
    elif a[:1] == ["copy"] and len(a) == 3:
        cmd_copy(a[1], a[2])
    elif a[:1] == ["set"] and len(a) == 2:
        cmd_set(a[1])
    elif a[:1] == ["revert"] and len(a) == 2:
        cmd_revert(a[1])
    elif a[:1] == ["delete"] and len(a) == 2:
        cmd_delete(a[1])
    elif a[:1] == ["switch"] and len(a) in (2, 3):
        cmd_switch(a[1], force=a[2:] == ["--force"])
    else:
        sys.exit(__doc__)
