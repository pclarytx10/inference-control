"""Engine services already on the box: find the systemd units that run llama-server, Radiance or Strata, and say what each one
runs. Unit files are read from disk; the only systemctl calls are queries (is-active, is-enabled, list-units). Nothing is ever
started, stopped, enabled or edited. Values that look like secrets are never returned."""
import getpass, glob, os, pwd, re, shlex, shutil, subprocess

SYSTEM_DIRS = ["/etc/systemd/system", "/run/systemd/system", "/usr/local/lib/systemd/system", "/usr/lib/systemd/system", "/lib/systemd/system"]
USER_DIRS = ["~/.config/systemd/user", "/etc/systemd/user", "/run/systemd/user", "~/.local/share/systemd/user",
             "/usr/local/lib/systemd/user", "/usr/lib/systemd/user"]                     # highest precedence first
ENGINES = {"llama-server": "llama", "radiance": "radiance"}
WRAPPERS = {"env", "numactl", "taskset", "nice", "ionice", "chrt", "stdbuf"}
SHELLS = {"sh", "bash", "dash", "zsh"}
PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
SECRET_NAME = re.compile(r"API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|_KEY$|TOKEN($|_)|SECRET|PASSW|PASS$|CREDENTIAL|AUTH|COOKIE|_PAT$", re.I)
SECRET_FLAG = re.compile(r"^--?(api[-_]key|hf[-_]token|hft|token|access[-_]key|[\w-]*(password|secret|auth[-_]token))(=|$)", re.I)
SECRET_VALUE = re.compile(r"(^|=)(hf_|sk-|ghp_|gho_|github_pat_|xox[a-z]-|AKIA|Bearer )|://[^/@\s]+:[^/@\s]+@")
GATE = re.compile(r"^((LLAMA|RADIANCE|STRATA)\w*(KEY|TOKEN|AUTH)\w*|API_KEY)$", re.I)     # without it the server is open to anyone


class Skip(Exception):
    """Why a unit that runs an engine gets no profile. The message must never carry a value from the unit."""


def systemctl(scope, *args):
    env = dict(os.environ)
    if scope == "user":
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    try:
        return subprocess.run(["systemctl", *(["--user"] if scope == "user" else []), *args], capture_output=True, text=True,
                              env=env, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def dirs(scope):
    return [os.path.expanduser(d) for d in (USER_DIRS if scope == "user" else SYSTEM_DIRS)]


def state(scope, unit):
    """(is-active word, is-enabled word). Without a reachable manager, "enabled" is read from the .wants links."""
    active = systemctl(scope, "is-active", unit) or "unknown"
    enabled = systemctl(scope, "is-enabled", unit)
    if not enabled:
        linked = any(glob.glob(os.path.join(glob.escape(d), "*.wants", glob.escape(unit))) for d in dirs(scope))
        enabled = "enabled" if linked else "unknown"
    return active, enabled


def running(active):
    return active in ("active", "activating", "reloading")


def conflicts(sources):
    """[(unit, scope, why)] for source units that are running or would start at boot. A profile made from a unit must not run
    beside it: that would be a second model on the same GPU and port."""
    out, seen = [], set()
    for s in sources:
        unit, scope = s.get("unit"), s.get("scope", "system")
        if not unit or (scope, unit) in seen:
            continue
        seen.add((scope, unit))
        active, enabled = state(scope, unit)
        if running(active):
            out.append((unit, scope, "running"))
        elif enabled.startswith("enabled"):
            out.append((unit, scope, "enabled"))
    return out


def advice(found):
    cmds = [f"{'systemctl --user' if scope == 'user' else 'sudo systemctl'} disable --now {unit}" for unit, scope, _ in found]
    return (", ".join(f"{u} is {why}" for u, _, why in found) + "; a profile made from it would run a second model beside it. "
            "When it may go offline, run: " + " && ".join(cmds))


# ---- reading unit files ---------------------------------------------------------------------------------------------------------
def logical_lines(text):
    buf = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(("#", ";")):                       # also allowed in the middle of a continued line
            continue
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        yield buf + line
        buf = ""
    if buf:
        yield buf


def parse(paths):
    """{key: [values]} of the [Service] section of a unit and its drop-ins, in order. An empty value resets the list."""
    out = {}
    for path in paths:
        with open(path, errors="replace") as f:
            text = f.read()
        section = None
        for line in logical_lines(text):
            if line.startswith("["):
                section = line.strip("[]")
            elif section == "Service" and "=" in line:
                k, v = (x.strip() for x in line.split("=", 1))
                if v:
                    out.setdefault(k, []).append(v)
                else:
                    out[k] = []
    return out


def find_units(scope):
    """[(unit name, fragment path, instance, [drop-in paths])]. Masked units are left out."""
    files, instances = {}, set()
    for d in dirs(scope):
        for p in glob.glob(os.path.join(glob.escape(d), "*.service")):
            files.setdefault(os.path.basename(p), p)
        for p in glob.glob(os.path.join(glob.escape(d), "*.wants", "*@*.service")) + glob.glob(os.path.join(glob.escape(d), "*.requires", "*@*.service")):
            instances.add(os.path.basename(p))
    templates = {n for n in files if n.endswith("@.service")}
    for t in templates:
        listed = systemctl(scope, "list-units", "--all", "--plain", "--no-legend", t[:-len(".service")] + "*.service")
        instances.update(line.split()[0] for line in listed.splitlines() if line.split())
    names = {n: "" for n in files if n not in templates}
    for n in list(instances) + list(names):
        if "@" in n and not n.endswith("@.service"):
            names[n] = n.split("@", 1)[1][:-len(".service")]
    out = []
    for name in sorted(names):
        template = name.split("@", 1)[0] + "@.service" if "@" in name else None
        path = files.get(name) or files.get(template)
        if not path or os.path.realpath(path) == os.devnull:
            continue
        drop = {}
        for unit in filter(None, [template, name]):
            found = {}
            for d in dirs(scope):
                for p in glob.glob(os.path.join(glob.escape(d), glob.escape(unit) + ".d", "*.conf")):
                    found.setdefault(os.path.basename(p), p)
            drop.update(found)
        out.append((name, path, names[name], [drop[k] for k in sorted(drop)]))
    return out


def specifiers(value, name, instance, user, home):
    table = {"%": "%", "h": home, "u": user, "i": instance, "I": instance.replace("-", "/"), "n": name,
             "N": name[:-len(".service")], "p": name.split("@")[0].removesuffix(".service")}

    def one(m):
        if m.group(1) not in table:
            raise Skip(f"uses the specifier %{m.group(1)}, which detect does not expand")
        return table[m.group(1)]
    return re.sub(r"%(.)", one, value)


def words(value):
    try:
        return shlex.split(value)
    except ValueError:
        raise Skip("has quoting that detect cannot read") from None


def environment(unit, spec):
    """(variables, notes) from Environment= and EnvironmentFile=, which systemd applies in that order."""
    env, notes = {}, []
    for v in unit.get("Environment", []):
        env.update(w.split("=", 1) for w in words(spec(v)) if "=" in w)
    for v in unit.get("EnvironmentFile", []):
        optional, pattern = v.startswith("-"), spec(v.lstrip("-"))
        found = sorted(glob.glob(pattern))
        if not found and not optional:
            notes.append(f"Environment file {pattern} is missing.")
        for f in found:
            try:
                with open(f, errors="replace") as fh:
                    lines = list(logical_lines(fh.read()))
            except OSError:
                notes.append(f"Environment file {f} cannot be read; its variables are not in this profile.")
                continue
            for line in lines:
                k, eq, val = line.partition("=")
                if eq and re.fullmatch(r"[A-Za-z_]\w*", k.strip()):
                    val = val.strip()
                    env[k.strip()] = val[1:-1] if len(val) > 1 and val[0] == val[-1] and val[0] in "\"'" else val
    return env, notes


def substitute(argv, env):
    """systemd's variables: a word that is $NAME splits into words; ${NAME} is replaced in place; $$ is a dollar sign."""
    def value(name):
        if SECRET_NAME.search(name) and not name.upper().endswith(("_FILE", "_PATH")):
            raise Skip(f"passes the secret variable {name} on the command line; use a key file, then detect again")
        return env.get(name, "")
    out = []
    for w in argv:
        m = re.fullmatch(r"\$([A-Za-z_]\w*)", w)
        if m:
            out += value(m.group(1)).split()
        else:
            out.append(re.sub(r"\$\$|\$\{([A-Za-z_]\w*)\}", lambda m: value(m.group(1)) if m.group(1) else "$", w))
    return out


def engine_of(argv, cwd):
    """(kind, index of the engine program or Strata server script) or None."""
    base = os.path.basename(argv[0])
    wrapped = base in WRAPPERS
    for i, a in enumerate(argv):
        name = os.path.basename(a)
        if (i == 0 or wrapped) and name in ENGINES:
            return ENGINES[name], i
        script = os.path.normpath(os.path.join(cwd, a))
        if i < 3 or wrapped:
            if script.endswith("/serve/server.py") and flag(argv, "--engine") in (None, "strata") and (
                    flag(argv, "--engine") == "strata" or script.endswith("/terminal/serve/server.py")):
                return "strata", i
    if base in SHELLS and any(re.search(r"llama-server|\bradiance\b|serve/server\.py", a) for a in argv[1:]):
        raise Skip("starts its engine through a shell command; write the profile by hand")
    return None


def flag(argv, *names):
    for i, a in enumerate(argv):
        for n in names:
            if a == n and i + 1 < len(argv):
                return argv[i + 1]
            if a.startswith(n + "="):
                return a[len(n) + 1:]
    return None


def read_text(path):
    try:
        with open(path, errors="replace") as f:
            return f.read(1 << 20)
    except OSError:
        return ""


def read_unit(scope, name, path, instance, dropins):
    """What an engine unit runs, or None for a unit that runs something else. Raises Skip."""
    unit = parse([path] + dropins)
    commands = unit.get("ExecStart", [])
    mentions = any(re.search(r"llama-server|radiance|serve/server\.py", v) for v in commands + unit.get("Environment", []))
    if not mentions and not any(c.lstrip("-@:+!|").startswith("$") for c in commands):     # leave other services alone
        return None
    me = getpass.getuser()
    user = (unit.get("User") or [me if scope == "user" else "root"])[-1]
    try:
        home = os.path.expanduser("~") if user == me else pwd.getpwnam(user).pw_dir
    except KeyError:
        home = "/"

    def spec(v):
        return specifiers(v, name, instance, user, home)
    env, notes = environment(unit, spec)
    cwd = (unit.get("WorkingDirectory") or ["~" if scope == "user" else "/"])[-1].lstrip("-")
    cwd = home if cwd == "~" else spec(cwd)
    for command in commands:
        prefix = re.match(r"[-@:+!|]*", command).group(0)
        argv = words(spec(command[len(prefix):]))
        if "@" in prefix and len(argv) > 1:
            del argv[1]
        if ":" not in prefix:
            argv = argv[:1] + substitute(argv[1:], env)
        if not argv:
            continue
        hit = engine_of(argv, cwd)
        if hit:
            break
    else:
        return None
    kind, at = hit
    if not os.path.isabs(argv[0]):
        argv[0] = shutil.which(argv[0], path=PATH) or argv[0]

    # secrets: never copied; one that guards the server cannot be silently dropped either
    for i, a in enumerate(argv):
        assigned = re.match(r"([A-Za-z_]\w*)=", a)
        if SECRET_FLAG.match(a) or SECRET_VALUE.search(a) or (assigned and SECRET_NAME.search(assigned.group(1))):
            raise Skip("has a secret on its command line; use a key file (--api-key-file), then detect again")
    clean, dropped = {}, []
    for k, v in env.items():
        if (SECRET_NAME.search(k) and not k.upper().endswith(("_FILE", "_PATH"))) or SECRET_VALUE.search(v):
            if GATE.match(k):
                raise Skip(f"sets {k}; a profile without it would serve without that key. Use a key file, then detect again")
            dropped.append(k)
        else:
            clean[k] = v
    if dropped:
        notes.append(f"Left out, they look like secrets: {', '.join(sorted(dropped))}.")

    def absolute(p):
        return os.path.normpath(os.path.join(cwd, p))
    files, port, config = [], flag(argv, "--port"), None
    if "--config" in argv[:-1]:                          # the profile editor reads and copies this file, so give it in full
        i = argv.index("--config") + 1
        config = argv[i] = absolute(argv[i])
    elif flag(argv, "--config"):
        config = absolute(flag(argv, "--config"))
        i = next(i for i, a in enumerate(argv) if a.startswith("--config="))
        argv[i:i + 1] = ["--config", config]
    models = []
    if kind == "llama":
        port = port or clean.get("LLAMA_ARG_PORT") or "8080"
        model = flag(argv, "-m", "--model") or clean.get("LLAMA_ARG_MODEL")
        models = [absolute(model)] if model else []
        files = models + [absolute(x) for x in (flag(argv, "--mmproj", "-mm"), flag(argv, "-md", "--model-draft")) if x]
    elif kind == "radiance" and config:
        text = read_text(config)
        server = re.search(r"^server:[ \t]*\n((?:[ \t]+.*\n?|\s*\n)*)", text, re.M)
        found = server and re.search(r"^\s+port:\s*(\d+)", server.group(1), re.M)
        port = port or (found and found.group(1))
        models = [absolute(x.strip("\"'")) for x in re.findall(r"^\s+model:\s*([^\s#]+)", text, re.M) if "/" in x]
        files = [config] + models
    elif kind == "strata" and config:
        args = []
        try:
            import json
            d = json.loads(read_text(config))
            args = [str(a) for a in d.get("args", [])]
            port = port or d.get("port")
        except (ValueError, AttributeError, TypeError):
            pass
        models = [p for p in (absolute(a) for a in args if a.endswith((".strata", ".gguf", ".safetensors"))) if os.path.exists(p)]
        files = [config] + models
    if not str(port or "").isdigit() or not 0 < int(port) < 65536:
        raise Skip("no port on its command line or in its config")
    if user != me:
        notes.append(f"The unit runs as {user}; this profile runs as the inference service's user.")
    if unit.get("ExecStartPre"):
        notes.append("The unit's ExecStartPre commands are not run by the profile.")
    script = absolute(argv[at])
    return {"kind": kind, "argv": argv, "env": clean, "cwd": cwd, "port": int(port), "files": list(dict.fromkeys(files)), "models": models,
            "program": script, "notes": notes}


def scan():
    """(units that run an engine, [{unit, reason}]). Each unit: read_unit's fields plus unit, scope, path, active, enabled."""
    found, skipped = [], []
    for scope in ("system", "user"):
        for name, path, instance, dropins in find_units(scope):
            try:
                u = read_unit(scope, name, path, instance, dropins)
            except Skip as e:
                active, _ = state(scope, name)
                skipped.append({"unit": name, "scope": scope, "active": running(active), "reason": str(e)})
                continue
            except OSError:
                skipped.append({"unit": name, "scope": scope, "reason": "unit file cannot be read"})
                continue
            if u:
                active, enabled = state(scope, name)
                found.append(dict(u, unit=name, scope=scope, path=path, active=running(active), enabled=enabled.startswith("enabled")))
    return found, skipped
