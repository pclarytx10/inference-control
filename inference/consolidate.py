"""Move model files found elsewhere under the search roots into the model folders (/opt/models/...), leaving a symlink at each old
path so profiles and engine configs that name it keep working. plan() only reads; apply() moves. Nothing is ever overwritten, and a
file that a running process has open is left alone. Hidden folders (Hugging Face caches, tokens) are not searched."""
import glob, hashlib, os, re, shutil
import boxconfig

SKIP_DIRS = {"node_modules", "site-packages", "venv", "__pycache__"}
MAX_DEPTH = 7
EXTS = {".gguf": "gguf", ".rad": "rad", ".strata": "strata"}
GENERIC = {"models", "model", "gguf", "rad", "strata", "downloads", "weights", "checkpoints", "snapshots"}
SPLIT = re.compile(r"-\d{5}-of-\d{5}$")


def under(p, root):
    return p == root or p.startswith(root.rstrip("/") + "/")


def stray_files(cfg, min_model, min_projector):
    """{source folder: [model files]} outside the model folders."""
    managed = [os.path.realpath(boxconfig.ex(d["path"])) for d in cfg["model_dirs"]]
    managed += sorted({os.path.dirname(m) for m in managed if os.path.basename(os.path.dirname(m)) == "models"})   # all of /opt/models
    out, seen = {}, set()
    for root in (boxconfig.ex(r) for r in cfg["search_roots"]):
        for d, dirs, files in os.walk(root):                        # does not follow linked folders
            depth = len(os.path.relpath(d, root).split(os.sep)) if d != root else 0
            dirs[:] = sorted(x for x in dirs if depth < MAX_DEPTH and not x.startswith(".") and x not in SKIP_DIRS
                             and not any(under(os.path.realpath(os.path.join(d, x)), m) for m in managed))
            if any(under(os.path.realpath(d), m) for m in managed):
                continue
            for f in sorted(files):
                p = os.path.join(d, f)
                if os.path.splitext(f)[1].lower() not in EXTS or os.path.islink(p) or os.path.realpath(p) in seen:
                    continue
                seen.add(os.path.realpath(p))
                try:
                    size = os.path.getsize(p)
                except OSError:
                    continue
                part = SPLIT.search(os.path.splitext(f)[0])
                if size >= (min_projector if part or "mmproj" in f.lower() else min_model):
                    out.setdefault(d, []).append(p)
    return out


def generic(folder):
    """A folder whose name says nothing about what is in it."""
    name = os.path.basename(folder).lower()
    return name in GENERIC or bool(re.fullmatch(r"[0-9a-f]{32,}", name))


def groups(folder, files):
    """Files that move together. A folder named after its contents moves as one; loose models in a generic folder move one by one
    (split parts together), unless a projector there has to stay beside its model."""
    if not generic(folder) or any("mmproj" in os.path.basename(f).lower() for f in files):
        return [files]
    out = {}
    for f in files:
        out.setdefault(SPLIT.sub("", os.path.splitext(os.path.basename(f))[0]), []).append(f)
    return list(out.values())


def destination_dir(cfg, folder, files):
    """The model folder for this group plus a subfolder named after the source folder, or after the model if that name is generic."""
    exts = {os.path.splitext(f)[1].lower() for f in files}
    ext = next(e for e in (".strata", ".rad", ".gguf") if e in exts)
    dirs = [boxconfig.ex(d["path"]) for d in cfg["model_dirs"] if ext in d["extensions"]]
    if not dirs:
        return None
    base = next((d for d in dirs if os.path.basename(d.rstrip("/")) == EXTS[ext]), dirs[0])
    sub = os.path.basename(folder)
    if generic(folder):
        sub = SPLIT.sub("", os.path.splitext(os.path.basename(files[0]))[0])
    return os.path.join(base, sub)


def open_files():
    """Real paths that running processes have open or mapped (those this user may inspect)."""
    out = set()
    for fd in glob.glob("/proc/[0-9]*/fd/*"):
        try:
            out.add(os.readlink(fd))
        except OSError:
            pass
    for maps in glob.glob("/proc/[0-9]*/maps"):
        try:
            with open(maps) as f:
                out.update(line.split(None, 5)[5].rstrip("\n") for line in f if "/" in line)
        except (OSError, IndexError):
            pass
    return out


def existing_parent(p):
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return p


def plan(cfg, min_model, min_projector, in_use=None):
    """[{from, to, gb, same_filesystem, blocked}] ; blocked is None or why the file would be left where it is."""
    in_use = open_files() if in_use is None else in_use
    moves, targets, needed = [], set(), {}
    for folder, found in sorted(stray_files(cfg, min_model, min_projector).items()):
        for files in groups(folder, found):
            dest = destination_dir(cfg, folder, files)
            busy = any(os.path.realpath(f) in in_use for f in files)
            for f in files:
                size = os.path.getsize(f)
                to = os.path.join(dest, os.path.basename(f)) if dest else None
                m = {"from": f, "to": to, "gb": round(size / 1e9, 1), "same_filesystem": None, "blocked": None}
                moves.append(m)
                if not to:
                    m["blocked"] = "no model folder is configured for this file type"
                    continue
                at = existing_parent(dest)
                dev = os.stat(at).st_dev
                m["same_filesystem"] = os.stat(f).st_dev == dev
                if busy:
                    m["blocked"] = "in use by a running process"
                elif os.path.lexists(to) or to in targets:
                    m["blocked"] = "something with that name is already there"
                elif not os.access(at, os.W_OK | os.X_OK):
                    m["blocked"] = f"cannot write to {at}"
                elif not os.access(folder, os.W_OK | os.X_OK):
                    m["blocked"] = f"cannot write to {folder}"
                elif not m["same_filesystem"]:
                    if needed.get(dev, 0) + size > shutil.disk_usage(at).free:
                        m["blocked"] = "not enough free space"
                    else:
                        needed[dev] = needed.get(dev, 0) + size
                targets.add(to)
    return moves


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.digest()


def move(src, dest, same_filesystem):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.lexists(dest):
        raise OSError("something with that name is already there")
    if same_filesystem:
        os.rename(src, dest)
        try:
            os.symlink(dest, src)
        except OSError:
            os.rename(dest, src)
            raise
        return
    part, link = dest + ".partial", src + ".moving"
    try:
        with open(part, "xb") as out, open(src, "rb") as inp:
            shutil.copyfileobj(inp, out, 8 << 20)
        shutil.copystat(src, part)
        if digest(src) != digest(part):
            raise OSError("copy does not match the original")
        os.rename(part, dest)
    finally:
        if os.path.exists(part):
            os.remove(part)
    os.symlink(dest, link)
    os.replace(link, src)          # the original goes only now, replaced by the link in one step


def apply(moves):
    """Perform the moves that are not blocked; each gets moved=True or an error."""
    for m in moves:
        if m["blocked"]:
            continue
        try:
            move(m["from"], m["to"], m["same_filesystem"])
            m["moved"] = True
        except OSError as e:
            m["blocked"] = str(e)
    return moves
