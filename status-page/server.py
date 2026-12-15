#!/usr/bin/env python3
"""Status page, control page and MCP endpoint for one inference box: installed engines and versions, model files, what is running, GPU power and
thermals, profile switching, power limit.
Standard library only; runs as an ordinary user (no root). Reads file names/sizes and sysfs; the one thing it can change is the
GPU power limit, through the root helper /usr/local/sbin/gpu-power-set (sudoers allows only that script with a 3-digit number).
  python3 server.py [--port 8090]      ->  http://<host>:8090/   (JSON at /api/status)
Deliberately skips /opt/models/hf (holds tokens)."""
import argparse, getpass, glob, hashlib, hmac, json, os, re, secrets, subprocess, threading, time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs
from urllib.request import urlopen

HOME = os.path.expanduser("~")
def _find_gpu():
    """The GPU whose power and temperatures are shown: $STATUS_GPU_PCI (e.g. 0000:03:00.0), else the first AMD card with a power cap."""
    if os.environ.get("STATUS_GPU_PCI"):
        return "/sys/bus/pci/devices/" + os.environ["STATUS_GPU_PCI"]
    for d in sorted(glob.glob("/sys/bus/pci/devices/*")):
        try:
            if open(d + "/vendor").read().strip() == "0x1002" and glob.glob(d + "/hwmon/hwmon*/power1_cap"):
                return d
        except OSError:
            pass
    return "/sys/bus/pci/devices/0000:03:00.0"


GPU = _find_gpu()
CPU_HWMON = next((h for h in glob.glob("/sys/class/hwmon/hwmon*") if open(h + "/name").read().strip() == "k10temp"), None)

# name, directory, how to read the version, binary used for "which engine is running"
ENGINES = [
    {"name": "Strata", "path": f"{HOME}/Strata-0224", "probe": ["terminal/bin/strata", "--version"], "regex": r"strata ([\d.]+) \(build ([\d.]+)", "match": "Strata-0224", "unit": "inference"},
    {"name": "Strata (previous)", "path": f"{HOME}/Strata-new", "probe": ["terminal/bin/strata", "--version"], "regex": r"strata ([\d.]+) \(build ([\d.]+)", "match": "Strata-new"},
    {"name": "llama.cpp qwen4 (Vulkan)", "path": f"{HOME}/llama.cpp-qwen4", "probe": ["build-vulkan/bin/llama-server", "--version"], "regex": r"version: (.+)", "match": "llama.cpp-qwen4/build-vulkan"},
    {"name": "llama.cpp qwen4 (HIP)", "path": f"{HOME}/llama.cpp-qwen4", "probe": ["build-hip/bin/llama-server", "--version"], "regex": r"version: (.+)", "match": "llama.cpp-qwen4/build-hip"},
    {"name": "Radiance 2.8", "path": f"{HOME}/radiance-280", "cmake": True, "match": "radiance-280/build"},
    {"name": "Radiance 2.9", "path": f"{HOME}/radiance-290", "cmake": True, "match": "radiance-290/build"},
]
UNITS = ["inference", "gpu-power-limit"]
MODEL_DIRS = [("/opt/models/gguf", "llama.cpp"), ("/opt/models/rad", "Radiance"),
              ("/opt/models/strata", "Strata / llama.cpp")]
MODEL_EXT = (".gguf", ".rad", ".strata", ".safetensors")
PORTS = [8081, 8097]  # inference ports worth asking for /v1/models

_cache = {"engines": None, "t": 0, "models": None, "mt": 0}
_hist = deque(maxlen=600)  # one sample / second -> last 10 min (sent to the page in 4 s buckets)
_lock = threading.Lock()


def run(cmd, timeout=10):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (p.stdout or "") + (p.stderr or "")
    except Exception as e:
        return ""


def rd(path, default=None):
    try:
        return open(path).read().strip()
    except OSError:
        return default


def num(path, scale=1.0):
    v = rd(path)
    try:
        return round(int(v) / scale, 1)
    except (TypeError, ValueError):
        return None


def engine_versions():
    if _cache["engines"] and time.time() - _cache["t"] < 600:
        return _cache["engines"]
    out = []
    for e in ENGINES:
        ver, ok = "?", os.path.isdir(e["path"])
        if ok and e.get("cmake"):
            m = re.search(r"project\(\w+ VERSION ([\d.]+)", rd(e["path"] + "/CMakeLists.txt", ""))
            ver = m.group(1) if m else "?"
        elif ok and e.get("probe"):
            exe = os.path.join(e["path"], e["probe"][0])
            if os.path.exists(exe):
                m = re.search(e["regex"], run([exe] + e["probe"][1:]))
                ver = (m.group(1) + (f" (build {m.group(2)})" if m.lastindex == 2 else "")).strip() if m else "?"
            else:
                ok = False
        out.append({"name": e["name"], "path": e["path"], "version": ver, "installed": ok})
    _cache["engines"], _cache["t"] = out, time.time()
    return out


def model_files():
    if _cache["models"] and time.time() - _cache["mt"] < 120:
        return _cache["models"]
    out = []
    for base, family in MODEL_DIRS:
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for f in files:
                if f.lower().endswith(MODEL_EXT):
                    p = os.path.join(root, f)
                    try:
                        sz = os.path.getsize(p)
                    except OSError:
                        continue
                    if sz > 200 * 1024 * 1024:  # skip tiny helper files
                        out.append({"file": os.path.basename(root) + "/" + f if f == "model.safetensors" else f,
                                    "base": f, "dir": os.path.dirname(p), "gb": round(sz / 1e9, 1), "family": family})
    out.sort(key=lambda m: (m["family"], m["dir"], m["file"]))
    _cache["models"], _cache["mt"] = out, time.time()
    return out


def running():
    """Inference servers currently running: engine, listening port, model files they have open."""
    procs = []
    for line in run(["ps", "-eo", "pid,etimes,args", "--no-headers"]).splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pid, et, args = parts
        if not re.search(r"llama-server|build/bin/radiance|serve/server\.py|strata-inkling|/bin/strata", args):
            continue
        eng = next((e["name"] for e in ENGINES if e["match"] in args), None)
        if not eng and "radiance" in args:
            eng = "Radiance"
        if not eng:
            eng = "Strata" if "strata" in args.lower() else "llama.cpp"
        port = re.search(r"--port[ =](\d+)", args)
        if not port:
            continue  # helper processes (e.g. Strata's engine child) are not separate servers
        files = set(re.findall(r"([\w.+-]+\.(?:gguf|rad|strata|safetensors))", args))
        cfg = re.search(r"--config[ =](\S+)", args)
        if cfg and os.path.isfile(cfg.group(1)) and os.path.getsize(cfg.group(1)) < 65536:
            files |= set(re.findall(r"([\w.+-]+\.(?:gguf|rad|strata|safetensors))", rd(cfg.group(1), "")))
        procs.append({"pid": int(pid), "uptime_s": int(et), "engine": eng, "port": int(port.group(1)) if port else None, "cmd": args[:160], "files": sorted(files)})
    served = []
    for port in PORTS:
        try:
            with urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                for m in json.load(r).get("data", []):
                    ctx = m.get("max_model_len") or m.get("context_length") or (m.get("limit") or {}).get("context")
                    served.append({"port": port, "id": m.get("id"), "context": ctx})
        except Exception:
            pass
    return procs, served


def gpu():
    hw = next(iter(glob.glob(GPU + "/hwmon/hwmon*")), None)
    if not hw:
        return {}
    busy = num(GPU + "/gpu_busy_percent")
    vu, vt = num(GPU + "/mem_info_vram_used", 1048576), num(GPU + "/mem_info_vram_total", 1048576)
    d = {
        "cap_w": num(hw + "/power1_cap", 1e6), "cap_default_w": num(hw + "/power1_cap_default", 1e6),
        "cap_min_w": num(hw + "/power1_cap_min", 1e6), "cap_max_w": num(hw + "/power1_cap_max", 1e6),
        "power_w": num(hw + "/power1_average", 1e6),
        "edge_c": num(hw + "/temp1_input", 1000), "junction_c": num(hw + "/temp2_input", 1000), "mem_c": num(hw + "/temp3_input", 1000),
        "edge_crit": num(hw + "/temp1_crit", 1000), "junction_crit": num(hw + "/temp2_crit", 1000), "mem_crit": num(hw + "/temp3_crit", 1000),
        "fan_rpm": num(hw + "/fan1_input"), "fan_max": num(hw + "/fan1_max"),
        "sclk_mhz": num(hw + "/freq1_input", 1e6), "mclk_mhz": num(hw + "/freq2_input", 1e6),
        "busy_pct": busy, "vram_used_mib": vu, "vram_total_mib": vt,
        "cpu_c": num(CPU_HWMON + "/temp1_input", 1000) if CPU_HWMON else None,
        "name": "Radeon AI PRO R9700 (PCI " + GPU.rsplit("/", 1)[1] + ")",
    }
    return d


def units():
    out = {}
    for u in UNITS:
        out[u] = run(["systemctl", "is-active", u + ".service"]).strip() or "unknown"
    return out


def ram():
    try:
        m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
        return round((m["MemTotal"] - m["MemAvailable"]) / 1048576, 1), round(m["MemTotal"] / 1048576, 1)
    except Exception:
        return None, None


def sampler():
    while True:
        g = gpu()
        used, total = ram()
        with _lock:
            _hist.append({"t": int(time.time()), **{k: g.get(k) for k in ("power_w", "junction_c", "mem_c", "fan_rpm", "busy_pct", "sclk_mhz", "mclk_mhz", "cap_w")},
                          "vram_gib": round(g["vram_used_mib"] / 1024, 1) if g.get("vram_used_mib") is not None else None,
                          "ram_gib": used})
        time.sleep(1)


def bucketed(hist, n=4):
    """4-second buckets: mean for most series, peak for the clocks (a 1-second boost would otherwise be averaged away)."""
    out = []
    for i in range(0, len(hist), n):
        b = hist[i:i + n]
        row = {"t": b[-1]["t"]}
        for k in b[0]:
            if k == "t":
                continue
            v = [x[k] for x in b if x.get(k) is not None]
            row[k] = (max(v) if k in ("sclk_mhz", "mclk_mhz") else round(sum(v) / len(v), 1)) if v else None
        out.append(row)
    return out


def status():
    procs, served = running()
    with _lock:
        hist = list(_hist)
    return {"host": os.uname().nodename, "time": time.strftime("%F %T"), "gpu": gpu(), "units": units(), "engines": engine_versions(),
            "running": procs, "served": served, "inference": inference(), "models": model_files(), "history": bucketed(hist), "vram_total_gib": round((gpu().get("vram_total_mib") or 0) / 1024, 1), "ram_total_gib": ram()[1]}


AUTH_FILE = f"{HOME}/status-page/auth.json"
SESSION_SECONDS = 12 * 3600
_sessions, _fails = {}, {}   # token -> expiry ; client ip -> [failure times]


def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)


def set_password():
    user = input("Username [admin]: ").strip() or "admin"
    pw = getpass.getpass("New password: ")
    if len(pw) < 10 or pw != getpass.getpass("Repeat password: "):
        raise SystemExit("Not saved: use at least 10 characters, typed the same twice.")
    salt = secrets.token_bytes(16)
    with open(AUTH_FILE, "w") as f:
        json.dump({"user": user, "salt": salt.hex(), "hash": _hash(pw, salt).hex()}, f)
    os.chmod(AUTH_FILE, 0o600)
    _sessions.clear()
    print(f"Saved. Restart the page to log everyone out: systemctl --user restart engine-status")


def auth_conf():
    try:
        return json.load(open(AUTH_FILE))
    except (OSError, ValueError):
        return None


def check_login(user, password, ip):
    now = time.time()
    with _lock:
        recent = [t for t in _fails.get(ip, []) if now - t < 300]
        _fails[ip] = recent
        if len(recent) >= 5:
            return None, "Too many attempts. Wait a few minutes."
    a = auth_conf()
    salt = bytes.fromhex(a["salt"]) if a else b"\0" * 16
    ok = hmac.compare_digest(_hash(password, salt), bytes.fromhex(a["hash"]) if a else b"\0" * 32)
    ok = bool(a) and ok and hmac.compare_digest(user.encode(), a["user"].encode())
    with _lock:
        if not ok:
            _fails[ip].append(now)
            return None, "Wrong username or password."
        _fails.pop(ip, None)
        tok = secrets.token_urlsafe(32)
        _sessions[tok] = now + SESSION_SECONDS
        for k in [k for k, v in _sessions.items() if v < now]:
            del _sessions[k]
    return tok, None


def session_ok(cookie_header):
    for part in (cookie_header or "").split(";"):
        k, _, v = part.strip().partition("=")
        if k == "sid":
            with _lock:
                return _sessions.get(v, 0) > time.time()
    return False


LOGIN_PAGE = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Inference box login</title>
<style>:root{--bg:#fafaf8;--fg:#1c1c1a;--mut:#6b6b66;--card:#fff;--line:#e3e3dd;--bad:#c53030;--acc:#2b5fad}
@media(prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ececE6;--mut:#9a9a92;--card:#1f1f1c;--line:#34342f;--bad:#ee6a6a;--acc:#7aa5e6}}
body{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
form{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:24px 26px;width:min(330px,90vw)}
h1{font-size:18px;margin:0 0 4px}.s{color:var(--mut);font-size:13px;margin-bottom:14px}label{display:block;font-size:12px;color:var(--mut);margin:10px 0 3px}
input{width:100%;box-sizing:border-box;font:inherit;padding:8px 10px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
button{margin-top:16px;width:100%;font:inherit;padding:9px;border-radius:8px;border:0;background:var(--acc);color:#fff;cursor:pointer}.e{color:var(--bad);font-size:13px;margin-top:10px;min-height:1em}</style>
<form method=post action=/login><h1>Inference box</h1><div class=s>Engines, models and GPU status</div>
<label>Username</label><input name=user autocomplete=username autofocus required><label>Password</label><input name=password type=password autocomplete=current-password required>
<button>Log in</button><div class=e>__ERR__</div></form>"""

LAUNCHER = f"{HOME}/inference/launcher.py"


def inference():
    try:
        return json.loads(subprocess.run(["python3", LAUNCHER, "list"], capture_output=True, text=True, timeout=15).stdout)
    except Exception:
        return None


def start_switch(name, force=False):
    inf = inference()
    if not inf or name not in [r["name"] for r in inf["profiles"]]:
        return 400, {"ok": False, "error": "unknown profile"}
    if (inf.get("switch") or {}).get("state") == "switching":
        return 409, {"ok": False, "error": "a switch is already in progress"}
    if inf["legacy_active"]:
        return 409, {"ok": False, "error": "old service still running: " + ", ".join(inf["legacy_active"])}
    subprocess.Popen(["python3", LAUNCHER, "switch", name] + (["--force"] if force else []), start_new_session=True, stdin=subprocess.DEVNULL,
                     stdout=open(f"{HOME}/inference-profiles/switch.out", "a"), stderr=subprocess.STDOUT)
    return 202, {"ok": True, "started": name}


def profile_action(data):
    """copy / set / revert / delete: only profile names and declared setting values are passed on; launcher.py validates everything."""
    act, name = data.get("action"), str(data.get("name", ""))
    if act == "copy":
        cmd, stdin = ["copy", name, str(data.get("new", ""))], None
    elif act == "set":
        cmd, stdin = ["set", name], json.dumps({"title": data.get("title"), "values": data.get("values", {})})
    elif act == "revert":
        cmd, stdin = ["revert", name], None
    elif act == "delete":
        cmd, stdin = ["delete", name], None
    else:
        return 400, {"ok": False, "error": "unknown action"}
    r = subprocess.run(["python3", LAUNCHER] + cmd, input=stdin, capture_output=True, text=True, timeout=30)
    msg = (r.stdout + r.stderr).strip().splitlines()
    return (200, {"ok": True}) if r.returncode == 0 else (400, {"ok": False, "error": msg[-1] if msg else "failed"})


_last_set = [0.0]


def set_power(watts):
    with _lock:
        if time.time() - _last_set[0] < 3:
            return 429, {"ok": False, "error": "wait a few seconds between changes"}
        _last_set[0] = time.time()
    g = gpu()
    if not isinstance(watts, int) or not (g.get("cap_min_w") <= watts <= g.get("cap_max_w")):
        return 400, {"ok": False, "error": f"choose {g.get('cap_min_w'):.0f}-{g.get('cap_max_w'):.0f} W"}
    p = subprocess.run(["sudo", "-n", "/usr/local/sbin/gpu-power-set", str(watts)], capture_output=True, text=True, timeout=15)
    msg = (p.stdout + p.stderr).strip()
    if p.returncode != 0:
        if "password is required" in msg or "not allowed" in msg:
            msg = "power helper is not installed on the box"
        return 500, {"ok": False, "error": msg or "failed"}
    return 200, {"ok": True, "cap_w": gpu().get("cap_w")}


PAGE = r"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Inference box status</title>
<style>
:root{--bg:#fafaf8;--fg:#1c1c1a;--mut:#6b6b66;--card:#fff;--line:#e3e3dd;--ok:#2d7a46;--warn:#b7791f;--bad:#c53030;--acc:#2b5fad}
@media(prefers-color-scheme:dark){:root{--bg:#161614;--fg:#ececE6;--mut:#9a9a92;--card:#1f1f1c;--line:#34342f;--ok:#58b377;--warn:#e0a53a;--bad:#ee6a6a;--acc:#7aa5e6}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px 60px}h1{font-size:20px;margin:0 0 2px}h2{font-size:13px;letter-spacing:.06em;text-transform:uppercase;color:var(--mut);margin:26px 0 8px}
.sub{color:var(--mut);font-size:13px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}.k{color:var(--mut);font-size:12px}.v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}.v small{font-size:13px;font-weight:400;color:var(--mut)}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);font-size:14px}th{color:var(--mut);font-weight:500;font-size:12px}tr:last-child td{border-bottom:0}
.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;border:1px solid var(--line)}.on{color:var(--ok);border-color:var(--ok)}.off{color:var(--mut)}.num{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-top:4px}.bar i{display:block;height:100%;background:var(--acc)}.mono{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
button{font:inherit;padding:4px 12px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer}button:hover{border-color:var(--acc)}button:disabled{opacity:.5;cursor:default}
dialog{border:1px solid var(--line);border-radius:12px;background:var(--card);color:var(--fg);padding:16px 18px;min-width:340px}dialog::backdrop{background:#0008}
dialog label{display:block;margin:8px 0 2px;font-size:12px;color:var(--mut)}dialog input,dialog select{width:100%;font:inherit;padding:5px 8px;border-radius:8px;border:1px solid var(--line);background:var(--bg);color:var(--fg)}
svg{width:100%;height:60px;display:block}
.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-bottom:10px}.charts svg{height:90px;margin-top:6px}@media(max-width:800px){.charts{grid-template-columns:1fr}}.warn{color:var(--warn)}.bad{color:var(--bad)}
</style><main>
<form method=post action=/logout style="float:right"><button style="font-size:12px">Log out</button></form><h1 id=host>…</h1><div class=sub id=sub>loading…</div>
<h2>Running now</h2><table id=run></table>
<dialog id=dlg><form method=dialog id=dform></form></dialog>
<h2>Profiles</h2><div id=pnote class=sub></div><table id=prof></table>
<h2>GPU</h2>
<div class=charts>
<div class=card><div class=k id=phead>Last 10 min: power draw</div><svg id=pchart viewBox="0 0 600 60" preserveAspectRatio=none></svg></div>
<div class=card><div class=k>Last 10 min: junction °C (red), memory °C (orange)</div><svg id=chart viewBox="0 0 600 60" preserveAspectRatio=none></svg></div>
<div class=card><div class=k id=mhead>Last 10 min: memory use</div><svg id=mchart viewBox="0 0 600 60" preserveAspectRatio=none></svg></div>
<div class=card><div class=k id=chead>Last 10 min: clock speeds</div><svg id=cchart viewBox="0 0 600 60" preserveAspectRatio=none></svg></div>
</div>
<div class=grid id=gpu></div>
<div class=card style="margin-top:10px" id=pwr><div class=k>Set power limit — takes effect immediately and is kept after a reboot</div>
<div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:6px"><input type=range id=pw step=5 style="flex:1;min-width:200px"><b id=pwv class=v style="min-width:90px"></b>
<span id=pwb></span><button id=pwa>Apply</button></div><div id=pwm class=sub style="margin-top:6px"></div></div><h2>Engines</h2><table id=eng></table>
<h2>Models on disk</h2><table id=mod></table>
<h2>Services</h2><div id=units></div>
</main>
<script>
const $=id=>document.getElementById(id);
function el(t,txt,cls){const e=document.createElement(t);if(txt!=null)e.textContent=txt;if(cls)e.className=cls;return e}
function row(tb,cells,head){const tr=el('tr');cells.forEach(c=>{const x=el(head?'th':'td');if(c instanceof Node)x.appendChild(c);else{x.textContent=c==null?'':c}tr.appendChild(x)});tb.appendChild(tr);return tr}
function tile(k,v,u,frac,cls){const c=el('div',null,'card');c.appendChild(el('div',k,'k'));const x=el('div',null,'v '+(cls||''));x.append(v==null?'–':v);if(u)x.appendChild(el('small',' '+u));c.appendChild(x);if(frac!=null){const b=el('div',null,'bar'),i=el('i');i.style.width=Math.min(100,Math.max(0,frac*100))+'%';b.appendChild(i);c.appendChild(b)}return c}
function tcls(v,crit){return v==null||!crit?'':v>=crit-8?'bad':v>=crit-20?'warn':''}
function mlabel(h,s){const l=h.length?h[h.length-1]:{};return 'Last 10 min: GPU memory (blue) '+(l.vram_gib!=null?l.vram_gib+' / '+s.vram_total_gib+' GiB':'–')+', system RAM (orange) '+(l.ram_gib!=null?l.ram_gib+' / '+s.ram_total_gib+' GiB':'–')+' — each line scaled to its own total'}
function line(h,key,lo,hi,col,dash){const pts=h.filter(p=>p[key]!=null);if(pts.length<2)return null;const p=document.createElementNS('http://www.w3.org/2000/svg','polyline');p.setAttribute('fill','none');p.setAttribute('stroke',col);p.setAttribute('stroke-width','1.6');if(dash)p.setAttribute('stroke-dasharray','5 4');p.setAttribute('vector-effect','non-scaling-stroke');p.setAttribute('points',pts.map((q,i)=>(i/(pts.length-1)*600).toFixed(1)+','+(58-(q[key]-lo)/(hi-lo)*56).toFixed(1)).join(' '));p.setAttributeNS(null,'class','l');return p}
let pwInit=false;
function initPower(g){
 const r=$('pw');r.min=g.cap_min_w;r.max=g.cap_max_w;r.value=g.cap_w;$('pwv').textContent=g.cap_w+' W';r.oninput=()=>{$('pwv').textContent=r.value+' W'};
 [g.cap_min_w,225,250,275,g.cap_default_w].filter((v,i,a)=>a.indexOf(v)===i).forEach(v=>{const b=el('button',v+(v===g.cap_default_w?' (stock)':''));b.style.marginRight='4px';b.onclick=()=>{r.value=v;r.oninput()};$('pwb').appendChild(b)});
 $('pwa').onclick=async()=>{const w=+r.value;if(w===g.cap_w&&!confirm('Already at '+w+' W. Apply anyway?'))return;
  if(!confirm('Set the GPU power limit to '+w+' W? Inkling keeps running; the limit is also kept after reboot.'))return;
  $('pwa').disabled=true;$('pwm').textContent='applying…';
  try{const x=await fetch('api/power',{method:'POST',headers:{'Content-Type':'application/json','X-Requested-With':'status-page'},body:JSON.stringify({watts:w})});const j=await x.json();
   $('pwm').textContent=j.ok?'Done: limit is now '+j.cap_w+' W.':'Not changed: '+j.error;$('pwm').className='sub '+(j.ok?'':'bad')}catch(e){$('pwm').textContent='Not changed: could not reach the server'}
  $('pwa').disabled=false;load()};
 pwInit=true}
async function doSwitch(n,title,restart){
 if(!confirm((restart?'Restart ':'Switch to ')+title+'? The current model stops serving while the new one loads (a few minutes). If it fails, the previous profile is restored.'))return;
 const x=await fetch('api/switch',{method:'POST',headers:{'Content-Type':'application/json','X-Requested-With':'status-page'},body:JSON.stringify({profile:n,force:!!restart})});const j=await x.json();
 if(!j.ok)alert('Not switched: '+j.error);load()}
async function post(path,body){const x=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Requested-With':'status-page'},body:JSON.stringify(body)});return x.json()}
async function doCopy(n){const nn=prompt('Name for the copy (lowercase letters, digits, . _ -):',n+'-2');if(!nn)return;const j=await post('api/profile',{action:'copy',name:n,new:nn});if(!j.ok)alert('Not copied: '+j.error);load()}
async function doDelete(n,t){if(!confirm('Delete the profile "'+t+'"? Its saved settings are removed. Model files are not touched.'))return;const j=await post('api/profile',{action:'delete',name:n});if(!j.ok)alert('Not deleted: '+j.error);load()}
function doEdit(p,models,active){
 const f=$('dform');f.replaceChildren();f.style.cssText='max-height:72vh;overflow:auto;min-width:min(520px,86vw);padding-right:6px';f.appendChild(el('b','Edit '+(p.title||p.name)));
 const note=el('div','Tick a setting to set it; unticked settings are left out, so the engine uses its own default.','sub');note.style.margin='4px 0 8px';f.appendChild(note);
 const ti=el('input');ti.value=p.title||'';f.appendChild(el('label','Title'));f.appendChild(ti);const ctl={};let grp='';
 p.options.forEach(q=>{
  if(q.group!==grp){grp=q.group;const h=el('div',grp);h.style.cssText='margin-top:14px;font-weight:600;border-bottom:1px solid var(--line);padding-bottom:2px';f.appendChild(h)}
  let c;
  if(q.type==='int'||q.type==='float'){c=el('input');c.type='number';c.min=q.min;c.max=q.max;c.step=q.type==='float'?'any':1;c.value=q.set?q.value:''}
  else if(q.type==='bool'){c=el('span','on')}
  else if(q.type==='text'){c=el('input');c.value=q.set?q.value:''}
  else{c=el('select');const opts=q.type==='model'?models.filter(m=>m.base.endsWith(q.ext)).map(m=>m.dir+'/'+m.base):q.values.slice();
   if(q.set&&!opts.includes(q.value))opts.unshift(q.value);opts.forEach(o=>{const op=el('option',q.type==='model'?o.split('/').pop():o);op.value=o;if(o===q.value)op.selected=true;c.appendChild(op)})}
  const use=el('input');use.type='checkbox';use.checked=q.set;use.style.width='auto';c.disabled=!q.set&&q.type!=='bool';if(q.type!=='bool')use.onchange=()=>{c.disabled=!use.checked};
  const lab=el('label');lab.style.cssText='display:flex;gap:8px;align-items:center;margin:8px 0 2px';lab.append(use,q.label+(q.type==='int'||q.type==='float'?' ('+q.min+' to '+q.max+')':''));
  f.appendChild(lab);if(q.type!=='bool')f.appendChild(c);if(q.help){const h=el('div',q.help,'sub');h.style.fontSize='11px';f.appendChild(h)}
  ctl[q.key]={use,c,q}});
 const msg=el('div',null,'sub bad');msg.style.marginTop='8px';f.appendChild(msg);
 const bar=el('div');bar.style.cssText='display:flex;gap:8px;justify-content:flex-end;margin-top:12px;position:sticky;bottom:0;background:var(--card);padding-top:6px';
 const cancel=el('button','Cancel');cancel.type='button';cancel.onclick=()=>$('dlg').close();
 const done=async j=>{if(j.ok){$('dlg').close();load()}else msg.textContent=j.error};
 const save=el('button','Save');save.type='button';save.onclick=async()=>{const v={};
  for(const k in ctl){const {use,c,q}=ctl[k];if(use.checked){if(q.type==='bool'){if(!q.set)v[k]=true}else if(!q.set||String(c.value)!==String(q.value))v[k]=c.value}else if(q.set)v[k]=null}
  done(await post('api/profile',{action:'set',name:p.name,title:ti.value,values:v}))};
 bar.append(cancel);
 if(p.has_backup){const rv=el('button','Undo last save');rv.type='button';rv.onclick=async()=>{if(confirm('Go back to the settings before the last save?'))done(await post('api/profile',{action:'revert',name:p.name}))};bar.append(rv)}
 bar.append(save);f.appendChild(bar);
 if(active){const w=el('div','This profile is running now. Saving does not change what is running; use Restart to apply it.','sub');w.style.marginTop='6px';f.appendChild(w)}
 $('dlg').showModal()}
function renderProfiles(inf,models){
 const T=$('prof');T.replaceChildren();if(!inf){$('pnote').textContent='profiles unavailable';return}
 const sw=inf.switch||{},busy=sw.state==='switching',leg=inf.legacy_active.length>0;
 $('pnote').textContent=leg?'Switching is off until the old service ('+inf.legacy_active.join(', ')+') is retired.':busy?'Switching to '+sw.profile+'…':sw.state==='failed'?'Last switch failed: '+sw.error:'';
 row(T,['Profile','Engine','Model','Port','Status','',''],1);
 inf.profiles.forEach(p=>{const on=p.name===inf.active;let st='';
  if(on&&inf.healthy)st=el('span','serving','pill on');else if(on&&leg)st=el('span','serving (old service)','pill on');else if(on&&(busy||inf.service==='activating'))st='loading…';else if(on)st=inf.service;
  const b=el('button',on?'Restart':'Switch');b.disabled=busy||leg||p.problems.length>0;b.title=p.problems.join('; ')||p.notes||'';b.onclick=()=>doSwitch(p.name,p.title,on);
  const acts=el('span');acts.style.whiteSpace='nowrap';
  const cp=el('button','Copy');cp.onclick=()=>doCopy(p.name);acts.appendChild(cp);
  {acts.append(' ');const ed=el('button','Edit');ed.onclick=()=>doEdit(p,models,on);acts.appendChild(ed);
   if(p.copy&&!on){acts.append(' ');const dl=el('button','Delete');dl.onclick=()=>doDelete(p.name,p.title||p.name);acts.appendChild(dl)}}
  row(T,[el('span',(p.title||p.name)+(p.copy?'  (copy of '+p.copy_of+')':''),on?'v':''),p.engine,p.model,p.port,st,b,acts])})}
async function load(){
 let s;try{const r=await fetch('api/status');if(r.status===401){location='login';return}s=await r.json()}catch(e){$('sub').textContent='cannot reach server';return}
 $('host').textContent=s.host;$('sub').textContent='updated '+s.time+' · read-only · refreshes every 5 s';
 const r=$('run');r.replaceChildren();row(r,['Engine','Port','Model served','Context','Up'],1);
 if(!s.running.length)row(r,['nothing running']);
 s.running.forEach(p=>{const m=s.served.filter(x=>x.port===p.port);row(r,[p.engine,p.port,m.map(x=>x.id).join(', ')||'—',m.map(x=>x.context).filter(Boolean).join(', ')||'—',fmtUp(p.uptime_s)])});
 renderProfiles(s.inference,s.models);const g=s.gpu,G=$('gpu');if(!pwInit)initPower(g);G.replaceChildren();
 G.append(tile('Power limit',g.cap_w,'W (stock '+g.cap_default_w+', range '+g.cap_min_w+'–'+g.cap_max_w+')',g.cap_w/g.cap_max_w,g.cap_w<g.cap_default_w?'warn':''),
  tile('Junction',g.junction_c,'°C / '+g.junction_crit,g.junction_c/g.junction_crit,tcls(g.junction_c,g.junction_crit)),
  tile('Memory',g.mem_c,'°C / '+g.mem_crit,g.mem_c/g.mem_crit,tcls(g.mem_c,g.mem_crit)),tile('Edge',g.edge_c,'°C / '+g.edge_crit,g.edge_c/g.edge_crit,tcls(g.edge_c,g.edge_crit)),
  tile('Fan',g.fan_rpm,'rpm',g.fan_rpm/g.fan_max),tile('GPU busy',g.busy_pct,'%',g.busy_pct/100),tile('VRAM',Math.round(g.vram_used_mib/102.4)/10,'GiB / '+Math.round(g.vram_total_mib/102.4)/10,g.vram_used_mib/g.vram_total_mib),
  tile('Core clock',g.sclk_mhz,'MHz'),tile('Memory clock',g.mclk_mhz,'MHz'),tile('CPU',g.cpu_c,'°C'));
 const pc=$('pchart');pc.replaceChildren();const lp=s.history.length?s.history[s.history.length-1]:{};
 $('phead').textContent='Last 10 min: power draw (blue) '+(lp.power_w!=null?lp.power_w+' W':'–')+', limit (dashed) '+(g.cap_w!=null?g.cap_w+' W':'–')+' — scaled to 0–'+g.cap_max_w+' W';
 [line(s.history,'power_w',0,g.cap_max_w,'#2b5fad'),line(s.history,'cap_w',0,g.cap_max_w,'#8a8a82',1)].forEach(x=>x&&pc.appendChild(x));
 const cc=$('cchart');cc.replaceChildren();const lc=s.history.length?s.history[s.history.length-1]:{};
 $('chead').textContent='Last 10 min: core clock (blue) '+(lc.sclk_mhz!=null?lc.sclk_mhz+' MHz':'–')+', memory clock (orange) '+(lc.mclk_mhz!=null?lc.mclk_mhz+' MHz':'–')+' — peak per 4 s; scaled to 0–3600 and 0–1300 MHz';
 [line(s.history,'sclk_mhz',0,3600,'#2b5fad'),line(s.history,'mclk_mhz',0,1300,'#dd8a2b')].forEach(x=>x&&cc.appendChild(x));
 const mc=$('mchart');mc.replaceChildren();$('mhead').textContent=mlabel(s.history,s);
 [line(s.history,'vram_gib',0,s.vram_total_gib||32,'#2b5fad'),line(s.history,'ram_gib',0,s.ram_total_gib||64,'#dd8a2b')].forEach(x=>x&&mc.appendChild(x));
 const c=$('chart');c.replaceChildren();[line(s.history,'junction_c',30,110,'#c53030'),line(s.history,'mem_c',30,110,'#dd8a2b')].forEach(x=>x&&c.appendChild(x));
 const E=$('eng');E.replaceChildren();row(E,['Engine','Version','Location','Running'],1);
 s.engines.forEach(e=>{const on=s.running.some(p=>p.engine===e.name);row(E,[e.name,e.installed?e.version:'not installed',e.path,on?el('span','running','pill on'):''])});
 const M=$('mod');M.replaceChildren();row(M,['File','GB','Engine family','Folder'],1);
 s.models.forEach(m=>{const live=s.running.some(p=>p.files.includes(m.base));row(M,[live?el('b',m.file+'  ●'):m.file,el('span',m.gb,'num'),m.family,m.dir.replace(/^\/home\/[^\/]+/,'~')])});
 const U=$('units');U.replaceChildren();Object.entries(s.units).forEach(([k,v])=>{const p=el('span',k+': '+v,'pill '+(v==='active'?'on':'off'));p.style.marginRight='6px';U.appendChild(p)});
}
function fmtUp(s){return s>86400?Math.floor(s/86400)+'d '+Math.floor(s%86400/3600)+'h':s>3600?Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m':Math.floor(s/60)+'m'}
load();setInterval(load,5000);
</script>"""


# ---- MCP: lets an agent do what the page does (same functions, same validation), with its own access tokens ---------------------
TOKEN_FILE = f"{HOME}/status-page/tokens.json"
MCP_LOG = f"{HOME}/status-page/mcp-audit.log"


def _tokens():
    try:
        return json.load(open(TOKEN_FILE))
    except (OSError, ValueError):
        return {}


def token_cli(args):
    t = _tokens()
    if args.make_token:
        name = args.make_token
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,40}", name) or name in t:
            raise SystemExit("name: lowercase letters, digits, . _ - (and not already used)")
        tok = "ms_" + secrets.token_urlsafe(32)
        t[name] = {"hash": hashlib.sha256(tok.encode()).hexdigest(), "scope": args.scope, "created": time.strftime("%F %T")}
        print(f"Token for '{name}' ({args.scope}). Copy it now; it is not stored and cannot be shown again:\n\n{tok}\n")
    elif args.revoke_token:
        if t.pop(args.revoke_token, None) is None:
            raise SystemExit("no such token")
        print("revoked")
    else:
        for k, v in t.items():
            print(f"{k:20} {v['scope']:8} created {v['created']}")
        return
    with open(TOKEN_FILE, "w") as f:
        json.dump(t, f, indent=1)
    os.chmod(TOKEN_FILE, 0o600)


def token_check(header, ip):
    """-> (name, scope) or None. Failed attempts count toward the same lockout as logins."""
    now = time.time()
    with _lock:
        recent = [x for x in _fails.get("mcp:" + ip, []) if now - x < 300]
        _fails["mcp:" + ip] = recent
        if len(recent) >= 10:
            return None
    h = (header or "")
    if h.lower().startswith("bearer "):
        d = hashlib.sha256(h[7:].strip().encode()).hexdigest()
        for name, v in _tokens().items():
            if hmac.compare_digest(d, v["hash"]):
                return name, v["scope"]
    with _lock:
        _fails["mcp:" + ip].append(now)
    return None


def _inf():
    return inference() or {"profiles": [], "active": None}


def _profile_summary(p, inf):
    return {k: p.get(k) for k in ("name", "title", "engine", "model", "port", "notes", "problems", "copy", "copy_of", "has_backup")} | {"active": p["name"] == inf.get("active")}


def t_status(_):
    s = status()
    inf = s["inference"] or {}
    g = s["gpu"]
    return {"host": s["host"], "time": s["time"], "gpu": g, "serving": s["served"], "processes": s["running"],
            "active_profile": inf.get("active"), "service": inf.get("service"), "healthy": inf.get("healthy"), "switch": inf.get("switch"),
            "old_services_running": inf.get("legacy_active"), "units": s["units"]}


def t_profile(a):
    inf = _inf()
    p = next((x for x in inf["profiles"] if x["name"] == a.get("name")), None)
    if not p:
        raise ValueError("unknown profile")
    return _profile_summary(p, inf) | {"settings": [{k: o.get(k) for k in ("key", "label", "group", "type", "min", "max", "values", "ext", "help", "set", "value")} for o in p["options"]]}


def t_power(a):
    w = a.get("watts")
    code, res = set_power(w) if isinstance(w, int) and not isinstance(w, bool) else (400, {"ok": False, "error": "watts must be a whole number"})
    if code != 200 and not res.get("ok"):
        raise ValueError(res.get("error"))
    return res


def _act(action, a, **extra):
    code, res = profile_action({"action": action, "name": str(a.get("name", "")), **extra})
    if not res.get("ok"):
        raise ValueError(res.get("error"))
    return res


def t_switch(a):
    code, res = start_switch(str(a.get("name", "")), a.get("restart") is True)
    if not res.get("ok"):
        raise ValueError(res.get("error"))
    return res | {"note": "Switching takes the current model offline while the new one loads (about 1 to 2 minutes). Poll get_status: 'switch.state' goes switching -> ready or failed."}


TOOLS = {
 "get_status": ("read", t_status, "Everything live: GPU power, power limit, temperatures, fan, memory, what is serving on which port, the active profile, health and switch state.", {}, {}),
 "list_engines": ("read", lambda a: engine_versions(), "Installed inference engines with versions and paths.", {}, {}),
 "list_models": ("read", lambda a: model_files(), "Model files found on the box with directory, name and size.", {}, {}),
 "list_profiles": ("read", lambda a: [_profile_summary(p, _inf()) for p in _inf()["profiles"]], "All profiles: name, title, engine, model, port, which is active, problems (e.g. missing files), whether it is a copy.", {}, {}),
 "get_profile": ("read", t_profile, "One profile with every editable setting: key, type, limits or allowed values, and whether/what it is currently set to.", {"name": {"type": "string"}}, {}),
 "set_power_limit": ("control", t_power, "Set the GPU power limit in watts. Allowed range is the card's own (210 to 300 W); the setting is saved and kept across reboots. 250 W is the current choice: about 2% slower prefill than 300 W and much cooler.", {"watts": {"type": "integer"}}, {}),
 "switch_profile": ("control", t_switch, "Make a profile the active one. This stops the model that is serving now (production Inkling included) and starts the new one; clients get errors for about 1 to 2 minutes. If the new profile fails to start, the previous one is restored. restart=true restarts the already-active profile to apply saved edits.", {"name": {"type": "string"}, "restart": {"type": "boolean"}}, {"destructiveHint": True}),
 "copy_profile": ("control", lambda a: _act("copy", a, new=str(a.get("new", ""))), "Copy a profile (and its own config file) under a new name: lowercase letters, digits, . _ -.", {"name": {"type": "string"}, "new": {"type": "string"}}, {}),
 "edit_profile": ("control", lambda a: _act("set", a, title=a.get("title"), values=a.get("values") or {}), "Change settings of a profile (get_profile lists the keys, types and limits). values maps key -> value; true for an on/off flag; null removes the setting so the engine default applies. Everything is validated first; nothing is applied if one value is wrong. A backup is kept. Does not affect what is running; call switch_profile with restart=true to apply it to the active profile.", {"name": {"type": "string"}, "title": {"type": "string"}, "values": {"type": "object"}}, {}),
 "undo_profile_edit": ("control", lambda a: _act("revert", a), "Restore a profile to how it was before its last edit (last 10 saves are kept).", {"name": {"type": "string"}}, {"destructiveHint": True}),
 "delete_profile": ("control", lambda a: _act("delete", a), "Delete a COPIED profile (built-in ones and the active one cannot be deleted). Model files are not touched.", {"name": {"type": "string"}}, {"destructiveHint": True}),
}


def mcp_handle(msg, tname, scope):
    """One JSON-RPC message -> response dict, or None for a notification."""
    mid, method, params = msg.get("id"), msg.get("method"), msg.get("params") or {}
    if mid is None:
        return None

    def ok(r):
        return {"jsonrpc": "2.0", "id": mid, "result": r}

    def err(code, text):
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": text}}
    if method == "initialize":
        return ok({"protocolVersion": params.get("protocolVersion", "2025-03-26"), "capabilities": {"tools": {}},
                   "serverInfo": {"name": os.uname().nodename, "version": "1.0"},
                   "instructions": "Manage the inference box: GPU power limit, engines, models and profiles. Profiles are saved launch configs; exactly one is active and serves on port 8081. Switching takes the serving model offline for 1 to 2 minutes. Prefer get_status first."})
    if method == "ping":
        return ok({})
    if method == "tools/list":
        return ok({"tools": [{"name": n, "description": d, "inputSchema": {"type": "object", "properties": pr, "required": [k for k in pr if k in ("name", "watts", "new")]},
                              "annotations": {"readOnlyHint": sc == "read", **an}} for n, (sc, f, d, pr, an) in TOOLS.items() if sc == "read" or scope == "control"]})
    if method == "tools/call":
        name, args = params.get("name"), params.get("arguments") or {}
        t = TOOLS.get(name)
        if not t or (t[0] == "control" and scope != "control"):
            return err(-32602, "unknown tool" if not t else "this token is read-only")
        try:
            res, bad = t[1](args), False
        except (ValueError, SystemExit) as e:
            res, bad = {"error": str(e)}, True
        except Exception:
            res, bad = {"error": "failed"}, True
        if t[0] == "control":
            try:
                with open(MCP_LOG, "a") as f:
                    f.write(f"{time.strftime('%F %T')} {tname} {name} {json.dumps(args)[:500]} -> {'ERROR ' + res['error'] if bad else 'ok'}\n")
            except OSError:
                pass
        return ok({"content": [{"type": "text", "text": json.dumps(res, indent=1, default=str)}], "isError": bad})
    return err(-32601, "method not found")


class H(BaseHTTPRequestHandler):
    def _ip(self):
        """Behind Tailscale Serve every request comes from 127.0.0.1; take the real client from X-Forwarded-For, but only from that local proxy."""
        peer = self.client_address[0]
        xff = self.headers.get("X-Forwarded-For", "")
        return xff.split(",")[0].strip() if peer in ("127.0.0.1", "::1") and xff else peer

    def _https(self):
        return self.client_address[0] in ("127.0.0.1", "::1") and self.headers.get("X-Forwarded-Proto", "").lower() == "https"

    def _send(self, code, body, ctype="text/html; charset=utf-8", headers=()):
        body = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self._https():
            self.send_header("Strict-Transport-Security", "max-age=31536000")
        for k, v in headers:
            self.send_header(k, v + ("; Secure" if k == "Set-Cookie" and v.startswith("sid=") and not v.startswith("sid=;") and self._https() else ""))
        self.end_headers()
        self.wfile.write(body)

    def _gate(self, path):
        """True if the request may continue. Otherwise the response (login redirect / 401 / setup message) is already sent."""
        if not auth_conf():
            self._send(503, "<p style='font:16px system-ui;padding:2em'>No password is set yet. On the box run: <code>python3 ~/status-page/server.py --set-password</code>, then restart the page.</p>")
            return False
        if session_ok(self.headers.get("Cookie")):
            return True
        if path.startswith("/api/"):
            self._send(401, json.dumps({"ok": False, "error": "login required"}), "application/json")
        else:
            self._send(303, "", headers=[("Location", "/login")])
        return False

    def _login(self):
        n = min(int(self.headers.get("Content-Length", 0)), 2000)
        f = parse_qs(self.rfile.read(n).decode(errors="replace"))
        ip = self._ip()
        tok, err = check_login(f.get("user", [""])[0], f.get("password", [""])[0], ip)
        if tok:
            self._send(303, "", headers=[("Location", "/"), ("Set-Cookie", f"sid={tok}; HttpOnly; SameSite=Strict; Path=/; Max-Age={SESSION_SECONDS}")])
        else:
            time.sleep(1)
            self._send(401, LOGIN_PAGE.replace("__ERR__", err))

    def _mcp(self):
        who = token_check(self.headers.get("Authorization"), self._ip())
        if not who:
            return self._send(401, json.dumps({"error": "bad or missing token"}), "application/json", [("WWW-Authenticate", "Bearer")])
        try:
            msg = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 65536)) or b"{}")
        except ValueError:
            return self._send(400, json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}), "application/json")
        batch = msg if isinstance(msg, list) else [msg]
        out = [r for r in (mcp_handle(m, *who) for m in batch if isinstance(m, dict)) if r]
        if not out:
            return self._send(202, "")
        self._send(200, json.dumps(out if isinstance(msg, list) else out[0]), "application/json")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/mcp":
            return self._send(405, "", headers=[("Allow", "POST")])
        if path == "/login":
            return self._send(200, LOGIN_PAGE.replace("__ERR__", ""))
        if not self._gate(path):
            return
        if path in ("/", "/index.html"):
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        elif path == "/api/status":
            body, ctype = json.dumps(status()).encode(), "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        path0 = self.path.split("?")[0]
        if path0 == "/mcp":
            return self._mcp()
        if path0 == "/login":
            return self._login()
        if path0 == "/logout":
            tok = next((v for k, _, v in (x.strip().partition("=") for x in (self.headers.get("Cookie") or "").split(";")) if k == "sid"), None)
            with _lock:
                _sessions.pop(tok, None)
            return self._send(303, "", headers=[("Location", "/login"), ("Set-Cookie", "sid=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0")])
        if not self._gate(path0):
            return
        if self.path.split("?")[0] not in ("/api/power", "/api/switch", "/api/profile"):
            self.send_error(404)
            return
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        ok_origin = origin is None or origin.split("://", 1)[-1] == host
        if self.headers.get("X-Requested-With") != "status-page" or not ok_origin:
            code, res = 403, {"ok": False, "error": "request not allowed"}
        else:
            try:
                n = min(int(self.headers.get("Content-Length", 0)), 20000)
                data = json.loads(self.rfile.read(n) or b"{}")
                if self.path.split("?")[0] == "/api/switch":
                    code, res = start_switch(str(data.get("profile", "")), data.get("force") is True)
                elif self.path.split("?")[0] == "/api/profile":
                    code, res = profile_action(data)
                else:
                    w = data.get("watts")
                    code, res = set_power(w) if isinstance(w, int) and not isinstance(w, bool) else (400, {"ok": False, "error": "watts must be a whole number"})
            except Exception:
                code, res = 400, {"ok": False, "error": "bad request"}
        body = json.dumps(res).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--set-password", action="store_true", help="choose the login username and password (typed on the box, never passed as an argument)")
    ap.add_argument("--make-token", metavar="NAME", help="create an access token for the MCP endpoint (shown once)")
    ap.add_argument("--scope", choices=["read", "control"], default="control")
    ap.add_argument("--revoke-token", metavar="NAME")
    ap.add_argument("--list-tokens", action="store_true")
    a = ap.parse_args()
    if a.make_token or a.revoke_token or a.list_tokens:
        token_cli(a)
        raise SystemExit(0)
    if a.set_password:
        set_password()
        raise SystemExit(0)
    threading.Thread(target=sampler, daemon=True).start()
    engine_versions()
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
