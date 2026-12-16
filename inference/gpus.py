#!/usr/bin/env python3
"""The GPUs of this box: AMD from sysfs, NVIDIA from nvidia-smi. Read by the status page and the installer.
  gpus.py list              one line per GPU that would be shown: PCI address, vendor, name
  gpus.py limits [PCI ...]  "address watts" per GPU, "-" without power control; the named cards, else those shown (for the installer)
Every GPU is a dict with the same keys; a reading the card or driver does not give is None."""
import glob, os, subprocess, sys, threading, time

SYSFS = "/sys"
SMI = "nvidia-smi"
AMD, NVIDIA = "0x1002", "0x10de"

# nvidia-smi query field -> our key
SMI_FIELDS = (("pci.bus_id", "pci"), ("name", "name"), ("power.draw", "power_w"), ("power.limit", "cap_w"),
              ("power.default_limit", "cap_default_w"), ("power.min_limit", "cap_min_w"), ("power.max_limit", "cap_max_w"),
              ("temperature.gpu", "junction_c"), ("temperature.memory", "mem_c"), ("fan.speed", "fan_pct"), ("utilization.gpu", "busy_pct"),
              ("memory.used", "vram_used_mib"), ("memory.total", "vram_total_mib"), ("clocks.sm", "sclk_mhz"), ("clocks.mem", "mclk_mhz"),
              ("clocks.max.sm", "sclk_max_mhz"), ("clocks.max.mem", "mclk_max_mhz"))
KEYS = ("pci", "vendor", "name", "cap_w", "cap_default_w", "cap_min_w", "cap_max_w", "power_w", "edge_c", "junction_c", "mem_c",
        "edge_crit", "junction_crit", "mem_crit", "fan_rpm", "fan_max", "fan_pct", "sclk_mhz", "mclk_mhz", "sclk_max_mhz",
        "mclk_max_mhz", "busy_pct", "vram_used_mib", "vram_total_mib")

_cache = {"t": 0.0, "key": None, "v": []}
_lock = threading.Lock()


def rd(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def num(path, scale=1.0):
    try:
        return round(int(rd(path)) / scale, 1)
    except (TypeError, ValueError):
        return None


def norm_pci(s):
    """"00000000:0A:00.0" (nvidia-smi) and "0000:0a:00.0" (sysfs) are the same card."""
    domain, _, rest = str(s).strip().lower().partition(":")
    return f"{domain[-4:].rjust(4, '0')}:{rest}" if rest else domain


def _dpm_max(path):
    """Highest level in pp_dpm_sclk / pp_dpm_mclk ("2: 2900Mhz *")."""
    out = []
    for line in (rd(path) or "").splitlines():
        v = line.split(":", 1)[-1].lower().split("mhz")[0].strip()
        if v.isdigit():
            out.append(int(v))
    return max(out) if out else None


def amd_name(dev):
    name = rd(dev + "/product_name")
    if name:
        return name
    try:
        out = subprocess.run(["lspci", "-s", os.path.basename(dev)], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    name = out.split(": ", 1)[-1].strip() if ": " in out else ""
    return name or "AMD GPU"


_names = {}


def amd(dev):
    hw = next(iter(glob.glob(dev + "/hwmon/hwmon*")), None)
    if not hw:
        return None
    if dev not in _names:
        _names[dev] = amd_name(dev)
    d = dict.fromkeys(KEYS)
    d.update({
        "pci": os.path.basename(dev), "vendor": "amd", "name": _names[dev],
        "cap_w": num(hw + "/power1_cap", 1e6), "cap_default_w": num(hw + "/power1_cap_default", 1e6),
        "cap_min_w": num(hw + "/power1_cap_min", 1e6), "cap_max_w": num(hw + "/power1_cap_max", 1e6),
        "power_w": num(hw + "/power1_average", 1e6),
        "edge_c": num(hw + "/temp1_input", 1000), "junction_c": num(hw + "/temp2_input", 1000), "mem_c": num(hw + "/temp3_input", 1000),
        "edge_crit": num(hw + "/temp1_crit", 1000), "junction_crit": num(hw + "/temp2_crit", 1000), "mem_crit": num(hw + "/temp3_crit", 1000),
        "fan_rpm": num(hw + "/fan1_input"), "fan_max": num(hw + "/fan1_max"),
        "sclk_mhz": num(hw + "/freq1_input", 1e6), "mclk_mhz": num(hw + "/freq2_input", 1e6),
        "sclk_max_mhz": _dpm_max(dev + "/pp_dpm_sclk"), "mclk_max_mhz": _dpm_max(dev + "/pp_dpm_mclk"),
        "busy_pct": num(dev + "/gpu_busy_percent"),
        "vram_used_mib": num(dev + "/mem_info_vram_used", 1048576), "vram_total_mib": num(dev + "/mem_info_vram_total", 1048576),
    })
    return d


def nvidia():
    """Every NVIDIA card, from one nvidia-smi call. No driver or no card: []."""
    cmd = [SMI, "--query-gpu=" + ",".join(f for f, _ in SMI_FIELDS), "--format=csv,noheader,nounits"]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    if p.returncode != 0:
        return []
    out = []
    for line in p.stdout.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != len(SMI_FIELDS):
            continue
        d = dict.fromkeys(KEYS)
        for (_, key), v in zip(SMI_FIELDS, cells):
            if key in ("pci", "name"):
                d[key] = v
                continue
            try:
                d[key] = round(float(v), 1)
            except ValueError:            # [N/A], [Not Supported], ERR!
                d[key] = None
        d["pci"], d["vendor"] = norm_pci(d["pci"]), "nvidia"
        out.append(d)
    return out


def _sysfs_devices():
    return sorted(glob.glob(SYSFS + "/bus/pci/devices/*"))


def _discover(only):
    """only: list of PCI addresses in the wanted order, or None for every GPU."""
    devs = _sysfs_devices()
    cards = {}
    for dev in devs:
        # an AMD card counts if it has a power cap (leaves integrated graphics out), or if it was asked for by address
        if rd(dev + "/vendor") == AMD and (os.path.basename(dev) in (only or []) or glob.glob(dev + "/hwmon/hwmon*/power1_cap")):
            g = amd(dev)
            if g:
                cards[g["pci"]] = g
    if any(rd(dev + "/vendor") == NVIDIA for dev in devs):
        cards.update({g["pci"]: g for g in nvidia()})
    if only is None:
        return [cards[k] for k in sorted(cards)]
    return [cards[k] for k in only if k in cards]


def wanted(config, env_pci=None):
    """Which cards to show: "gpus", else the single "gpu_pci", else $STATUS_GPU_PCI (set by the installer's --gpu-pci), else None = all."""
    if config.get("gpus"):
        return config["gpus"]
    one = config.get("gpu_pci") or env_pci
    return [one] if one else None


def read(only=None, max_age=1.0):
    """Current readings, cached for max_age seconds (the page, the sampler and the API all ask)."""
    key = None if only is None else tuple(only)
    with _lock:
        if _cache["key"] != (key, SYSFS) or time.time() - _cache["t"] >= max_age:
            _cache.update(v=_discover(only), t=time.time(), key=(key, SYSFS))
        return [dict(g) for g in _cache["v"]]


if __name__ == "__main__":
    import boxconfig
    a = sys.argv[1:]
    if a[:1] == ["limits"]:
        for g in read(a[1:] or wanted(boxconfig.load())):
            print(g["pci"], *("-" if g[k] is None else int(g[k]) for k in ("cap_w", "cap_min_w", "cap_max_w")))
        sys.exit(0)
    if a != ["list"]:
        sys.exit(__doc__)
    for g in read(wanted(boxconfig.load())):
        print(f"{g['pci']}  {g['vendor']:6}  {g['name']}")
