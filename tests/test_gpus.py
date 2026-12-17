"""GPU discovery, power-limit requests and the root helper, against a fake /sys and a fake nvidia-smi."""
import importlib.util, json, os, re, shutil, subprocess, sys, tempfile, unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "inference"))
import boxconfig, gpus  # noqa: E402

A1, A2, N1, N2, IGPU = "0000:03:00.0", "0000:04:00.0", "0000:0a:00.0", "0000:0b:00.0", "0000:00:02.0"

# pci.bus_id, name, draw, limit, default, min, max, temp, mem temp, fan, busy, used, total, sclk, mclk, max sclk, max mclk
ROWS = {N1: "00000000:0A:00.0, NVIDIA RTX 6000, 80.50, 300.00, 300.00, 100.00, 450.00, 55, [N/A], 30, 90, 1000, 49140, 2100, 9500, 2800, 10000",
        N2: "00000000:0B:00.0, NVIDIA Laptop GPU, [N/A], [N/A], [N/A], [N/A], [N/A], 40, [N/A], [N/A], 0, 10, 8192, 300, 405, 2100, 7000"}

# A stateful stand-in: -pl stores the limit under $SMI_STATE, the queries read it back.
SMI = """#!/bin/bash
pci=; q=; pl=
while [ $# -gt 0 ]; do case "$1" in -i) pci=$2; shift 2;; -pl) pl=$2; shift 2;; -pm) shift 2;; --query-gpu=*) q=${1#*=}; shift;; *) shift;; esac; done
if [ -n "$pl" ]; then echo "$pl" > "$SMI_STATE/$pci"; exit 0; fi
case "$q" in
  power.min_limit) echo 100.00;; power.max_limit) echo 450.00;; power.default_limit) echo 300.00;;
  power.limit) echo "$(cat "$SMI_STATE/$pci" 2>/dev/null || echo 300).00";;
  *) cat "$SMI_STATE/rows";;
esac
"""


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(str(text))
    os.chmod(path, mode)


def read(path):
    with open(path) as f:
        return f.read().strip()


class Fake(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.sys = f"{self.tmp}/sys"
        self.state = f"{self.tmp}/smi"
        self.smi = f"{self.tmp}/bin/nvidia-smi"
        write(self.smi, SMI, 0o755)
        write(f"{self.tmp}/bin/logger", "#!/bin/sh\n", 0o755)
        write(f"{self.state}/rows", "")
        env = mock.patch.dict(os.environ, {"SMI_STATE": self.state, "PATH": f"{self.tmp}/bin:{os.environ['PATH']}"})
        env.start()
        self.addCleanup(env.stop)
        for name, value in (("SYSFS", self.sys), ("SMI", self.smi)):
            p = mock.patch.object(gpus, name, value)
            p.start()
            self.addCleanup(p.stop)
        gpus._names.clear()
        gpus._cache.update(key=None, t=0.0, v=[])

    def amd(self, pci, cap=250, power=True):
        dev = f"{self.sys}/bus/pci/devices/{pci}"
        write(f"{dev}/vendor", "0x1002")
        write(f"{dev}/product_name", "Radeon " + pci)
        write(f"{dev}/pp_dpm_sclk", "0: 500Mhz\n1: 2900Mhz *\n")
        hw = f"{dev}/hwmon/hwmon1"
        write(f"{hw}/temp2_input", 61000)
        if power:
            for f, w in (("power1_cap", cap), ("power1_cap_default", 300), ("power1_cap_min", 210), ("power1_cap_max", 300)):
                write(f"{hw}/{f}", w * 1000000)
        return dev

    def nvidia(self, *pcis):
        for p in pcis:
            write(f"{self.sys}/bus/pci/devices/{p}/vendor", "0x10de")
        write(f"{self.state}/rows", "".join(ROWS[p] + "\n" for p in pcis))


class Discovery(Fake):
    def test_mixed_box_in_address_order_without_integrated_graphics(self):
        self.amd(A1)
        self.amd(IGPU, power=False)
        self.nvidia(N1, N2)
        got = gpus.read(None)
        self.assertEqual([g["pci"] for g in got], [A1, N1, N2])
        amd, nv, laptop = got
        self.assertEqual((amd["cap_w"], amd["junction_c"], amd["sclk_max_mhz"], amd["name"]), (250, 61, 2900, "Radeon " + A1))
        self.assertEqual((nv["vendor"], nv["cap_max_w"], nv["mem_c"], nv["fan_pct"], nv["vram_total_mib"]), ("nvidia", 450, None, 30, 49140))
        self.assertIsNone(laptop["cap_w"])
        self.assertTrue(all(set(g) == set(gpus.KEYS) for g in got))

    def test_only_keeps_the_asked_order_and_skips_missing_cards(self):
        self.amd(A1)
        self.amd(A2)
        self.assertEqual([g["pci"] for g in gpus.read([A2, "0000:99:00.0", A1])], [A2, A1])

    def test_no_driver_means_no_nvidia_cards(self):
        self.nvidia(N1)
        with mock.patch.object(gpus, "SMI", f"{self.tmp}/missing"):
            self.assertEqual(gpus.read(None), [])

    def test_which_cards_the_config_asks_for(self):
        self.assertIsNone(gpus.wanted({"gpus": None, "gpu_pci": None}, ""))
        self.assertEqual(gpus.wanted({"gpus": None, "gpu_pci": A1}, A2), [A1])
        self.assertEqual(gpus.wanted({"gpus": [N1, A1], "gpu_pci": A2}), [N1, A1])
        self.assertEqual(gpus.wanted({"gpus": None, "gpu_pci": None}, A2), [A2])

    def test_config_rejects_bad_gpu_lists(self):
        for bad in ([], [A1, A1], ["03:00.0"], A1):
            with self.assertRaises(boxconfig.ConfigError):
                boxconfig.validate(dict(boxconfig.defaults(), gpus=bad))
        boxconfig.validate(dict(boxconfig.defaults(), gpus=[A1, N1]))


class SudoRules(unittest.TestCase):
    """The installer's power_rules function, run on its own."""

    def rules(self, limits):
        with open(os.path.join(REPO, "scripts", "install.sh")) as f:
            fn = re.search(r"^power_rules\(\) \{.*?^\}$", f.read(), re.M | re.S).group(0)
        out = subprocess.run(["bash", "-c", fn + "\npower_rules bob"], input=limits, capture_output=True, text=True, check=True).stdout
        prefix = "bob ALL=(root) NOPASSWD: /usr/local/sbin/gpu-power-set "
        self.assertTrue(all(line.startswith(prefix) for line in out.splitlines()))
        return [line[len(prefix):] for line in out.splitlines()]

    def test_one_literal_rule_per_value_in_each_cards_range(self):
        r = self.rules("0000:04:00.0 350 100 400\n0000:0a:00.0 250 200 300\n")
        self.assertEqual(sum(x.startswith("0000\\:04\\:00.0 ") for x in r), 301)
        self.assertEqual(sum(x.startswith("0000\\:0a\\:00.0 ") for x in r), 101)
        self.assertEqual([x for x in r if " " not in x], [str(w) for w in range(100, 401)])   # first card only
        self.assertFalse([x for x in r if "[" in x or "*" in x])

    def test_no_range_no_rules_and_zero_minimum(self):
        r = self.rules("0000:04:00.0 - - -\n0000:0a:00.0 12 0 12\n")
        self.assertEqual(r, ["0000\\:0a\\:00.0 %d" % w for w in (10, 11, 12)])


class SetPower(Fake):
    def setUp(self):
        super().setUp()
        with mock.patch.dict(os.environ, {"HOME": self.tmp, "INFERENCE_CONTROL_CONFIG": f"{self.tmp}/none.json", "STATUS_GPU_PCI": ""}):
            spec = importlib.util.spec_from_file_location("page", os.path.join(REPO, "status-page", "server.py"))
            self.page = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.page)

    def test_refuses_without_calling_the_helper(self):
        self.amd(A1)
        self.nvidia(N2)
        with mock.patch.object(self.page.subprocess, "run", wraps=subprocess.run) as run:
            for watts, pci, say in ((250, None, "say which GPU"), (250, "0000:99:00.0", "unknown GPU"), (400, A1, "210-300"),
                                    (True, A1, "210-300"), ("250", A1, "210-300"), (250, N2, "no power control")):
                code, res = self.page.set_power(watts, pci)
                self.assertEqual((code, res["ok"]), (400, False))
                self.assertIn(say, res["error"])
            self.assertFalse([c for c in run.call_args_list if c.args[0][0] == "sudo"])

    def test_passes_the_card_to_the_helper_and_limits_the_rate_per_card(self):
        self.amd(A1)
        self.amd(A2)
        real, calls = subprocess.run, []

        def run(cmd, **kw):
            if cmd[0] != "sudo":
                return real(cmd, **kw)
            calls.append(cmd[-2:])
            return subprocess.CompletedProcess(cmd, 0, "ok", "")
        with mock.patch.object(self.page.subprocess, "run", run):
            self.assertEqual(self.page.set_power(260, A1)[0], 200)
            self.assertEqual(self.page.set_power(270, A2)[0], 200)
            self.assertEqual(self.page.set_power(270, A1)[0], 429)
        self.assertEqual(calls, [[A1, "260"], [A2, "270"]])

    def test_one_card_needs_no_address(self):
        self.amd(A1)
        with mock.patch.object(self.page.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "ok", "")) as run:
            self.assertEqual(self.page.set_power(260)[0], 200)
        self.assertEqual(run.call_args_list[-1].args[0][-2:], [A1, "260"])


class Helper(Fake):
    def setUp(self):
        super().setUp()
        self.dev = self.amd(A1)
        self.nvidia(N1)
        self.saved = f"{self.tmp}/saved"
        with open(os.path.join(REPO, "gpu-power", "gpu-power-set")) as f:
            text = f.read()
        for old, new in (('"@GPUS@"', f'"{A1} {N1}"'), ("SYS=/sys/bus/pci/devices", f"SYS={self.sys}/bus/pci/devices"),
                         ("SAVED=/etc/gpu-power-limit.d", f"SAVED={self.saved}"), ("WAIT=60", "WAIT=1")):
            self.assertIn(old, text)
            text = text.replace(old, new)
        self.helper = f"{self.tmp}/gpu-power-set"
        write(self.helper, text, 0o755)

    def run_helper(self, *a):
        return subprocess.run([self.helper, *a], capture_output=True, text=True)

    def cap(self):
        return int(read(f"{self.dev}/hwmon/hwmon1/power1_cap")) // 1000000

    def test_sets_and_saves_each_vendor(self):
        self.assertEqual(self.run_helper(A1, "220").returncode, 0)
        self.assertEqual(self.run_helper(N1, "400").returncode, 0)
        self.assertEqual((self.cap(), read(f"{self.state}/{N1}")), (220, "400"))
        self.assertEqual((read(f"{self.saved}/{A1}"), read(f"{self.saved}/{N1}")), ("220", "400"))
        self.assertEqual(self.run_helper("230").returncode, 0)          # one argument: the first card
        self.assertEqual(self.cap(), 230)

    def test_refusals_change_nothing(self):
        for a in ((A1, "301"), (A1, "209"), (N1, "500"), (N1, "99"), (A2, "250"), (A1 + " " + N1, "250"), (A1, "25x"), ()):
            self.assertNotEqual(self.run_helper(*a).returncode, 0, a)
        self.assertEqual(self.cap(), 250)
        self.assertFalse(os.path.exists(self.saved))

    def test_apply_and_restore(self):
        write(f"{self.saved}/{A1}", "215\n")
        write(f"{self.saved}/{N1}", "350\n")
        r = self.run_helper("apply")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual((self.cap(), read(f"{self.state}/{N1}")), (215, "350"))
        self.assertEqual(self.run_helper("restore").returncode, 0)
        self.assertEqual((self.cap(), read(f"{self.state}/{N1}")), (300, "300"))


if __name__ == "__main__":
    unittest.main()
