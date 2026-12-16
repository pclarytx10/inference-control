"""Profiles from the engine services already on a box, against fake unit files and a fake systemctl."""
import json, os, sys, unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "inference"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detect, launcher, unitscan  # noqa: E402
from test_config_detect import Box, LLAMA, STRATA  # noqa: E402


class UnitBox(Box):
    def setUp(self):
        super().setUp()
        self.config()
        self.units = f"{self.tmp}/systemd"
        self.srv = f"{self.tmp}/srv"                     # outside the search roots and model folders
        self.states = {}                                 # unit -> (is-active, is-enabled)
        self.llama = self.program(f"{self.srv}/llama.cpp/build/bin/llama-server", LLAMA)
        self.gguf = self.file(f"{self.srv}/weights/q.gguf", size=200)

    def systemctl(self, scope, verb, *args):
        if verb == "list-units":
            return ""
        return self.states.get(args[0], ("inactive", "disabled"))[0 if verb == "is-active" else 1]

    def unit(self, name, service, where=None):
        return self.file(f"{where or self.units}/{name}", f"[Unit]\nDescription=x\n\n[Service]\n{service}\n[Install]\nWantedBy=multi-user.target\n")

    def proposals(self, write=False):
        r = self.detect(write)
        return r, {v["unit"]: v["profile"] for v in r["profiles"].values() if v.get("unit")}


class Units(UnitBox):
    def test_multi_line_llama_unit_active_or_not(self):
        self.unit("llama-a.service", f"""WorkingDirectory={self.srv}
Environment=CUDA_VISIBLE_DEVICES=0,1 "GGML_X=a b"
Environment=HF_TOKEN=hf_abc123
ExecStart={self.llama} \\
    -m weights/q.gguf \\
    # a comment inside the command
    --port 8082 --host 0.0.0.0""")
        self.unit("llama-b.service", f"ExecStart={self.llama} -m {self.gguf} --alias b")
        self.states["llama-a.service"] = ("active", "enabled")
        r, p = self.proposals()
        a, b = p["llama-a.service"], p["llama-b.service"]
        self.assertEqual(a["argv"], [self.llama, "-m", "weights/q.gguf", "--port", "8082", "--host", "0.0.0.0"])
        self.assertEqual(a["env"], {"CUDA_VISIBLE_DEVICES": "0,1", "GGML_X": "a b"})
        self.assertEqual((a["cwd"], a["port"], a["files"]), (self.srv, 8082, [self.gguf]))
        self.assertEqual(a["source"], {"unit": "llama-a.service", "scope": "system", "active": True, "enabled": True})
        self.assertEqual((b["port"], b["cwd"], b["source"]["active"]), (8080, "/", False))
        self.assertIn("HF_TOKEN", a["notes"])
        self.assertNotIn("hf_abc123", json.dumps(r))
        self.assertIn(8082, r["config"]["extra_ports"])
        self.assertIn("12987", a["engine"])

    def test_strata_unit_drop_in_environment_file_and_write_once(self):
        root = f"{self.srv}/Strata"
        self.program(f"{root}/terminal/bin/strata", STRATA)
        python = self.program(f"{root}/terminal/.venv/bin/python", "exit 0")
        server = self.file(f"{root}/terminal/serve/server.py")
        model = self.file(f"{self.srv}/weights/s.strata", size=200)
        cfg = self.file(f"{root}/terminal/strata-s.json", json.dumps({"args": ["--native", model, "--trunk", model]}))
        envfile = self.file(f"{self.tmp}/env", '# c\nSTRATA_THREADS="8"\nWEBHOOK_SECRET=zzz999\n')
        self.unit("strata-q.service", f"WorkingDirectory={root}/terminal\nEnvironmentFile={envfile}\nExecStart=/bin/false")
        self.unit("strata-q.service.d/o.conf", f"ExecStart=\nExecStart={python} serve/server.py --config strata-s.json --port 8081")
        r, p = self.proposals(write=True)
        s = p["strata-q.service"]
        self.assertEqual(s["argv"], [python, "serve/server.py", "--config", cfg, "--port", "8081"])
        self.assertEqual((s["kind"], s["env"], s["files"]), ("strata", {"STRATA_THREADS": "8"}, [cfg, model]))
        self.assertNotIn("zzz999", json.dumps(r))
        self.assertIn(f"{self.pd}/strata-q.json", r["written"])
        self.assertTrue(os.path.exists(server))
        again, p = self.proposals(write=True)
        self.assertEqual((p, again["written"]), ({}, []))
        self.assertIn("profile strata-q already covers it", [x["reason"] for x in again["skipped"]])

    def test_radiance_port_comes_from_its_config_and_templates_from_their_instances(self):
        rad = self.program(f"{self.srv}/radiance/build/bin/radiance", "exit 1")
        self.file(f"{self.srv}/q4.yaml", f"server:\n  host: 0.0.0.0\n  port: 8097\nmodels:\n  q:\n    model: {self.gguf}\n")
        self.unit("rad@.service", f"ExecStart={rad} --config {self.srv}/%i.yaml")
        os.makedirs(f"{self.units}/multi-user.target.wants")
        os.symlink(f"{self.units}/rad@.service", f"{self.units}/multi-user.target.wants/rad@q4.service")
        _, p = self.proposals()
        r = p["rad@q4.service"]
        self.assertEqual((r["port"], r["files"], r["strict_port"]), (8097, [f"{self.srv}/q4.yaml", self.gguf], True))

    def test_user_units(self):
        self.unit("u.service", f"ExecStart=%h/llama-server -m {self.gguf} --port 8081", where=f"{self.home}/.config/systemd/user")
        _, p = self.proposals()
        self.assertEqual((p["u.service"]["argv"][0], p["u.service"]["cwd"], p["u.service"]["source"]["scope"]),
                         (f"{self.home}/llama-server", self.home, "user"))

    def test_units_that_cannot_be_copied_safely_are_refused_without_showing_values(self):
        run = f"ExecStart={self.llama} -m {self.gguf}"
        self.unit("flag.service", f"{run} --api-key sekrit1")
        self.unit("var.service", f"Environment=MY_TOKEN=sekrit2\n{run} --alias ${{MY_TOKEN}}")
        self.unit("gate.service", f"Environment=LLAMA_API_KEY=sekrit3\n{run}")
        self.unit("shell.service", f"ExecStart=/bin/bash -c 'exec {self.llama} -m {self.gguf}'")
        self.unit("ollama.service", "ExecStart=/usr/local/bin/ollama serve")
        self.unit("tunnel.service", "Environment=TUNNEL_TOKEN=sekrit4\nExecStart=/usr/bin/tunnel --token ${TUNNEL_TOKEN} %E")
        os.symlink(os.devnull, f"{self.units}/masked.service")
        r, p = self.proposals()
        self.assertEqual(p, {})
        self.assertEqual(sorted(s["unit"] for s in r["skipped"] if "unit" in s), ["flag.service", "gate.service", "shell.service", "var.service"])
        self.assertNotIn("sekrit", json.dumps(r))


class Switching(UnitBox):
    """The launcher must not start a profile beside the unit it was copied from."""

    def setUp(self):
        super().setUp()
        self.file(f"{self.pd}/a.json", json.dumps({"argv": [self.llama], "port": 8081, "source": {"unit": "a.service", "scope": "system"}}))
        self.file(f"{self.pd}/b.json", json.dumps({"argv": [self.llama], "port": 8081}))
        patches = {"PD": self.pd, "ACTIVE": f"{self.pd}/active", "STATE": f"{self.pd}/state.json", "LOCK": f"{self.pd}/.lock", "LOG": f"{self.pd}/log"}
        for k, v in patches.items():
            self.patch(launcher, k, v)
        self.patch(launcher, "sctl", lambda *a: "inactive")
        self.patch(launcher, "port_free", lambda *a: True)
        self.run = self.patch(launcher.subprocess, "run", mock.Mock())
        self.exec = self.patch(launcher.os, "execvpe", mock.Mock())
        self.patch(launcher, "wait_ready", lambda *a: True)

    def patch(self, obj, name, value):
        p = mock.patch.object(obj, name, value)
        p.start()
        self.addCleanup(p.stop)
        return value

    def test_refused_while_the_source_unit_runs_or_is_enabled(self):
        for st in (("active", "disabled"), ("activating", "disabled"), ("inactive", "enabled")):
            self.states["a.service"] = st
            for name in ("a", "b"):                      # any profile: it is the same GPU
                with self.assertRaises(SystemExit, msg=st) as e:
                    launcher.cmd_switch(name)
                self.assertIn("sudo systemctl disable --now a.service", str(e.exception))
            self.file(f"{self.pd}/active", "b")
            with self.assertRaises(SystemExit):
                launcher.cmd_run()
        self.run.assert_not_called()
        self.exec.assert_not_called()

    def test_allowed_once_stopped_and_disabled_unless_the_port_is_taken(self):
        with mock.patch.object(launcher, "port_free", lambda *a: False), self.assertRaises(SystemExit) as e:
            launcher.cmd_switch("a")
        self.assertIn("listening on port 8081", str(e.exception))
        self.run.assert_not_called()
        launcher.cmd_switch("a")
        self.assertEqual(launcher.active(), "a")


if __name__ == "__main__":
    unittest.main()
