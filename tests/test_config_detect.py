"""python3 -m unittest discover tests      (standard library only; no GPU, systemd or real engines needed)"""
import importlib.util, json, os, shutil, sys, tempfile, unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "inference"))
import boxconfig, consolidate, detect, unitscan  # noqa: E402

LLAMA = 'echo "version: 12987 (abc)" >&2'
STRATA = 'echo "strata 0.2.24 (build 2026.12.01)"'


class Box(unittest.TestCase):
    """A fake box in a temporary HOME."""

    def setUp(self):
        self.tmp = os.path.realpath(tempfile.mkdtemp())
        self.home = f"{self.tmp}/home"
        self.models = f"{self.tmp}/models"
        self.pd = f"{self.home}/inference-profiles"
        os.makedirs(self.pd)
        self.old = dict(os.environ)
        os.environ["HOME"] = self.home
        os.environ["INFERENCE_CONTROL_CONFIG"] = f"{self.tmp}/config.json"

        for name, value in (("SYSTEM_DIRS", [f"{self.tmp}/systemd"]), ("USER_DIRS", ["~/.config/systemd/user"]),   # not this machine's units
                            ("systemctl", self.systemctl)):
            p = mock.patch.object(unitscan, name, value)
            p.start()
            self.addCleanup(p.stop)

    def systemctl(self, *a):
        return ""

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.old)
        shutil.rmtree(self.tmp)

    def file(self, path, text="", mode=0o644, size=None):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
            if size:
                f.truncate(size)
        os.chmod(path, mode)
        return path

    def program(self, path, body, mode=0o755):
        return self.file(path, f"#!/bin/sh\n{body}\n", mode)

    def config(self, **kw):
        kw.setdefault("search_roots", [self.home])
        kw.setdefault("model_dirs", [{"path": self.models}])
        self.file(f"{self.tmp}/config.json", json.dumps(kw))

    def detect(self, write=False):
        def problems(p):
            return [f"missing {f}" for f in [p["argv"][0], *p["files"]] if not os.path.exists(f)]
        return detect.run(self.pd, problems, write=write, min_model=100, min_projector=10)


class Config(Box):
    def test_defaults_without_a_file_and_after_removing_it(self):
        before = boxconfig.load()
        self.assertEqual([e["name"] for e in before["engines"]][:2], ["Strata", "Strata (previous)"])
        self.assertEqual([d["path"] for d in before["model_dirs"]], ["/opt/models/gguf", "/opt/models/rad", "/opt/models/strata"])
        self.assertEqual((before["port"], before["page_port"]), (8081, 8090))
        self.config(port=9000)
        self.assertEqual(boxconfig.load()["port"], 9000)
        os.remove(boxconfig.path())
        self.assertEqual(boxconfig.load(), before)

    def test_invalid_files_are_refused(self):
        for bad in ({"prot": 1}, {"port": "8081"}, {"gpu_pci": "03:00"}, {"model_dirs": [{"path": "rel"}]},
                    {"engines": [{"name": "x", "path": "/x", "match": "x", "kind": "vllm"}]},
                    {"engines": [{"name": "x", "path": "/x", "match": "x", "kind": "llama", "probe": ["/bin/sh"], "regex": "(.)"}]},
                    {"engines": [{"name": "x", "path": "/x", "match": "x", "kind": "llama", "probe": ["bin/x"], "regex": "none"}]},
                    {"engines": [{"name": "x", "path": "/x", "match": "x", "kind": "radiance", "version": "<b>2.9</b>"}]},
                    {"engines": [{"name": "x", "path": "/x", "match": "x", "kind": "radiance", "version": 2.9}]}):
            self.file(boxconfig.path(), json.dumps(bad))
            with self.assertRaises(boxconfig.ConfigError, msg=bad):
                boxconfig.load()
        self.file(boxconfig.path(), "{not json")
        with self.assertRaises(boxconfig.ConfigError):
            boxconfig.load()

    def test_server_and_launcher_take_their_lists_from_the_file(self):
        self.config(engines=[{"name": "mine", "kind": "llama", "path": "$HOME/x", "match": "x"}], port=9001, page_port=9002)
        self.file(f"{self.models}/m.gguf", size=300 * 1024 * 1024)        # sparse
        mods = []
        for name, rel in (("t_server", "status-page/server.py"), ("t_launcher", "inference/launcher.py")):
            spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
            mods.append(importlib.util.module_from_spec(spec))
            spec.loader.exec_module(mods[-1])
        server, launcher = mods
        self.assertEqual(server.engine_versions(), [{"name": "mine", "path": f"{self.home}/x", "version": "?", "installed": False}])
        self.assertEqual([m["base"] for m in server.model_files()], ["m.gguf"])
        self.assertEqual(server.PORTS, [9001, 8097])
        self.assertEqual(launcher.model_files(".gguf"), [f"{self.models}/m.gguf"])


class Versions(Box):
    def test_probe_cmake_and_failures(self):
        root = f"{self.home}/e"
        self.program(f"{root}/bin/llama", LLAMA)
        self.program(f"{root}/bin/strata", STRATA)
        base = {"name": "e", "path": root, "match": "e"}
        self.assertEqual(boxconfig.version(dict(base, probe=["bin/llama"], regex=boxconfig.LLAMA_VERSION)), ("12987 (abc)", True))
        self.assertEqual(boxconfig.version(dict(base, probe=["bin/strata"], regex=boxconfig.STRATA_VERSION)), ("0.2.24 (build 2026.12.01)", True))
        self.file(f"{root}/CMakeLists.txt", "project(radiance VERSION 2.9.0 LANGUAGES CXX)")
        self.assertEqual(boxconfig.version(dict(base, cmake=True)), ("2.9.0", True))
        self.assertEqual(boxconfig.version(dict(base, probe=["bin/none"], regex="(.)")), ("?", False))
        self.program(f"{root}/bin/slow", "sleep 5")
        self.assertEqual(boxconfig.version(dict(base, probe=["bin/slow"], regex="(.)"), timeout=0.2), ("?", True))

    def test_fixed_version_is_only_a_fallback(self):
        root = f"{self.home}/r"
        self.program(f"{root}/bin/radiance", "echo 'E no --version here'")        # an installed Radiance that prints no version
        base = {"name": "r", "path": root, "match": "r", "kind": "radiance", "version": "2.9.0"}
        probe = dict(base, probe=["bin/radiance", "--version"], regex=r"(\d+\.\d+[\d.]*)")
        self.assertEqual(boxconfig.version(probe), ("2.9.0", True))                  # probe finds nothing: the fixed one
        self.assertEqual(boxconfig.version(base), ("2.9.0", True))                   # no probe at all
        self.assertEqual(boxconfig.version(dict(base, path=f"{self.home}/gone")), ("?", False))     # not installed: no version to claim
        self.assertEqual(boxconfig.version(dict(probe, probe=["bin/none", "--version"])), ("?", False))
        self.program(f"{root}/bin/radiance", "echo 'radiance 3.1.0'")
        self.assertEqual(boxconfig.version(probe), ("3.1.0", True))                  # a real answer wins
        self.file(f"{root}/CMakeLists.txt", "project(radiance VERSION 2.8.0 LANGUAGES CXX)")
        self.assertEqual(boxconfig.version(dict(base, cmake=True)), ("2.8.0", True))
        self.file(boxconfig.path(), json.dumps({"engines": [base]}))
        self.assertEqual(boxconfig.load()["engines"][0]["version"], "2.9.0")


class Models(Box):
    def test_split_parts_projectors_and_small_files(self):
        for n in (1, 2, 3):
            self.file(f"{self.models}/a/big-{n:05d}-of-00003.gguf", size=50)
        self.file(f"{self.models}/a/mmproj-big.gguf", size=20)
        self.file(f"{self.models}/a/tiny.gguf", size=5)
        self.file(f"{self.models}/a/mtp-big.gguf", size=500)
        self.file(f"{self.models}/b/half-00001-of-00002.gguf", size=500)
        self.file(f"{self.models}/hf/secret.gguf", size=500)
        models, projectors = detect.scan_models([{"path": self.models, "extensions": [".gguf"]}], 100, 10)
        self.assertEqual([(m["name"], len(m["parts"]), m["missing"]) for m in models], [("big", 3, 0), ("half", 1, 1)])
        self.assertTrue(models[0]["path"].endswith("big-00001-of-00003.gguf"))
        self.assertEqual(projectors, [f"{self.models}/a/mmproj-big.gguf"])


class Detect(Box):
    def setUp(self):
        super().setUp()
        h = self.home
        self.vk = self.program(f"{h}/llama.cpp-qwen4/build-vulkan/bin/llama-server", LLAMA)
        self.strata = self.program(f"{h}/Strata-0224/terminal/bin/strata", STRATA)
        self.rad = self.program(f"{h}/radiance-280/build/bin/radiance", "exit 1")
        self.file(f"{h}/radiance-280/CMakeLists.txt", "project(radiance VERSION 2.8.0)")
        os.makedirs(f"{h}/radiance-280/build/radiance_home")
        self.file(f"{self.models}/q/q.gguf", size=200)
        self.file(f"{self.models}/q/mmproj-q.gguf", size=20)
        self.file(f"{self.models}/r.rad", size=200)
        self.file(f"{self.models}/s.strata", size=200)
        self.file(f"{self.models}/q/s-Vision-v2.strata", size=200)
        self.program(f"{h}/Strata-0224/terminal/engine/strata", "exit 1")            # internal binaries: not installs
        self.program(f"{h}/Strata-backup/engine/strata", "exit 1")
        self.config()

    def test_engines_reproduce_the_default_entries(self):
        got = {e["name"]: e for e in self.detect()["config"]["engines"]}
        self.assertEqual(sorted(got), ["Radiance 2.8", "Strata 0.2.24", "llama.cpp qwen4 (Vulkan)"])
        os.remove(boxconfig.path())
        want = {e["name"]: e for e in boxconfig.defaults()["engines"]}
        for name, default in (("llama.cpp qwen4 (Vulkan)", "llama.cpp qwen4 (Vulkan)"), ("Radiance 2.8", "Radiance 2.8"), ("Strata 0.2.24", "Strata")):
            d = dict(want[default], name=name, path=boxconfig.ex(want[default]["path"]))
            self.assertEqual(got[name], d)

    def test_one_engine_installed_at_several_paths_is_listed_once(self):
        h, opt = self.home, f"{self.tmp}/opt"
        same = "echo radiance 2.9"
        copies = [f"{h}/radiance-290/build-gfx1201/bin/radiance", f"{h}/radiance-290/build-gfx1201/oot/prefix/bin/radiance",
                  f"{opt}/radiance-290-gfx1201/bin/radiance"]
        for p in copies:
            self.program(p, same)
        self.file(f"{h}/radiance-290/build-gfx1201/bin/radiance-tests", "other build output")    # a build folder holds more than the engine
        self.program(f"{h}/radiance-300/build/bin/radiance", "echo radiance 3.0")           # another build: stays
        paths = [p for p, _ in detect.find_binaries([h, opt])]
        self.assertEqual([p for p in paths if "radiance-290" in p], [copies[2]])             # the installed copy, not the build ones
        self.assertIn(f"{h}/radiance-300/build/bin/radiance", paths)
        self.assertIn(self.vk, paths)
        self.config(search_roots=[h, opt])
        self.assertEqual(len([e for e in self.detect()["config"]["engines"] if "radiance-290" in e["path"]]), 1)

    def test_an_engine_in_the_config_keeps_its_name_and_version(self):
        h = self.home
        other = self.program(f"{h}/aaa/bin/radiance", "echo other build")                   # found first, would be named "Radiance"
        inst = self.program(f"{h}/inst/bin/radiance", "echo installed")
        self.config(engines=[{"name": "Radiance", "kind": "radiance", "path": f"{h}/inst", "match": inst, "version": "2.9.0"}])
        cfg = boxconfig.load()
        by = {x["binary"]: x for x in detect.detect_engines(cfg)}
        self.assertEqual(by[inst]["entry"]["name"], "Radiance")                              # the config's name wins the clash
        self.assertEqual((by[inst]["entry"]["version"], by[inst]["version"]), ("2.9.0", "2.9.0"))
        self.assertEqual(by[other]["entry"]["name"], "Radiance [aaa/bin]")
        self.assertNotIn("version", by[other]["entry"])
        names = [e["name"] for e in detect.choices(100, 10)["engines"]]                      # what New profile offers
        self.assertIn("Radiance", names)
        self.assertEqual(len(names), len(set(names)))
        added = detect.add_engines()["added"]                                                # Find new engines: only what the config lacks
        self.assertNotIn("Radiance", added)
        self.assertIn("Radiance [aaa/bin]", added)
        kept = {e["name"]: e for e in boxconfig.load()["engines"]}
        self.assertEqual(kept["Radiance"].get("version"), "2.9.0")
        self.assertEqual(len(kept), len(boxconfig.load()["engines"]))

    def test_same_binary_needs_the_same_bytes_and_the_same_files_beside_it(self):
        h = self.home
        a = self.program(f"{h}/a/bin/llama-server", "echo one")
        b = self.program(f"{h}/b/bin/llama-server", "echo one")
        c = self.program(f"{h}/c/bin/llama-server", "echo two")                            # same size, other bytes
        self.assertTrue(detect.same_binary(a, a))
        self.assertTrue(detect.same_binary(a, b))
        self.assertFalse(detect.same_binary(a, c))
        self.file(f"{h}/a/bin/libggml-hip.so", "x" * 10)                                     # a backend only one copy has
        self.assertFalse(detect.same_binary(a, b))
        self.file(f"{h}/b/bin/libggml-hip.so", "x" * 99)                                     # same name, other build
        self.assertFalse(detect.same_binary(a, b))
        self.file(f"{h}/b/bin/libggml-hip.so", "y" * 10)
        self.assertTrue(detect.same_binary(a, b))
        self.assertFalse(detect.same_binary(a, f"{h}/gone/llama-server"))

    def test_only_trusted_exact_names_inside_the_roots_are_run(self):
        ran = f"{self.tmp}/ran"
        bait = f"touch {ran}"
        self.program(f"{self.home}/x/strata-helper", bait)
        self.program(f"{self.home}/w/llama-server", bait, mode=0o757)          # world-writable
        self.program(f"{self.home}/.hidden/llama-server", bait)
        self.program(f"{self.tmp}/outside/llama-server", bait)
        os.makedirs(f"{self.home}/l")
        os.symlink(f"{self.tmp}/outside/llama-server", f"{self.home}/l/llama-server")
        self.detect()
        self.assertFalse(os.path.exists(ran))

    def test_proposes_without_writing(self):
        r = self.detect()
        self.assertFalse([s for s in r["skipped"] if "Vision" in s["model"]])
        self.assertEqual(r["written"], [])
        self.assertEqual(os.listdir(self.pd), [])
        by_kind = {p["profile"]["kind"]: p for p in r["profiles"].values()}
        self.assertEqual(sorted(by_kind), ["llama", "radiance"])
        self.assertEqual([p["problems"] for p in by_kind.values()], [[], []])
        self.assertIn("--mmproj", by_kind["llama"]["profile"]["argv"])
        self.assertIn("--metrics", by_kind["llama"]["profile"]["argv"])
        rad = by_kind["radiance"]
        self.assertTrue(rad["profile"]["strict_port"])
        self.assertIn(f"model: {self.models}/r.rad", list(rad["create"].values())[0])
        self.assertIn("Strata config", [s["reason"] for s in r["skipped"] if s["model"].endswith(".strata")][0])

    def test_write_creates_once_and_never_overwrites(self):
        os.remove(boxconfig.path())
        os.environ["INFERENCE_CONTROL_CONFIG"] = f"{self.tmp}/new/config.json"
        self.file(f"{self.tmp}/new/config.json", json.dumps({"search_roots": [self.home], "model_dirs": [{"path": self.models}]}))
        first = self.detect(write=True)
        self.assertEqual(first["not_written"], [f"{self.tmp}/new/config.json"])
        self.assertEqual(len([f for f in first["written"] if f.endswith(".json")]), 2)
        def read(f):
            with open(f) as fh:
                return fh.read()
        before = {f: read(f) for f in first["written"]}
        second = self.detect(write=True)
        self.assertEqual(second["profiles"], {})
        self.assertEqual(second["written"], [])
        self.assertEqual({f: read(f) for f in before}, before)

    def test_strata_profile_reuses_an_existing_config(self):
        cfg = self.file(f"{self.home}/Strata-0224/terminal/strata-s.json", json.dumps({"args": ["--native", f"{self.models}/s.strata"]}))
        p = [x["profile"] for x in self.detect()["profiles"].values() if x["profile"]["kind"] == "strata"]
        self.assertEqual(len(p), 1)
        self.assertIn(cfg, p[0]["argv"])

    def test_existing_profile_covers_its_engine_and_model(self):
        self.file(f"{self.pd}/mine.json", json.dumps({"argv": ["$HOME/llama.cpp-qwen4/build-vulkan/bin/llama-server", "-m", f"{self.models}/q/q.gguf"]}))
        r = self.detect()
        self.assertNotIn("llama", [p["profile"]["kind"] for p in r["profiles"].values()])
        self.assertIn("profile mine already covers it", [s["reason"] for s in r["skipped"]])


class Profiles(Box):
    """New profile, delete, adding engines, and what detection leaves out."""

    def setUp(self):
        super().setUp()
        self.bin = self.program(f"{self.home}/llama.cpp/build/bin/llama-server", LLAMA)
        self.model = self.file(f"{self.models}/q/q.gguf", size=200)
        self.config(engines=[])

    def launcher(self):
        spec = importlib.util.spec_from_file_location("t_profiles", os.path.join(REPO, "inference/launcher.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_new_profile_only_from_what_was_found(self):
        c = detect.choices(100, 10)["engines"]
        self.assertEqual([(e["name"], [m["path"] for m in e["models"]]) for e in c], [("llama.cpp", [self.model])])
        for engine, model in (("llama.cpp", "/etc/passwd"), ("/bin/sh", self.model)):
            with self.assertRaises(SystemExit):
                detect.new_profile(self.pd, "x", engine, model, lambda p: [], 100, 10)
        self.assertEqual(os.listdir(self.pd), [])
        detect.new_profile(self.pd, "x", "llama.cpp", self.model, lambda p: [], 100, 10)
        with open(f"{self.pd}/x.json") as f:
            self.assertEqual(json.load(f)["argv"][:3], [self.bin, "-m", self.model])
        with self.assertRaises(SystemExit):
            detect.new_profile(self.pd, "x", "llama.cpp", self.model, lambda p: [], 100, 10)

    def test_strata_config_may_name_a_later_part_of_a_split_model(self):
        self.program(f"{self.home}/Strata-1/terminal/bin/strata", STRATA)
        parts = [self.file(f"{self.models}/s/s-0000{i}-of-00002.gguf", size=200) for i in (1, 2)]
        self.file(f"{self.home}/Strata-1/terminal/strata-s.json", json.dumps({"args": ["--ple-gguf", parts[1]]}))
        strata = [e for e in detect.choices(100, 10)["engines"] if e["kind"] == "strata"]
        self.assertEqual([m["path"] for m in strata[0]["models"]], [parts[0]])

    def test_one_profile_per_model_and_no_helpers_or_backups(self):
        self.program(f"{self.home}/llama.cpp-two/build/bin/llama-server", LLAMA + "\n# a different build")      # not a copy of the first
        self.program(f"{self.home}/llama.cpp/build/bin.bak-old/llama-server", LLAMA)
        for n in ("trunk40-x.gguf", "Big-PLE-Q8_0.gguf"):
            self.file(f"{self.models}/q/{n}", size=200)
        r = self.detect()
        self.assertEqual([p["profile"]["files"] for p in r["profiles"].values()], [[self.model]])
        self.assertEqual(len(r["config"]["engines"]), 2)

    def test_add_engines_keeps_what_the_file_has(self):
        self.config(engines=[{"name": "mine", "kind": "llama", "path": "/x", "match": "x"}], page_port=9002)
        self.assertEqual(detect.add_engines()["added"], ["llama.cpp"])
        self.assertEqual([e["name"] for e in boxconfig.load()["engines"]], ["mine", "llama.cpp"])
        self.assertEqual(boxconfig.load()["page_port"], 9002)
        self.assertTrue(os.path.exists(boxconfig.path() + ".bak"))
        self.assertEqual(detect.add_engines()["added"], [])

    def test_page_finds_engines_without_a_restart(self):
        spec = importlib.util.spec_from_file_location("t_page", os.path.join(REPO, "status-page/server.py"))
        page = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(page)
        page.LAUNCHER = os.path.join(REPO, "inference/launcher.py")
        self.assertEqual(page.engine_versions(), [])
        code, res = page.find_engines()
        self.assertEqual((code, res["added"]), (200, ["llama.cpp"]))
        self.assertEqual([e["name"] for e in page.engine_versions()], ["llama.cpp"])

    def test_delete_moves_any_inactive_profile_aside(self):
        launcher = self.launcher()
        for n in ("a", "b"):
            self.file(f"{self.pd}/{n}.json", json.dumps({"argv": [self.bin]}))
        self.file(f"{self.pd}/active", "a\n")
        with self.assertRaises(SystemExit):
            launcher.cmd_delete("a")
        launcher.cmd_delete("b")
        self.assertEqual(launcher.names(), ["a"])
        self.assertEqual([f.split("-", 2)[2] for f in os.listdir(f"{self.pd}/deleted")], ["b.json"])


class Consolidate(Box):
    def setUp(self):
        super().setUp()
        self.config()
        os.makedirs(self.models)
        self.a = self.file(f"{self.home}/dl/qwen/q.gguf", "weights", size=200)
        self.proj = self.file(f"{self.home}/dl/qwen/mmproj-q.gguf", size=20)
        self.file(f"{self.home}/dl/qwen/tiny.gguf", size=5)
        self.file(f"{self.home}/.cache/h.gguf", size=200)

    def test_plain_detect_only_lists_the_moves(self):
        moves = self.detect()["moves"]
        self.assertEqual([(m["from"], m["to"], m["blocked"]) for m in moves],
                         [(self.proj, f"{self.models}/qwen/mmproj-q.gguf", None), (self.a, f"{self.models}/qwen/q.gguf", None)])
        self.assertFalse(os.path.islink(self.a))
        self.assertEqual(os.listdir(self.models), [])

    def test_consolidate_moves_links_back_and_profiles_use_the_new_path(self):
        self.program(f"{self.home}/llama.cpp/build/bin/llama-server", LLAMA)
        r = detect.run(self.pd, lambda p: [], min_model=100, min_projector=10, move_models=True)
        new = f"{self.models}/qwen/q.gguf"
        self.assertEqual(os.readlink(self.a), new)
        self.assertEqual(os.path.getsize(self.a), 200)
        self.assertEqual([p["profile"]["argv"][2] for p in r["profiles"].values()], [new])
        self.assertEqual(detect.run(self.pd, lambda p: [], min_model=100, min_projector=10)["moves"], [])

    def test_loose_models_in_a_generic_folder_get_their_own_folders(self):
        loose = f"{self.home}/models"
        one = self.file(f"{loose}/alpha.gguf", size=200)
        parts = [self.file(f"{loose}/beta-0000{i}-of-00002.gguf", size=200) for i in (1, 2)]
        moves = consolidate.plan(boxconfig.load(), 100, 10, in_use={one})
        got = {m["from"]: (m["to"], m["blocked"]) for m in moves if m["from"].startswith(loose + "/")}
        self.assertEqual(got[one], (f"{self.models}/alpha/alpha.gguf", "in use by a running process"))
        for p in parts:                                                  # a busy neighbour does not hold them back
            self.assertEqual(got[p], (f"{self.models}/beta/{os.path.basename(p)}", None))

    def test_open_files_and_existing_names_are_left_alone(self):
        cfg = boxconfig.load()
        busy = consolidate.plan(cfg, 100, 10, in_use={self.a})
        self.assertEqual({m["blocked"] for m in busy}, {"in use by a running process"})
        consolidate.apply(busy)
        self.assertFalse(os.path.islink(self.a))
        self.file(f"{self.models}/qwen/q.gguf", "other")
        consolidate.apply(consolidate.plan(cfg, 100, 10, in_use=set()))
        self.assertFalse(os.path.islink(self.a))
        with open(f"{self.models}/qwen/q.gguf") as f:
            self.assertEqual(f.read(), "other")

    def test_copy_path_across_filesystems_keeps_the_content(self):
        dest = f"{self.models}/x/q.gguf"
        with open(self.a, "rb") as f:
            before = f.read()
        consolidate.move(self.a, dest, False)
        self.assertEqual(os.readlink(self.a), dest)
        with open(dest, "rb") as f:
            self.assertEqual(f.read(), before)
        self.assertEqual(os.listdir(f"{self.models}/x"), ["q.gguf"])


if __name__ == "__main__":
    unittest.main()
