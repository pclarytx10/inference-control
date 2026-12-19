# inference-control

Per-server control for a GPU inference box: one service that runs whichever engine **profile** is active, a web page to see and change what is running, GPU power-limit control (one or several GPUs, AMD or NVIDIA), and an **MCP endpoint** so an agent can do the same with typed, validated tools instead of a shell.

Status: built and in daily use on one box (a single AMD Radeon AI PRO R9700 serving Inkling, Qwen 3.8 27B and Qwen 4 through Strata, llama.cpp and Radiance). It is a personal infrastructure project published as-is; the built-in engine list and the example profiles in the repo are the author's. For another machine, `launcher.py detect` proposes a config file and profiles from the engine services and model files already there (see [Config and detection](#config-and-detection)); an AI agent following [AGENTS.md](AGENTS.md) reviews them with you, asking before anything privileged. Without an agent, review them by hand.

![The status page: profiles, GPU graphs, tiles and the power-limit control](docs/images/status-page.png)

*The status page under load: a 64K-token prompt running through the active profile at a 250 W power limit. The graphs cover the last 10 minutes, idle on the left and repeated requests on the right.*

## Where this fits

This is one part of a broader orchestration plan: let agents manage the infrastructure and automate the testing of models and engines across the servers, instead of doing it by hand over SSH.

| Layer | What it does | State |
|---|---|---|
| **Per-server control (this repository)** | On each inference box: one service running the active profile, a status page, GPU power control, and an MCP endpoint for agents | Built |
| **Fleet and pool management (second project)** | MCP capabilities added to a LiteLLM service, to manage the available servers and the pools that requests are routed to | Planned, separate project |
| **Benchmarks and automated testing** | The benchmark harness and sweep scripts live in a separate project. Agents will use the per-server tools here to switch a box to a profile, run a benchmark and record results | Harness exists separately; the automated runs do not yet |

What that means for the design:
- **Everything an agent needs is a tool, not a shell.** Status, engines, models, profiles, power and switching are MCP tools with typed settings and limits.
- **Profiles are the unit of testing.** A profile is a saved, validated launch config, so a test run can say exactly which engine, model and settings it measured, and a variant is a copy plus a few edited settings.
- **Stable routing.** Every profile serves on the same port (8081), so a router's route to the box does not change when the model behind it does. Pool membership and routing belong to the LiteLLM side.
- **Safe by default.** Switching takes the serving model offline, so tokens are scoped (`read` or `control`), every control call is logged, and a failed switch rolls back.

## What is in the box

| Path | What |
|---|---|
| `status-page/server.py` | Status page (port 8090), login, profile editor, power slider, and the MCP endpoint at `/mcp`. Python standard library only, runs as a normal user |
| `inference/launcher.py` | The profile engine: `list`, `check`, `copy`, `set`, `revert`, `delete`, `choices`, `new`, `switch`, `run`. Runs engines from saved profiles; validates every edit |
| `inference/catalog.py` | The whitelist of settings each engine kind lets a profile change, with types and limits (llama.cpp 39, Radiance 36, Strata 15). Checked against each engine's own `--help` |
| `inference/profiles/` | Example profiles (Strata, llama.cpp, Radiance) from the author's box, for reference. The installer does not copy them |
| `inference/boxconfig.py` | The per-box config file: engines, model folders, ports, GPUs |
| `inference/gpus.py` | Finds and reads the GPUs: AMD from sysfs, NVIDIA through `nvidia-smi` |
| `inference/detect.py`, `inference/unitscan.py`, `inference/consolidate.py` | `launcher.py detect`: proposes config and profiles (from engine services, then model files), and moves stray model files into the model folders |
| `tests/` | Unit tests: `python3 -m unittest discover tests` |
| `inference/inference.service` | The one systemd unit that runs the active profile |
| `gpu-power/` | Root helper and boot unit for the GPU power limits (AMD via the `power1_cap` hwmon file, NVIDIA via `nvidia-smi -pl`) |
| `scripts/install.sh` | Installer |
| `AGENTS.md` | Procedure and hard stops for an AI agent that deploys or operates this on a box (`CLAUDE.md` points to it) |
| `docs/first-deployment.md` | The operating log of the first deployment: benchmark results, tests, what was removed |

## Install

Installing with an AI agent? Give it [AGENTS.md](AGENTS.md); it covers the interview, install order, verification and where it must stop and ask you.

Needs Linux with systemd, Python 3, and an AMD or NVIDIA GPU if you want the power control. Run on the box, from the repo root:

```bash
sudo scripts/install.sh --enable          # or without --enable to install only
python3 ~/status-page/server.py --set-password
```

The status page is a user service. To have it start at boot: `systemctl --user enable --now engine-status` (or `--enable` above), and lingering on for that user (`loginctl show-user "$USER" -p Linger`; if `no`, `sudo loginctl enable-linger "$USER"`).

The installer copies files to the invoking user's home, installs the units, a root helper for the power limit, and two narrow sudoers rules (set power on the listed cards in whole watts inside each card's own range, listed one rule per value so that `sudo-rs` accepts them; start/stop/restart/reset-failed of `inference.service`). It installs no profiles and does not enable `inference.service`: create profiles in `~/inference-profiles/` first (see [Config and detection](#config-and-detection)), run `python3 ~/inference/launcher.py check`, choose one with `python3 ~/inference/launcher.py switch NAME` (see [Moving off the original services](#moving-off-the-original-services)), then `sudo systemctl enable inference` to start it at boot.

To update a box later: `git pull`, then `sudo scripts/install.sh` again, then `systemctl --user restart engine-status` to load the new page code. The installer rewrites code, units and sudoers rules from the repo but leaves your profiles, login, tokens and the running model alone; `inference.service` keeps running until you restart or switch it.

## Config and detection

What differs between boxes is in `~/.config/inference-control/config.json` (or `$INFERENCE_CONTROL_CONFIG`). The status page, launcher and installer read it. It holds no secrets. Without it the built-in defaults (the author's box) apply; `python3 ~/inference/boxconfig.py` prints what is in effect. A key in the file replaces that default as a whole.

| Key | What |
|---|---|
| `engines` | One entry per engine: `name`, `kind` (`llama`, `radiance`, `strata`), `path`, `match` (a string that identifies it in the process list), and either `probe` (program inside `path` plus arguments) with `regex`, or `"cmake": true` to read the version from `CMakeLists.txt`. Optional `version` (a short string such as `"2.9.0"`) is shown only when the engine cannot report its own: Radiance has no `--version`, so an installed copy without its source tree shows `?` unless you set it |
| `model_dirs` | `path`, `label`, `extensions` |
| `search_roots` | Where `detect` looks (default: home, `/opt`, `/usr/local`) |
| `port`, `page_port`, `extra_ports` | Port profiles serve on (8081), page port (8090), other ports asked for `/v1/models` |
| `gpu_pci` | PCI address, or null to autodetect. Re-run the installer after changing it: the power helper is written at install time |
| `gpus` | List of PCI addresses to show and control, in this order, or null: `gpu_pci` if set, else every AMD card with a power cap and every NVIDIA card. Re-run the installer after changing it |

Restart the page after editing: `systemctl --user restart engine-status`. A newly installed engine needs no editing or restart: **Find new engines** on the page adds it. An engine installed at several paths (an identical binary in a build folder, an install prefix and `/opt`) is listed once, as the installed copy; for llama.cpp the files beside `llama-server` must match too, because its backend libraries live there. An engine already listed in the config file keeps that entry's name and `version` in the New profile list. The models list is read from `model_dirs` as you use the page (refreshed at most every 2 minutes).

```bash
python3 ~/inference/launcher.py detect                  # read-only: prints proposed config, profiles and model moves as JSON
python3 ~/inference/launcher.py detect --consolidate    # moves stray model files into the model folders
python3 ~/inference/launcher.py detect --write          # creates the config and profile files that do not exist yet
python3 ~/inference/launcher.py detect --add-engines    # adds newly installed engines to an existing config (keeps a .bak)
```

Before installing, the same from the checkout: `scripts/install.sh --detect`.

- **Engine services first:** every system unit and every one of your user units that runs `llama-server`, `radiance` or Strata's `terminal/serve/server.py`, running or not, becomes a profile named after the unit, with the unit's command, environment (`Environment=` and `EnvironmentFile=`), working directory and port, wherever the model files are. The profile records the unit under `source`, and the output says whether it is running. A unit that starts its engine through a shell script or `sh -c`, or whose port cannot be read, is not turned into a profile (a `sh -c` one is listed under `skipped`; a script is not looked into). `ExecStartPre` and the unit's sandboxing or user settings are not carried over.
- **Secrets:** environment values that look like keys, tokens or passwords are left out, and only their names are mentioned. A unit that passes a secret on its command line, or sets an engine API key in its environment, gets no profile, because the copy would expose the secret or serve without the key. Use a key file (`--api-key-file`) and detect again.
- **What it runs:** only files named `llama-server`, `radiance` or `terminal/bin/strata`, under the search roots or named by such a service, owned by root or you and not world-writable, with `--version`. It also asks `systemctl` which units are running and enabled.
- **Model profiles:** only on a box with no engine services: one per model file in the model folders not already covered, with the newest compatible engine, its default settings, marked `generated`. They are untested: check the GPU device, context and slots. A Strata profile needs an existing Strata config that names the model.
- **Left out:** Strata helper files (`trunk*.gguf`, `*-PLE-*`) as models, and engine folders that look like saved copies (`bak`, `backup`, `old`, `orig` in the name).
- **Never overwritten:** an existing config or profile. No service is started, stopped, enabled or edited.
- **Consolidation:** `.gguf`, `.rad` and `.strata` files outside the model folders are moved into `<model folder>/<source folder name>/`, and a symlink stays at the old path. A file a running process has open (as far as your user can see), or whose destination exists, stays put. Hidden folders such as Hugging Face caches are not searched. Across filesystems the file is copied and compared before the original is replaced.

### Moving off the original services

A profile copied from a unit would run a second model beside that unit. While any such unit is running or enabled (it would start again at boot), `switch`, the page, MCP and `inference.service` itself refuse, and name the command to run. `switch` also refuses if something other than `inference.service` is listening on the profile's port. When the model may go offline:

```bash
sudo systemctl disable --now strata-qwen4.service     # every unit that has a profile; user units: systemctl --user
python3 ~/inference/launcher.py switch strata-qwen4
sudo systemctl enable inference                        # to start at boot
```

To go back: `sudo systemctl disable --now inference`, then `sudo systemctl enable --now` the original unit. The unit files are never changed. For a unit that should keep running beside `inference.service` (a small model on another GPU, say), delete its profile file from `~/inference-profiles/`.

## Profiles

A profile is a JSON file in `~/inference-profiles/` with the engine, working directory, environment, the exact command (`argv`), health check, port and notes. The active one is named in `~/inference-profiles/active`. From the page (or MCP) you can copy a profile, edit any setting listed in `catalog.py`, undo the last save (last 10 are kept), restart, and switch. Edits are validated before anything is written; a switch that fails rolls back to the previous profile. **New profile** makes one from an engine and a model that detection finds, with default settings. Any profile but the active one can be deleted; the file is moved to `~/inference-profiles/deleted/`. Free-form commands are never accepted, only profile names, those listed engines and models, and values for listed settings.

Adding an engine kind: write a profile for it (it must run in the foreground, handle SIGTERM and serve an OpenAI-style API on the profile's port), add a settings list for it in `catalog.py` if you want it editable, add the kind to `boxconfig.py`, and add an entry to `engines` in the config so its version shows on the page.

## MCP

Endpoint `http://<box>:8090/mcp` (POST, JSON-RPC over HTTP). Access is by bearer token, created on the box and shown once; only a hash is stored. Each token has one scope:

| Scope | Allows |
|---|---|
| `read` | Look only: status, engines, models, profiles and their settings |
| `control` | Read and write: everything `read` does, plus switching, creating, editing and deleting profiles, adding engines and setting power limits |

```bash
python3 ~/status-page/server.py --make-token NAME --scope read|control
python3 ~/status-page/server.py --list-tokens
python3 ~/status-page/server.py --revoke-token NAME
claude mcp add --transport http mybox https://<box>/mcp --header "Authorization: Bearer <token>"
```

To do both from the machine that runs Claude Code, without the token being displayed (replace `<box>` with the box's host name; you need SSH access to it):

```bash
T=$(ssh <box> 'python3 ~/status-page/server.py --make-token claude --scope control' | grep '^ms_') && claude mcp add --scope user --transport http <box> http://<box>:8090/mcp --header "Authorization: Bearer $T" >/dev/null && echo added; unset T
```

Run it in your own terminal, then check with `claude mcp list` and start a new session. Switching needs `control`; for an agent that should only look, use `--scope read`. The token name (`claude` here) must not already exist on the box. Claude Code keeps the token in plain text in `~/.claude.json`. Over plain `http` it also crosses the network unencrypted, so use this only on a network you trust, or put TLS in front (see [Security notes](#security-notes)) and use the `https` address.

A token's scope cannot be changed: revoke it and make a new one, then replace the client entry:

```bash
ssh <box> 'python3 ~/status-page/server.py --revoke-token claude' && claude mcp remove --scope user <box>
```

and run the command above again with the scope you want. Start a new session afterwards.

| Tool | Scope | What it does |
|---|---|---|
| `get_status` | read | Power, limit, temperatures, fan and memory of every GPU; what is serving, active profile, health, switch state |
| `list_engines`, `list_models`, `list_profiles` | read | Installed engines, model files, profiles with problems (e.g. missing files) |
| `get_profile` | read | One profile with every editable setting, its type, limits and current value |
| `add_engines` | control | Find newly installed engines and add them to the engine list |
| `list_profile_choices`, `create_profile` | read, control | Engines found on the box and the models each can run; make a profile from one of those pairs |
| `set_power_limit` | control | One GPU's power limit in watts, within that card's own range; `gpu` (PCI address) is required when there are several; kept across reboots |
| `switch_profile` | control | Make a profile active (the serving model goes offline for about a minute or two). `restart=true` applies edits to the active profile |
| `copy_profile`, `edit_profile`, `undo_profile_edit`, `delete_profile` | control | Manage profiles; any but the active one can be deleted (moved to `inference-profiles/deleted/`) |

Every control call is appended to `~/status-page/mcp-audit.log` with the token name, arguments and result.

## Deploying with an agent

[AGENTS.md](AGENTS.md) is the procedure for an AI agent that installs this on a box: what to find out first, the install and verification steps, the failure modes, and the points where it must stop and ask a human (sudo, passwords, tokens, anything that takes a serving model offline).

## Security notes

- The page and MCP endpoint can take your serving model offline and change the GPU power limit. Treat the login and tokens as credentials.
- The login is a username and password (scrypt-hashed, sessions last 12 hours, 5 failures lock an address for 5 minutes). The page is plain HTTP; for anything beyond a trusted LAN put TLS in front (the first deployment uses Tailscale Serve, which gives a Let's Encrypt certificate).
- An agent cannot run commands, set a power value outside the card's range, or change anything not in `catalog.py`. Host, port, API keys and TLS files are deliberately not editable.
- `auth.json`, `tokens.json` and the audit log are runtime files and are in `.gitignore`.

## Several GPUs

With two or more GPUs the page has two tabs. **Overview** has what is running, profiles, the four graphs (one line per GPU), engines, models and services. **Power & temperatures** has the power and temperature readings and a power control for each GPU. GPU busy % is only shown on a single-GPU box.

## Known limits

- GPUs: AMD (the `hwmon` interface) and NVIDIA (`nvidia-smi`). Other vendors are not shown. On real NVIDIA hardware (two RTX 3090s), installing, detection and switching to a profile copied from a Strata service have been run; AMD multi-GPU has only been tested against simulated hardware.
- Detection knows llama.cpp, Radiance and Strata only. It cannot write a new Strata engine config.
- Only one profile runs at a time, on port 8081. An engine may spread its model over several GPUs (set in the profile); running a separate model on each GPU is not supported.

## License

MIT, see [LICENSE](LICENSE).
