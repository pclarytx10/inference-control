# inference-control

Per-server control for a GPU inference box: one service that runs whichever engine **profile** is active, a web page to see and change what is running, GPU power-limit control, and an **MCP endpoint** so an agent can do the same with typed, validated tools instead of a shell.

Status: built and in daily use on one box (a single AMD Radeon AI PRO R9700 serving Inkling, Qwen 3.8 27B and Qwen 4 through Strata, llama.cpp and Radiance). It is a personal infrastructure project published as-is; the engine list, model folders and example profiles are the author's and have to be adapted to each machine. The installer does not generate them: an AI agent following [AGENTS.md](AGENTS.md) does that adaptation by inspecting the box, writing the profiles, and editing the engine and model-folder lists (which are in the source), asking a human before anything privileged. Without an agent, edit them by hand.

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
| `inference/launcher.py` | The profile engine: `list`, `check`, `copy`, `set`, `revert`, `delete`, `switch`, `run`. Runs engines from saved profiles; validates every edit |
| `inference/catalog.py` | The whitelist of settings each engine kind lets a profile change, with types and limits (llama.cpp 39, Radiance 36, Strata 15). Checked against each engine's own `--help` |
| `inference/profiles/` | Example profiles (Strata, llama.cpp, Radiance). These are the author's; replace them with yours |
| `inference/inference.service` | The one systemd unit that runs the active profile |
| `gpu-power/` | Root helper and boot unit for the GPU power limit (AMD, via the `power1_cap` hwmon file) |
| `scripts/install.sh` | Installer |
| `AGENTS.md` | Procedure and hard stops for an AI agent that deploys or operates this on a box (`CLAUDE.md` points to it) |
| `docs/first-deployment.md` | The operating log of the first deployment: benchmark results, tests, what was removed |

## Install

Installing with an AI agent? Give it [AGENTS.md](AGENTS.md); it covers the interview, install order, verification and where it must stop and ask you.

Needs Linux with systemd, Python 3, and an AMD GPU if you want the power control. Run on the box, from the repo root:

```bash
sudo scripts/install.sh --enable          # or without --enable to install only
python3 ~/status-page/server.py --set-password
```

The installer copies files to the invoking user's home, installs the units, a root helper for the power limit, and two narrow sudoers rules (set power in whole watts inside the card's own range; start/stop/restart/reset-failed of `inference.service`). It never overwrites existing profiles and does not enable `inference.service`: edit `~/inference-profiles/*.json` for your engines and models first, run `python3 ~/inference/launcher.py check`, then `sudo systemctl enable --now inference`.

To update a box later: `git pull`, then `sudo scripts/install.sh` again, then `systemctl --user restart engine-status` to load the new page code. The installer rewrites code, units and sudoers rules from the repo but leaves your profiles, login, tokens and the running model alone; `inference.service` keeps running until you restart or switch it.

Engine locations and model folders are listed near the top of `status-page/server.py` (`ENGINES`, `MODEL_DIRS`) and in `inference/launcher.py` (`MODEL_DIRS`). Model files are expected under `/opt/models`.

## Profiles

A profile is a JSON file in `~/inference-profiles/` with the engine, working directory, environment, the exact command (`argv`), health check, port and notes. The active one is named in `~/inference-profiles/active`. From the page (or MCP) you can copy a profile, edit any setting listed in `catalog.py`, undo the last save (last 10 are kept), restart, and switch. Edits are validated before anything is written; a switch that fails rolls back to the previous profile. Free-form commands are never accepted, only profile names and values for listed settings.

Adding an engine: write a profile for it (it must run in the foreground, handle SIGTERM and serve an OpenAI-style API on the profile's port), add a settings list for it in `catalog.py` if you want it editable, and add a line to `ENGINES` so its version shows on the page.

## MCP

Endpoint `http://<box>:8090/mcp` (POST, JSON-RPC over HTTP). Access is by bearer token, created on the box and shown once; only a hash is stored.

```bash
python3 ~/status-page/server.py --make-token NAME --scope read|control
python3 ~/status-page/server.py --list-tokens
python3 ~/status-page/server.py --revoke-token NAME
claude mcp add --transport http mybox https://<box>/mcp --header "Authorization: Bearer <token>"
```

| Tool | Scope | What it does |
|---|---|---|
| `get_status` | read | GPU power, limit, temperatures, fan, memory, what is serving, active profile, health, switch state |
| `list_engines`, `list_models`, `list_profiles` | read | Installed engines, model files, profiles with problems (e.g. missing files) |
| `get_profile` | read | One profile with every editable setting, its type, limits and current value |
| `set_power_limit` | control | GPU power limit in watts, within the card's own range; kept across reboots |
| `switch_profile` | control | Make a profile active (the serving model goes offline for about a minute or two). `restart=true` applies edits to the active profile |
| `copy_profile`, `edit_profile`, `undo_profile_edit`, `delete_profile` | control | Manage profiles; built-ins and the active profile cannot be deleted |

Every control call is appended to `~/status-page/mcp-audit.log` with the token name, arguments and result.

## Deploying with an agent

[AGENTS.md](AGENTS.md) is the procedure for an AI agent that installs this on a box: what to find out first, the install and verification steps, the failure modes, and the points where it must stop and ask a human (sudo, passwords, tokens, anything that takes a serving model offline).

## Security notes

- The page and MCP endpoint can take your serving model offline and change the GPU power limit. Treat the login and tokens as credentials.
- The login is a username and password (scrypt-hashed, sessions last 12 hours, 5 failures lock an address for 5 minutes). The page is plain HTTP; for anything beyond a trusted LAN put TLS in front (the first deployment uses Tailscale Serve, which gives a Let's Encrypt certificate).
- An agent cannot run commands, set a power value outside the card's range, or change anything not in `catalog.py`. Host, port, API keys and TLS files are deliberately not editable.
- `auth.json`, `tokens.json` and the audit log are runtime files and are in `.gitignore`.

## Known limits

- Power control reads and writes the AMD `hwmon` interface; other GPUs need a different helper.
- The engine list (`ENGINES`) and model folders (`MODEL_DIRS`) are lists in the source, not a config file, so adapting a box means editing code; the example profiles are specific to the first deployment. Nothing detects engines automatically yet ([issue #1](https://github.com/pclarytx10/inference-control/issues/1) tracks a config file plus detection for an agent to fill in).
- Only one profile runs at a time, on one GPU, on port 8081.

## License

MIT, see [LICENSE](LICENSE).
