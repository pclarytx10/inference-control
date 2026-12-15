<!-- The operating log for one real box, kept as an example of a deployment: results, tests, what was removed. Names, addresses and the tailnet are placeholders. -->

> **Note:** this is the working log of the first deployment. File names such as `mini-status-server.py`, `mini-inference/` and the `mini-*.sh` scripts refer to the original working folder; in this repository they are `status-page/server.py`, `inference/` and `scripts/install.sh`. The cutover and cleanup scripts mentioned were one-off and are not included.

# First deployment: inference box setup

Per-server control for one inference box, and the first building block of a broader agent-managed infrastructure plan (see "Where this fits").

Written 2026-12-15, updated the same day after the cutover. One Radeon AI PRO R9700 (32 GB, PCI 0000:03:00.0, Gigabyte card installed 2026-12-13), SSH as `<user>@<box>.local`.

## Where this fits

This setup is one part of a broader orchestration plan: let agents manage the infrastructure, and automate the testing of models and engines across the servers, instead of doing it by hand over SSH.

| Layer | What it does | State |
|---|---|---|
| **Per-server control (this project)** | On each inference box: one service that runs whichever engine profile is active, a status page, GPU power control, and an MCP endpoint so an agent can read status, edit and switch profiles and set the power limit | Built on the box (this document) |
| **Fleet and pool management (second project)** | MCP capabilities added to a LiteLLM service, to manage the available servers and the pools that requests are routed to | Planned, separate project, not started here |
| **Automated testing** | Agents use the per-server tools to switch a box to a profile, run the benchmark, and record results (today the sweeps are run by hand with the `mini-*-sweep*.sh` scripts and `ctxbench`) | Building blocks exist (profiles, switching, power control, status); the automated runs do not |

What this means for how the box is built:
- **Everything an agent needs is a tool, not a shell.** Status, engines, models, profiles, power and switching are MCP tools with typed settings and limits; an agent never gets a command line (see "MCP server").
- **Profiles are the unit of testing.** A profile is a saved, validated launch config, so a test run can say exactly which engine, model and settings it measured, and a new variant is a copy plus a few edited settings.
- **Stable routing.** Every profile serves on port 8081, so LiteLLM's route to this box does not change when the model behind it does. Pool membership and routing belong to the LiteLLM side, not to this box.
- **Safe by default.** Switching takes the serving model offline, so tokens are scoped (`read` or `control`), every control call is logged, and a failed switch rolls back.
- **Other servers** are expected to use the same pattern (service, profiles, MCP endpoint); nothing here is specific to this one box except the profiles and paths.

This README covers only the per-server part. The LiteLLM MCP work will have its own project and documentation.

## What is running today

| Piece | Where | State |
|---|---|---|
| Inkling 2 Mini (Strata 0.2.24) | profile `inkling` of `inference.service`, port 8081 | **Production.** Replaced `strata@inkling` on 2026-12-15 |
| GPU power limit | system service `gpu-power-limit`, file `/etc/gpu-power-limit.conf` | 250 W (stock 300 W, range 210-300 W), re-applied at boot |
| Status page | user service `engine-status`, port 8090 | http://<box>.local:8090/ |
| Switching service | system service `inference` (enabled at boot) | The one service. Runs whichever profile is active |

LiteLLM sends `Inkling_2_Mini` to `<box-lan-ip>:8081`. Every profile below also serves on 8081, so that route never changes.

## Model storage (`/opt/models`)

All model files live under `/opt/models` (same disk as `/home`, 3.7 TB, plenty free). Nothing else should hold models.

| Folder | Holds | Used by |
|---|---|---|
| `gguf/` | `qwen3.8-27b/` (Q6_K, Q4_K_M), `qwen4-35b-a3b/` (Q4_K_M, mmproj) | llama.cpp profiles |
| `rad/` | `qwen3.8-27b-iq6r-v4.rad`, `qwen3.8-27b-iq5r-s-v4.rad`, `davetha/qwen4-35b-a3b-iq4r-v4.rad`, `qwen4-35b-a3b-iq8r-rtn/` | Radiance profiles |
| `strata/` | `inkling-2-mini/` (SQv2-20, SQ-15, Vision-v2, dflash2, tokenizer) and the Qwen 3.8 Flash-Next GGUFs (`IQ3_S/`, `unsloth-UD-IQ4_XS/`, mmproj) | Strata (Inkling profile) |
| `hf/` | Hugging Face access tokens only (mode 700); `HF_HOME` for `~/qwen4-dl.sh` | not used by profiles; downloads go straight into `gguf/` or `rad/` with `--local-dir` |

- `~/Strata-data/models` is a symlink to `/opt/models/strata`, so the older `Strata-0224/terminal/strata-*.json` files keep working. The `inkling` profile uses its own copy of the Strata config (`~/inference-profiles/strata/inkling.json`) with the `/opt/models/strata/...` paths; `strata-inkling.json` itself is unchanged.
- Still outside `/opt/models`: `~/Strata-data/packs` (tokenizer packs, 2.9 GB, read by the Inkling config) and `~/Strata-data/mtp` (draft-model files, 6.5 GB).
- Where the code looks: the model-file lists are `MODEL_DIRS` in `~/inference/launcher.py` (what the editor will accept for a model setting) and in `~/status-page/server.py` (what the Models table shows). The editor refuses any model path that is not a file found in those folders. To add a folder, add it to both lists and restart the page.
- A new model: put the file in the folder for its engine, then pick it in a profile's Edit dialog (or `edit_profile` over MCP).
- Removed 2026-12-15: the Hugging Face download cache `hf/hub` and `hf/xet` (103 GB: the old vLLM-era models barrydeen Qwen3.8-27B-AWQ-4bit, cyankiwi AWQ-INT4, amd Quark MXFP4, Avesed Qwen3.6-35B INT4, Qwen2.5-7B-Instruct and empty download stubs) and `/opt/models/.vllm_cache`; the tokens in `hf/` were kept. Also the MXFP4 models (`/opt/models/mxfp4`, 21 GB: Qwen3.8-27B-MXFP4-mtpfp8 and DFlash2-FP8).

## MCP server (for agents)

An agent can manage the box through MCP: read status, set the power limit, edit and copy profiles, and switch the active profile. It is built into the status page server (`~/status-page/server.py`, no extra process), so it uses the same code and the same validation as the page.

- **Endpoint:** `https://<box>.<tailnet>.ts.net/mcp` (tailnet only, Let's Encrypt certificate via Tailscale) or `http://<box>.local:8090/mcp` on the LAN. Streamable HTTP, JSON responses, `POST` only (a `GET` returns 405).
- **Add it to Claude Code:** `claude mcp add --transport http mybox https://<box>.<tailnet>.ts.net/mcp --header "Authorization: Bearer <token>"`. Any MCP client that can send an `Authorization: Bearer` header works.
- **Tokens** (created on the box, shown once, only a SHA-256 hash is stored in `~/status-page/tokens.json`, mode 600):
  - create: `python3 ~/status-page/server.py --make-token NAME --scope read|control`
  - list: `--list-tokens`; remove: `--revoke-token NAME`. Revoking takes effect at once.
  - Ten bad tokens from one address lock it out for 5 minutes. Existing token: `claude` (control), created 2026-12-15. It was printed in a terminal tab, so revoke and recreate it if that terminal is shared.
- **Tools:**

| Tool | Scope | What it does |
|---|---|---|
| `get_status` | read | GPU power, power limit, temperatures, fan, memory, what is serving on which port, active profile, health, switch state |
| `list_engines` | read | Installed engines and versions |
| `list_models` | read | Model files on disk (the `/opt/models` folders above) |
| `list_profiles` | read | All profiles with engine, model, port, active flag, problems (missing files) |
| `get_profile` | read | One profile with every editable setting: type, limits or allowed values, current value |
| `set_power_limit` | control | GPU power limit in watts, 210-300 (the card's own range); saved across reboots |
| `switch_profile` | control | Make a profile active. Stops the model that is serving now and starts the new one (about 1-2 min offline; rolls back to the previous profile if the new one fails). `restart=true` restarts the active profile to apply saved edits |
| `copy_profile` | control | Copy a profile and its own config file under a new name |
| `edit_profile` | control | Change settings by key (null removes one, so the engine default applies). All values are validated first; a backup is kept; does not affect what is running |
| `undo_profile_edit` | control | Restore the version before the last edit (last 10 kept) |
| `delete_profile` | control | Delete a copied profile (not built-ins, not the active one) |

- **Safety limits:** an agent cannot run commands, cannot set a power value outside the card's range, and cannot change anything not listed in `~/inference/catalog.py` (no host/port, API keys or TLS files). Model paths must be existing files in the model folders. `read` tokens get the read tools only.
- **Audit log:** every control call is appended to `~/status-page/mcp-audit.log` with time, token name, tool, arguments and result.
- **To change what agents may do:** edit the `TOOLS` table in `status-page/server.py` (local copy `mini-status-server.py`) and restart the page.
- Switching affects production Inkling: `switch_profile` to anything else takes it offline until it is switched back.

## Status page (http://<box>.local:8090/)

Shows what is running, GPU power/temperatures/fan, installed engines and versions, model files on disk, service states, a power-limit slider and the profiles table. Refreshes every 5 s; JSON at `/api/status`.

- Code: `~/status-page/server.py` (local copy `mini-status-server.py`). Python standard library only, runs as the user, no root.
- **Login.** Username and password (set with `python3 ~/status-page/server.py --set-password`, stored hashed in `~/status-page/auth.json`). Sessions last 12 h; 5 wrong attempts lock an address out for 5 min. HTTPS with a real Let's Encrypt certificate comes from Tailscale: https://<box>.<tailnet>.ts.net/ (tailnet only; set up with `sudo tailscale serve --bg --https=443 http://127.0.0.1:8090`). Plain `http://<box>.local:8090` still works too, so the password crosses the LAN unencrypted there; use the https address when you can.
- Skips `/opt/models/hf` on purpose (it holds access tokens).
- Engine, model-folder and service lists are written in the script; a new engine needs a line added.
- Restart: `systemctl --user restart engine-status`.

### Power limit
The slider calls `/usr/local/sbin/gpu-power-set` through a sudoers rule (`/etc/sudoers.d/gpu-power-set`) that allows only that script with a 3-digit number. The script accepts only the card's own min..max, applies it immediately, and saves it to `/etc/gpu-power-limit.conf`; `gpu-power-limit.service` re-applies it at boot and puts the default back when stopped. Changes are logged: `journalctl -t gpu-power-set`.

Measured on Inkling (1 slot, 16K/32K/64K prompts): 250 W costs about 2% prefill and under 0.5% generation versus 300 W, and takes about 12 C off peak junction (104 to 92 C) with the fan about 25% slower. 225 W: about 5-6% less prefill, 1-2% less generation, junction peak 87 C, fan about 37% slower than stock. Raw results are in `results/`.

## Switching service (`inference.service`)

One service, `inference.service`, starts whichever engine the active profile names.

- Profiles: `~/inference-profiles/NAME.json` (engine, model, port, health path, working folder, environment, command, files that must exist, notes). Radiance configs live in `~/inference-profiles/radiance/`.
- Active profile: the name in `~/inference-profiles/active`.
- Launcher: `~/inference/launcher.py` (local copy `mini-inference/launcher.py`).
  - `launcher.py check [NAME]` validates profiles and prints the command each would run; starts nothing.
  - `launcher.py list` prints profiles, active one, service/health state as JSON.
  - `launcher.py switch NAME` makes NAME active, restarts `inference.service`, waits until healthy, and goes back to the previous profile if it fails.
- Unit: `/etc/systemd/system/inference.service` (runs as <user>, `LimitMEMLOCK=infinity`, stops after 3 failed starts in 15 min). It `Conflicts=` and is ordered after `strata@inkling` and `vllm`, so starting it stops Inkling first and the GPU is never shared.
- Permission: `/etc/sudoers.d/inference` lets <user> start, stop or restart only `inference.service`.
- Callers (the page, the command line) pass only a profile **name**. The command always comes from the saved profile, never from a request.
- Switching works from the page and over MCP (the old services are gone).

### Profiles

| Profile | Engine | Model / settings |
|---|---|---|
| `inkling` | Strata 0.2.24 | Same command and config file as `strata@inkling` (8 slots, 131072 context, fast kernels) |
| `qwen38-27b-llama` | llama.cpp 1.1.1 build 12987, Vulkan | Qwen3.8-27B UD-Q6_K, 4 slots, 266240 shared KV, q8_0 KV, MTP draft 2 |
| `qwen38-27b-radiance` | Radiance 2.9.0 | Qwen3.8-27B IQ6R-V4, 4 slots, 131072 context, i8 KV |
| `qwen4-llama` | llama.cpp 1.1.1 build 12987, Vulkan | Qwen4-35B-A3B Q4_K_M, 1 slot, 131072 context, MTP draft 3 (Vulkan decoded faster than HIP: 98 vs 84 tok/s at 16K) |
| `qwen4-radiance` | Radiance 2.8.0 | Qwen4-35B-A3B IQ4R-V4, 8 slots x 128K, MTP 2 (IQ8R needs host-RAM expert offload, so IQ4R is the one-card profile) |

### Copying and editing profiles
- On the page every profile has **Copy** and **Edit**; copies also get **Delete**. The active profile's button is **Restart** (applies saved edits).
- **Edit shows every setting the engine supports** (llama.cpp 39, Radiance 36, Strata 15), grouped, each with a tick box: ticked = written into the profile, unticked = left out so the engine uses its default. Types and limits come from `~/inference/catalog.py`, checked against each engine's own `--help`. Not editable on purpose: host and port (LiteLLM and health checks need 8081), API keys, TLS files.
- Editing a built-in profile works. Inkling's first edit copies production's `strata-inkling.json` into `~/inference-profiles/strata/inkling.json`, so the file `strata@inkling` uses is never changed (verified by checksum).
- Every save keeps a backup (last 10 in `~/inference-profiles/.backup/NAME/`); **Undo last save** in the dialog restores it (`launcher.py revert NAME`).
- Saving never touches what is running. Press **Restart** on the active profile to apply. If a restarted profile fails to start there is no earlier profile to fall back to: undo the save and restart again.
- New profile `qwen38-27b-llama-2slot`: the earlier llama.cpp service's settings (2 slots, 262144 context, no shared KV).
- A bad profile is safe to try: `switch` rolls back to the previous profile if the new one never becomes healthy.

### Adding a new engine
1. Install or build it somewhere under your home folder, and add one line for it to the `ENGINES` list in `~/status-page/server.py` (name, folder, how to read its version) so it shows on the page. Restart: `systemctl --user restart engine-status`.
2. Create `~/inference-profiles/NAME.json` by copying a built-in one and changing: `engine`, `model`, `argv` (the full command; give it the port and `0.0.0.0` as host), `env`, `cwd`, `port`, `health` (a URL path that returns 200 only when it can serve), `files` (anything that must exist), `ready_timeout_s`. Add `params` for any settings you want editable.
3. The engine must run in the foreground, answer SIGTERM, and serve OpenAI-style requests on the profile's port (8081 keeps LiteLLM working). Set `"strict_port": true` if it fails to bind right after another server used the port (Radiance does).
4. `python3 ~/inference/launcher.py check NAME`, then Switch to it from the page.

### Live test (2026-12-15)
`inference-livetest.sh` starts each profile through the service, waits for health, asks one short question, stops it, and brings `strata@inkling` back at the end. Output: `~/inference-test-20261215/test.log`.

First run: `qwen38-27b-llama` and `qwen4-llama` started and answered correctly (391); `inkling` and both Radiance profiles failed to start because port 8081 was still held by the previous server (Strata still shutting down; Radiance cannot bind while old connections linger). The launcher now waits for the port, and the unit is ordered after `strata@inkling`.

Second run (09:29-09:33): **all five profiles started through `inference.service`, passed their health check and answered correctly.** Time to healthy: inkling 6 s, qwen38-27b-llama 6 s, qwen38-27b-radiance 58 s, qwen4-llama 58 s, qwen4-radiance 66 s. Only a one-question check, not a benchmark.

## MCP switch test (2026-12-15)
Over MCP with a temporary token: inkling -> qwen4-llama -> inkling worked (about 11 s each way, both answered 17*23 correctly), an unknown profile name was refused. The test found a bug: systemd's start limit (3 starts per 15 min) blocked the fourth start, so `inference.service` ended in `failed` and Inkling was down until `mini-fix-start-limit.sh` cleared it. Fix: the launcher now runs `sudo systemctl reset-failed inference.service` before each deliberate start (allowed in `/etc/sudoers.d/inference`); crash-loop protection for real failures is unchanged. Re-test: four more switches (qwen4-llama, inkling, qwen4-llama, inkling) plus a `restart=true` all succeeded. If the service ever shows `failed` with "start-limit-hit": `sudo systemctl reset-failed inference && sudo systemctl start inference`.

## Not finished

1. **Cutover: done 2026-12-15** (`mini-cutover.sh`, log `~/inference-cutover-20261215.log`). Benchmark on the new service matched the old one within about 1% (16K/32K/64K: decode 91.5/85.7/76.8 tok/s, first token 2.74/5.81/13.23 s at 250 W; `results/inklingsvc-rep*`). `strata@inkling` and `vllm.service` were removed with `mini-remove-old-services.sh`; copies of the unit files are in `~/old-services-20261215`.
2. **Profiles other than `inkling`** have had only a one-question test; no benchmark yet on the newer llama.cpp build with the 27B settings. 
3. The page is plain HTTP on the LAN; use the Tailscale https address for encrypted access.

## Removed on 2026-12-15
Radiance 2.5.0 (`~/radiance`), llama.cpp 0.2.0 (`/opt/llamacpp`), `llamacpp.service`, and the scripts that used them (`q27-sweep.sh`, `q27-sweep1.sh`, `q27-sweep-gb.sh`, `radiance-smoke.sh`). Kept: Strata 0.2.24 and 0.2.23, Radiance 2.8.0 and 2.9.0, llama.cpp build 12987 (`~/llama.cpp-qwen4`). `ctxbench.py` now records the llama.cpp commit from the binary that is serving (the previous copy is `~/ctxbench/ctxbench.py.bak-20261215`).

## Undo
- Power limit back to 300 W: `echo 300 | sudo tee /etc/gpu-power-limit.conf`, then `sudo /usr/local/sbin/gpu-power-set 300`. To stop managing it entirely: `sudo systemctl disable --now gpu-power-limit` and delete the unit.
- Status page: `systemctl --user disable --now engine-status`.
- Cutover back to the old arrangement: put `~/old-services-20261215/strata@.service` back in `/etc/systemd/system/`, `sudo systemctl disable --now inference`, `sudo systemctl enable --now strata@inkling`.

## Files
On the box: `~/status-page/server.py`, `~/inference/launcher.py`, `~/inference-profiles/`, `~/inference-livetest.sh`, `~/install-inference.sh`, `~/gpu-power-set`, `~/install-gpu-power-control.sh`, `~/gpu-power-limit.service`. Also on the box: `~/mini-cutover.sh`, `~/mini-remove-old-services.sh` (both already run), `~/status-page/tokens.json`, `~/status-page/mcp-audit.log`, `~/inference/catalog.py`.
In this folder: `mini-status-server.py`, `mini-inference/` (launcher, profiles, unit, installer, live test), `mini-engine-status.service`, the `mini-inkling-*.sh` / `mini-q27-*.sh` benchmark scripts, and `results/`. Also `mini-cutover.sh`, `mini-remove-old-services.sh`, `mini-fix-start-limit.sh`, `mini-inference/catalog.py`.
