# Agent instructions: deploying inference-control on a box

Read this before touching a machine. It is a procedure with stops, not a script to run top to bottom. [README.md](README.md) explains what the project is; this file says how an agent installs and verifies it on a new box, and where it must hand back to a human.

## Ground rules

1. **Plan, then ask before each privileged step.** Default mode. Say what you are about to do, run only read-only commands until the human agrees, and ask again before every step marked **[ASK]** below. A *hands-off mode* exists only if the human says so in words ("hands-off", "do it all without asking") for this box; even then the **[NEVER]** items stay human-only.
2. **[NEVER] type or choose passwords, or print tokens into the chat.** The human types the page password (`--set-password` is interactive). Create tokens only on request; either the human runs the command in section 5 that adds it to their client without displaying it, or they copy it from their own terminal. Do not read it back. If a token appears in output you can see, say so and recommend rotating it.
3. **[NEVER] stop or restart a model that is serving traffic without an explicit yes for that action.** "Install it" is not a yes to take the GPU away from a running service.
4. **[NEVER] put a free-form command behind the page or MCP.** Settings come only from `inference/catalog.py`. Do not add a "custom args" box, a shell tool, or a way to write arbitrary paths. New settings go in the catalog with a type and limits.
5. **[NEVER] commit or print** `auth.json`, `tokens.json`, `mcp-audit.log`, Hugging Face or other API tokens, or the box's private addresses and names, into this repository or an issue.
6. Do not edit a service's own production config in place. Copy it into `~/inference-profiles/` (the launcher does this on the first edit) and change the copy.
7. Anything that needs `sudo` cannot be done by you: the human types the password. Give them the exact one-line command and wait. Do not try to work around a refused permission.

## 1. Interview (read-only, change nothing)

Collect these facts, run only inspection commands, and report them to the human before any change:

| Question | How to find out |
|---|---|
| OS, systemd, Python 3 | `uname -a`, `systemctl --version`, `python3 --version` |
| GPU vendor/model, PCI address | `lspci`, `ls /sys/bus/pci/devices/*/vendor` (`0x1002` = AMD, `0x10de` = NVIDIA). There may be several |
| Power control available? | AMD: `ls /sys/bus/pci/devices/<addr>/hwmon/hwmon*/power1_cap` exists. NVIDIA: `nvidia-smi --query-gpu=pci.bus_id,power.min_limit,power.max_limit --format=csv` shows numbers. **If not, power control is unavailable: skip the power parts and say so** |
| What uses the GPU now | `systemctl list-units --type=service --state=running`, `ps -eo args | grep -iE "llama|radiance|strata|vllm"`, `nvidia-smi`/`rocm-smi` |
| Is anything serving on 8081 | `ss -ltnp \| grep 8081` |
| Engines installed, paths, versions | look for each engine's binary and run its `--version` |
| Model files | where they are; this project expects them under `/opt/models/{gguf,rad,strata}` |
| Which user runs services | the human's login user is normal |
| How the router reaches the box | host/port the router (e.g. LiteLLM) uses; profiles all serve on one port (8081) so this stays stable |
| Existing sudoers or services that will conflict | `ls /etc/sudoers.d /etc/systemd/system` |

If the box already runs a production model, **stop and ask** how it should be handled: keep it as the first profile, or replace it. Do not choose. `detect` (section 3) makes a profile from each engine service, so keeping it needs no hand-written profile.

## 2. Install [ASK]

```bash
git clone <repo-url> ~/inference-control && cd ~/inference-control
# human runs, because it needs sudo:
sudo scripts/install.sh            # no --enable yet
```

`install.sh` detects every GPU, installs for the invoking user, writes the units, the power helper and two narrow sudoers rules, installs no profiles, and starts nothing. Use `--user NAME` if the user is wrong, and `--gpu-pci ADDR` (one card) or `gpus` in the config (several) if the cards are wrong. `python3 inference/gpus.py list` shows what would be picked. After an update, restart the page: `systemctl --user restart engine-status`. Re-running is safe: it never overwrites profiles, the login, tokens or a running model.

After it finishes, verify (read-only):

```bash
ls -l /usr/local/sbin/gpu-power-set /etc/systemd/system/inference.service /etc/sudoers.d/inference /etc/sudoers.d/gpu-power-set
systemctl cat inference.service | grep -E "^(User|ExecStart)"      # correct user and path, no @...@ left
sudo -n -l | grep -E "inference|gpu-power-set"                      # as the user: the two rules are visible
```

## 3. Config and profiles for this box

Do not edit the source to adapt a box. Start with detection, which changes nothing:

```bash
python3 ~/inference/launcher.py detect > /tmp/detect.json
```

Show the human the engines, the proposed profiles (for each, its source unit and whether that unit is running), what was skipped and why, and every entry in `moves`. Profiles copied from the box's services are the ones to prefer; compare each `argv` with `systemctl cat <unit>`. Model files do not have to be moved for them.

- **[ASK] Consolidate models** (`detect --consolidate`): moves the listed files into the model folders and leaves a symlink at each old path. List the files and sizes and get a yes. Do not move a file the human wants left alone; if there is one, move the others by hand.
- **[NEVER] disable or edit an engine service on your own.** `switch` and `inference.service` refuse while a unit that has a profile is running or enabled; disabling it takes that model offline and needs `sudo`, so it is the human's step (section 4).
- **[ASK] Write** (`detect --write`): creates the config (`~/.config/inference-control/config.json`) and every proposed profile that passes its checks. To keep only some, write just the config and the wanted profiles from the JSON. Existing files are never overwritten.

Generated profiles are untested: those made from model files carry engine defaults only, except that llama.cpp profiles always get `--metrics` (the owner wants metrics on everywhere; keep it when writing llama profiles by hand). The installer copies no profiles; `inference/profiles/` in the repo holds the author's, for reference only. A box installed by an earlier version may still have those copies and `active` set to `inkling`: any that `launcher.py check` fails there can be deleted with the human's agreement (Delete on the page). `~/inference-profiles/active` must name one that passes `launcher.py check` before `inference.service` is enabled. To write or adjust a profile by hand:

- Required fields: `title`, `engine`, `model`, `port` (use 8081), `health`, `ready_timeout_s`, `cwd`, `env`, `argv` (the exact command, with `--host 0.0.0.0 --port 8081` or the engine's equivalent), `kind` (`llama`, `radiance` or `strata`, so the editor knows which settings exist), `notes`. See the examples in `inference/profiles/` for the remaining optional fields (`files`, `strict_port`).
- The engine must run in the foreground, exit on SIGTERM, and serve an OpenAI-style API on the profile's port.
- Use `$HOME` in paths. Model paths must be files under the model folders in `model_dirs` in the config.
- Radiance: set `"strict_port": true` and put the config in `~/inference-profiles/radiance/NAME.yaml`. It cannot bind a port that a stopped server's sockets still hold, and the launcher waits for the port to free up.
- A new engine kind: add a settings list to `inference/catalog.py` (types and limits, checked against the engine's own `--help`), add it to `KINDS` there and in `inference/boxconfig.py`, and add an entry to `engines` in the config so its version shows.

Then validate. This starts nothing:

```bash
python3 ~/inference/launcher.py check        # every profile must print OK, with the resolved command
python3 ~/inference/launcher.py list | python3 -m json.tool | head -40
```

Fix every `FAIL` (missing program, missing folder, missing model file) before continuing.

`detect` makes profiles from model files only on a box with no engine services. More profiles come from **New profile** on the page (or MCP `list_profile_choices`, `create_profile`). An engine installed later is added with **Find new engines** or `launcher.py detect --add-engines` (**[ASK]**: it writes the config, keeping a `.bak`). Deleting a profile moves it to `~/inference-profiles/deleted/`.

## 4. Turn it on [ASK, and ask separately for each]

1. **Page:** `systemctl --user enable --now engine-status` (as the user), or `sudo scripts/install.sh --enable`. Needs a login first: the human runs `python3 ~/status-page/server.py --set-password`. Until a password exists the page refuses everything (503); that is correct. To start at boot it must be enabled, not only started, and the user needs lingering (`loginctl show-user <user> -p Linger`; if `no`, the human runs `sudo loginctl enable-linger <user>`).
2. **Power limit service** (if power control exists): `sudo systemctl enable --now gpu-power-limit`. It applies `/etc/gpu-power-limit.d/<pci>` (watts, one file per card; the installer fills in each card's current limit) at boot. Check each value is inside that card's own range and ask the human what they want; do not pick a number. On NVIDIA it also turns on persistence mode.
3. **Inference service:** this stops whatever else uses the GPU. State exactly what will stop and for how long, and get a yes. The human runs `sudo systemctl disable --now <unit>` for every engine unit that has a profile, then you `launcher.py switch NAME`, then the human runs `sudo systemctl enable inference`. Note which units were enabled and running before, for Undo.

## 5. Verify

Do all of these and report each result:

- `systemctl is-active inference` and `systemctl is-enabled inference`; `systemctl --user is-active engine-status` and `systemctl --user is-enabled engine-status`.
- The model answers: `curl -s localhost:8081/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"<id from /v1/models>","messages":[{"role":"user","content":"What is 17*23? Number only."}],"max_tokens":400}'` returns 391. Use a generous `max_tokens`: reasoning models spend tokens thinking first.
- Page: `/login` gives 200; `/api/status` and `/mcp` without credentials give 401.
- Power, for every card: the current limit (`cat .../power1_cap`, or `nvidia-smi --query-gpu=pci.bus_id,power.limit --format=csv`) equals the saved one.
- MCP: with a token the human created, `tools/list` and `get_status` work, and a `read` token is refused the control tools. **[ASK]** which scope they want: `read` looks only; `control` reads and writes (switch, profiles, engines, power). Switching needs `control`. To connect Claude Code without the token being displayed, the human runs this in their own terminal on the client machine:
  ```bash
  T=$(ssh <box> 'python3 ~/status-page/server.py --make-token claude --scope control' | grep '^ms_') && claude mcp add --scope user --transport http <box> http://<box>:8090/mcp --header "Authorization: Bearer $T" >/dev/null && echo added; unset T
  ```
  Then verify with `claude mcp list` (not `claude mcp get`, which prints the header) and `--list-tokens` on the box. A scope cannot be changed: revoke the token (`--revoke-token claude`), `claude mcp remove --scope user <box>`, and run the command again. New tools appear in a new session. Over plain HTTP the token crosses the network unencrypted (section 6).
- Profile switch round trip **[ASK]**: switch to another profile and back, confirming health each time. This takes the model offline for about a minute or two.
- Reboot test **[ASK]**: the one that really proves boot order (power limit applied before the engine starts, port free, service enabled).

## 6. HTTPS and remote access [ASK]

The page is plain HTTP. For anything beyond a trusted LAN, put TLS in front. With Tailscale and HTTPS enabled on the tailnet: `sudo tailscale serve --bg --https=443 http://127.0.0.1:8090`, which gives a Let's Encrypt certificate for the machine's `*.ts.net` name. Do not open port 8090 to the internet. Confirm with the human before changing exposure.

## Known failure modes (read these before debugging)

- **Service stuck `failed`, "start-limit-hit".** systemd allows 3 starts per 15 minutes. The launcher clears the counter before every deliberate switch (that is what the `reset-failed` sudoers rule is for). If you see it: `sudo systemctl reset-failed inference && sudo systemctl start inference`.
- **`engine-status` restarts with "Address already in use".** Another `server.py` (for example one started by hand while testing) holds port 8090. Find it with `ss -ltnp | grep 8090` and ask before stopping it.
- **"port already in use" right after a stop.** Strata and Radiance can fail to bind while the previous server's sockets linger (TIME_WAIT). The launcher waits for the port; a crash loop for about a minute after a switch is this.
- **Background wait "finishes" while a sudo prompt is still waiting.** A timeout is not success. Re-check the real state before reporting.
- **Output cut off or empty answers.** Reasoning models spend the token budget thinking; raise `max_tokens` before calling the model broken.
- **A token printed in a terminal is in that terminal's scrollback.** Treat it as exposed if the terminal is shared or recorded; revoke with `--revoke-token NAME` and make a new one.
- **Power helper rejects a value.** It accepts only whole numbers inside the card's own range and writes `/etc/gpu-power-limit.d/<pci>` on success.

Logs: `journalctl -u inference -n 50`, `~/inference-profiles/switch.log` (switch history), `~/status-page/mcp-audit.log` (every control call: time, token name, tool, arguments, result), `journalctl -t gpu-power-set`.

## Undo

- Stop the page: `systemctl --user disable --now engine-status`.
- Stop managing power (restores each card's default limit): `sudo systemctl disable --now gpu-power-limit`.
- Stop the inference service: `sudo systemctl disable --now inference`, then restore whatever it replaced from the notes you kept in step 1.
- Remove the helper and rules: `/usr/local/sbin/gpu-power-set`, `/etc/sudoers.d/gpu-power-set`, `/etc/sudoers.d/inference`, `/etc/systemd/system/inference.service`, `/etc/systemd/system/gpu-power-limit.service`, `/etc/gpu-power-limit.d/`.

## Report when done

Hand back: what the box is (OS, GPU, engines), what you installed and enabled, which profile is active, the verification results (each line from section 5, pass or fail), anything you skipped and why, and anything that needs the human next (password, token, reboot test, TLS). Do not claim a check passed that you did not run.
