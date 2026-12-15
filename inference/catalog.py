"""Settings each engine kind lets a profile edit. This is the whitelist: the page can only set what is listed here, each value checked
against its type and limits. (Not listed on purpose: host/port - fixed at 8081 for LiteLLM; API keys, TLS files and other secrets or paths.)
where: {"flags": [..]}   llama.cpp command-line flag(s); first is used when adding it; flags with no value are booleans
       {"yaml": [section, key]}  a Radiance YAML key; section "models" means the single model block
       {"json": key} / {"json_env": NAME} / {"arg": flag}  Strata: a key in its JSON file, an environment variable inside it, an engine argument inside it."""

def I(key, label, lo, hi, where, group, help=""): return dict(key=key, label=label, type="int", min=lo, max=hi, where=where, group=group, help=help)
def F(key, label, lo, hi, where, group, help=""): return dict(key=key, label=label, type="float", min=lo, max=hi, where=where, group=group, help=help)
def B(key, label, where, group, help=""): return dict(key=key, label=label, type="bool", where=where, group=group, help=help)
def E(key, label, values, where, group, help=""): return dict(key=key, label=label, type="enum", values=values, where=where, group=group, help=help)
def T(key, label, where, group, help="", pattern=r"^[A-Za-z0-9_.,:=*+\-/^()\[\]| ]{1,200}$"): return dict(key=key, label=label, type="text", pattern=pattern, where=where, group=group, help=help)
def M(key, label, ext, where, group, help=""): return dict(key=key, label=label, type="model", ext=ext, where=where, group=group, help=help)
DUR = r"^\d{1,6}(ms|s|m|h)?$"
KV = ["f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"]
L = lambda *f: {"flags": list(f)}
Y = lambda sec, key: {"yaml": [sec, key]}

LLAMA = [
 M("model", "Model file", ".gguf", L("-m", "--model"), "Model"),
 M("mmproj", "Multimodal projector", ".gguf", L("--mmproj", "-mm"), "Model", "Vision projector file for image input."),
 T("alias", "Model name(s) in the API", L("--alias", "-a"), "Model", "Comma-separated names clients use."),
 T("device", "GPU device(s)", L("--device", "-dev"), "Placement", "e.g. Vulkan1 or ROCm0. List with llama-server --list-devices."),
 I("ngl", "Layers on the GPU", -1, 999, L("--gpu-layers", "-ngl", "--n-gpu-layers"), "Placement", "99 puts everything that fits on the card."),
 I("ncmoe", "Expert layers kept on CPU", 0, 999, L("--n-cpu-moe", "-ncmoe"), "Placement", "Mixture-of-experts weights of the first N layers stay in RAM."),
 T("ot", "Override tensor placement", L("--override-tensor", "-ot"), "Placement", "pattern=buffer pairs, e.g. per_layer_token_embd=CPU."),
 E("loadmode", "Model loading mode", ["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"], L("--load-mode", "-lm"), "Placement"),
 I("threads", "CPU threads", -1, 256, L("--threads", "-t"), "Placement"),
 I("ctx", "Context (tokens, shared by all slots)", 0, 4194304, L("--ctx-size", "-c"), "Context & slots", "0 = the model's own length."),
 I("slots", "Parallel slots", 1, 64, L("--parallel", "-np"), "Context & slots"),
 B("kvunified", "Share one KV cache between slots", L("--kv-unified", "-kvu"), "Context & slots"),
 I("batch", "Logical batch size", 1, 65536, L("--batch-size", "-b"), "Context & slots"),
 I("ubatch", "Physical batch size", 1, 65536, L("--ubatch-size", "-ub"), "Context & slots"),
 E("flash", "Flash attention", ["on", "off", "auto"], L("--flash-attn", "-fa"), "Context & slots"),
 E("ctk", "KV cache type (K)", KV, L("--cache-type-k", "-ctk"), "Context & slots"),
 E("ctv", "KV cache type (V)", KV, L("--cache-type-v", "-ctv"), "Context & slots"),
 B("swafull", "Full-size sliding-window cache", L("--swa-full"), "Context & slots"),
 I("cachereuse", "Cache reuse chunk (tokens)", 0, 65536, L("--cache-reuse"), "Context & slots"),
 B("noshift", "Disable context shift", L("--no-context-shift"), "Context & slots"),
 T("spectype", "Speculative decoding type", L("--spec-type"), "Speculative decoding", "e.g. draft-mtp, ngram-simple, none."),
 I("specmax", "Draft tokens (max)", 0, 64, L("--spec-draft-n-max"), "Speculative decoding"),
 I("specmin", "Draft tokens (min)", 0, 64, L("--spec-draft-n-min"), "Speculative decoding"),
 F("specp", "Draft min probability", 0, 1, L("--spec-draft-p-min"), "Speculative decoding"),
 F("temp", "Temperature", 0, 5, L("--temp"), "Sampling defaults", "Used when a request does not set its own."),
 F("topp", "Top-p", 0, 1, L("--top-p"), "Sampling defaults"),
 I("topk", "Top-k", 0, 1000, L("--top-k"), "Sampling defaults"),
 F("minp", "Min-p", 0, 1, L("--min-p"), "Sampling defaults"),
 F("repeat", "Repeat penalty", 0, 3, L("--repeat-penalty"), "Sampling defaults"),
 F("presence", "Presence penalty", -2, 2, L("--presence-penalty"), "Sampling defaults"),
 F("frequency", "Frequency penalty", -2, 2, L("--frequency-penalty"), "Sampling defaults"),
 B("jinja", "Use the model's chat template (jinja)", L("--jinja"), "Chat & server"),
 E("reasonfmt", "Reasoning format", ["none", "deepseek", "deepseek-legacy"], L("--reasoning-format"), "Chat & server"),
 E("reasoning", "Reasoning", ["on", "off", "auto"], L("--reasoning", "-rea"), "Chat & server"),
 I("reasonbudget", "Reasoning budget (tokens)", -1, 1048576, L("--reasoning-budget"), "Chat & server", "-1 unlimited, 0 off."),
 T("tmplkwargs", "Chat template kwargs (JSON)", L("--chat-template-kwargs"), "Chat & server", pattern=r'^[A-Za-z0-9_.,:{}"\' \-]{1,300}$'),
 B("metrics", "Prometheus metrics endpoint", L("--metrics"), "Chat & server"),
 B("nowebui", "Disable the built-in chat page", L("--no-webui"), "Chat & server"),
 I("timeout", "Read/write timeout (s)", 1, 86400, L("--timeout", "-to"), "Chat & server"),
]

RADIANCE = [
 M("model", "Model file", ".rad", Y("models", "model"), "Model"),
 I("tp", "Tensor-parallel cards", 1, 8, Y("models", "tp"), "Model"),
 E("placement", "Weight placement", ["auto", "all_vram", "layer_offload", "expert_tiered"], Y("models", "placement"), "Model"),
 I("seqs", "Parallel sequences (slots)", 1, 256, Y("models", "max-num-seqs"), "Context & slots"),
 I("ctx", "Context per sequence (tokens)", 0, 4194304, Y("models", "max-model-len"), "Context & slots", "0 = the model's training context."),
 I("batched", "Tokens per step", 1, 262144, Y("models", "max-num-batched-tokens"), "Context & slots"),
 E("kvdtype", "KV cache type", ["bf16", "i8", "i6r", "i4r", "fp8"], Y("models", "kv-cache-dtype"), "Cache"),
 E("statedtype", "Recurrent-state cache type", ["f32", "f16"], Y("models", "state-cache-dtype"), "Cache"),
 I("prefixmib", "Prefix cache in host RAM (MiB)", 0, 1048576, Y("models", "prefix-cache-mib"), "Cache"),
 I("prefixttl", "Prefix cache keep time (s)", 0, 604800, Y("models", "prefix-cache-ttl"), "Cache"),
 I("kvresident", "KV tokens kept in VRAM ring", 0, 4194304, Y("models", "kv-resident"), "Cache"),
 I("kvhost", "KV tokens mirrored in host RAM", 0, 4194304, Y("models", "kv-host-tokens"), "Cache"),
 I("specn", "Speculative tokens", 0, 16, Y("models", "num-speculative-tokens"), "Speculative decoding"),
 E("ngram", "N-gram table placement", ["auto", "vram", "ram", "disk"], Y("models", "ngram-placement"), "Memory"),
 E("embed", "Token embedding placement", ["ram", "vram"], Y("models", "embedding-placement"), "Memory"),
 E("vision", "Vision tower placement", ["vram", "ram"], Y("models", "vision-tower-placement"), "Memory"),
 I("hostpool", "Pinned host pool for weights (MiB)", 0, 4194304, Y("models", "host-pool-mib"), "Memory"),
 B("weightsdisk", "Read overflow weights from disk", Y("models", "weights-disk-tier"), "Memory"),
 E("schedpolicy", "Scheduling policy", ["latency", "throughput"], Y("models", "sched-policy"), "Scheduling"),
 T("ropescale", "RoPE scaling (e.g. yarn:4)", Y("models", "rope-scaling"), "Scheduling", pattern=r"^(none|yarn:[0-9.]{1,6}(:[0-9]{1,7})?)$"),
 I("headroom", "VRAM left unclaimed (MiB)", 0, 65536, Y("memory", "gpu-headroom-mib"), "Server memory", "Not with a fixed VRAM claim."),
 I("gpumem", "VRAM claimed (MiB)", 0, 65536, Y("memory", "gpu-memory-mib"), "Server memory", "Not with a headroom setting."),
 I("hosthead", "Host RAM left free (MiB)", 0, 1048576, Y("memory", "host-headroom-mib"), "Server memory"),
 I("hostmib", "Pinned host RAM (MiB)", 0, 4194304, Y("memory", "host-mib"), "Server memory"),
 I("queues", "Hardware queues per card", 1, 24, Y("memory", "queue-reserve"), "Server memory"),
 E("log", "Log level", ["info", "debug", "trace"], Y("server", "log"), "Server"),
 I("threads", "HTTP threads", 1, 256, Y("server", "http-threads"), "Server"),
 I("readto", "Client read timeout (s)", 1, 86400, Y("server", "read-timeout"), "Server"),
 I("writeto", "Client write timeout (s)", 1, 86400, Y("server", "write-timeout"), "Server"),
 I("maxbody", "Largest request body (MiB)", 1, 8192, Y("server", "max-body-mib"), "Server"),
 B("nocors", "Send no CORS headers", Y("server", "no-cors"), "Server"),
 T("loadto", "Wait for model load", Y("scheduler", "load-timeout"), "Scheduler", "e.g. 120s", pattern=DUR),
 T("drainto", "Drain time when evicting", Y("scheduler", "drain-timeout"), "Scheduler", pattern=DUR),
 T("stuckto", "Exit if stuck for", Y("scheduler", "stuck-exit"), "Scheduler", "0 never", pattern=DUR),
 B("warmup", "Warm up at start", Y("scheduler", "warm-up"), "Scheduler"),
 I("inflight", "Max requests in flight", 1, 256, Y("scheduler", "max-in-flight"), "Scheduler"),
]

STRATA = [
 M("model", "Model file", ".strata", {"arg": "--native"}, "Model"),
 M("visionfile", "Vision file", ".strata", {"arg": "--vision"}, "Model"),
 E("visionreader", "Vision reader", ["auto", "gpu", "cpu"], {"arg": "--vision-reader"}, "Model"),
 I("visionidle", "Vision idle unload (s)", 0, 86400, {"arg": "--vision-idle-s"}, "Model"),
 I("slots", "Parallel slots", 1, 64, {"json": "parallel"}, "Context & slots"),
 I("maxctx", "Max context (tokens)", 1024, 4194304, {"arg": "--max-context"}, "Context & slots"),
 E("kv", "KV cache type", ["auto", "fp16", "fp8", "k8v8", "k8v4"], {"arg": "--kv"}, "Context & slots"),
 E("kvoffload", "KV offload", ["auto", "on", "off"], {"arg": "--kv-offload"}, "Context & slots"),
 B("kvprealloc", "Preallocate KV at start", {"arg": "--kv-prealloc"}, "Context & slots"),
 F("vramexperts", "Experts held in VRAM (GB)", 0, 512, {"arg": "--vram-experts-gb"}, "Memory"),
 F("ramexperts", "Experts held in RAM (GB)", 0, 4096, {"arg": "--ram-experts-gb"}, "Memory"),
 E("drafting", "Drafting", ["auto", "dspark", "off"], {"json": "drafting"}, "Speculative decoding"),
 B("fastkernels", "Fast kernels (answers differ slightly)", {"json_env": "STRATA_INK_FAST_KERNELS"}, "Speed"),
 B("turbo", "Turbo router-tail skip (answers differ)", {"arg": "--turbo"}, "Speed"),
 T("effort", "Reasoning effort", {"json": "reasoning_effort"}, "Chat", pattern=r"^[a-z]{2,12}$"),
]
KINDS = {"llama": LLAMA, "radiance": RADIANCE, "strata": STRATA}
