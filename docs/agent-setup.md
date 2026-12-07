# Agent Setup Note: Vince GLM5.3 Flash v3.0 + `omp` Harness

Concise runbook for coding agents (or operators) to deploy **Vince GLM5.3 Flash v3.0** on a four-DGX-Spark switchless
ConnectX-7 RoCE ring and wire up the **`omp`** coding-agent harness cleanly.

---

## 1. Set Up & Start the Recipe (Head Node: Spark 1)

### Prerequisites
- Four DGX Sparks cabled as a switchless 200GbE ConnectX-7 RoCE v2 ring (`rank 0 → rank 1 → rank 2 → rank 3 → rank 0`)
  with passwordless SSH from rank 0 to ranks 1–3 (`scripts/local.sh`: `WORKER`, `WORKER2`, `WORKER3`, `MASTER_ADDR`).
- Mia's base image `tensorfold-glm53:v0.6.0` and checkpoints cached on all four Sparks:
  - `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`
  - `incoai/GLM-5.3-Flash-DFlash2`
- Recommended thermal/power discipline: `2,200 MHz` GPU cap (`2,190 MHz` actual) and `2.8 GHz` CPU cap across all four
  nodes. Only one large TP4 model fits at a time (stop any `:8888` / `:8041` model first).

### Build & Start
```bash
cd ~/Vince-GLM5.3-Flash

# Dry run first (prints every rank's docker command; changes nothing)
DRY_RUN=1 ./start-vince.sh

# Build tensorfold-glm53:vince-v3.0 on all four Sparks (if missing) and start (~110 s warm, ~4 min first kernel compile)
./start-vince.sh restart

# Stop cleanly
./stop-vince.sh
```

### Active `v3.0` Defaults (`vince/modes.sh` sourced by `scripts/local.sh`, `VINCE_MODE=fast`)
- **Prefill (5,000+ tok/s, 8k–64k):** `TF_GLM_PF_W8=1`, `TF_GLM_PF_CUBLAS_FP8=1` (Blackwell split-N FP8 dense),
  `TF_GLM_PF_MQ=1` (MoE own-row Hadamard FP8 broadcast), `TF_GLM_EXL3_PF_FP8=2` (race-free EXL3 FP8),
  `TF_GLM_PF_FUSE_COMBINE=0`, `TF_GLM_PF_FILL_WHOLE=0`, `TF_GLM_PF_XCHG=1`, `TF_GLM_PF_XCHG_FLUSH=1`,
  `TF_GLM_KDA_TC=1`, `TF_GLM_PREFILL_ROWS=12288`, `TF_GLM_PROMPT_MICROBATCH_MIN_ROWS=2048` (avoids doubling MoE
  weight reads on 2k–4k chunks), `TF_GLM_PF_SPLIT_MIN=256` (skips row-split RoCE on tiny 64–255 tok cached turns).
- **Decode (~100 tok/s prose c1, ~177 tok/s c4):** `TF_GLM_PDL=1`, BF16-wire 3-slot RoCE (`roce_proxy.c` ABI 7),
  `TF_GLM_DEC_CPUS=big` (reserves cores 17–19 for RoCE proxies), `TF_GLM_DEC_MSG=1`, `TF_GLM_L2PF_MB=16`,
  `TF_GLM_EXL3_LOADS=nc4`, `TF_GLM_EXL3_DEC_ORDER=2`, `TF_GLM_DRAFT_QUANT=mse`, `DRAFT_POLICY=fnc7:0.25`,
  `STREAM_SMOOTH=0` (instant streaming, no 400 ms playout buffer).
- **Modes:** `VINCE_MODE=fast` (default) | `VINCE_MODE=exact` (bit-identical to stock) | `VINCE_MODE=stock`.
- **Never overwrite `vince-v2.9`:** `vince/build-image.sh` defaults to `TAG=tensorfold-glm53:vince-v3.0`; pass an
  explicit `TAG=...` for any dev builds.

### Verify Health & Gate
```bash
curl -sS http://127.0.0.1:8000/v1/models
curl -sS http://127.0.0.1:8000/health

# Determinism (15/15 bit-exact) + prefill/decode check (run while idle)
./vince/check.sh

# Full gate (+ quality 19/19 recall, 40/40 think, concurrency c1-c8, mixed, 195k needle)
./vince/check.sh full
python3 vince/tools/toolcheck_live.py
```

---

## 2. Configure the `omp` Harness (Client / Agentbox)

### 2.1 Loopback Endpoint Tunnel
Keep the server bound to loopback (`HOST=127.0.0.1`, `PORT=8000`) on Spark 1 and forward it to the client box:
```bash
ssh -fNL 127.0.0.1:8000:127.0.0.1:8000 <user>@<spark1>
curl -sS http://127.0.0.1:8000/v1/models
```

### 2.2 Provider Definition (`~/.omp/agent/models.yml`)
Use `defaultLevel: high` (keeps `xhigh` / `max` available via `Shift+Tab` without burning 8k+ hidden thinking tokens on
routine turns) and `temperature: 0.7, top_p: 0.95, top_k: 20` (uses the fast 1-gather `top_k` sampler and higher
DFlash2 draft acceptance):

```yaml
providers:
  glmtf:
    baseUrl: http://127.0.0.1:8000/v1
    api: openai-completions
    apiKey: dummy
    models:
      - id: GLM-5.3-Flash-EXL3
        name: GLM-5.3 Flash EXL3 (TensorFold, 4x Spark TP4, :8000)
        input: [text, image]
        contextWindow: 1048576
        maxTokens: 65536
        reasoning: true
        thinking:
          mode: effort
          efforts: [low, high, xhigh]
          defaultLevel: high
          requiresEffort: true
        cost: {input: 0, output: 0, cacheRead: 0, cacheWrite: 0}
        compat:
          thinkingFormat: openai
          supportsReasoningEffort: true
          reasoningEffortMap: {xhigh: max}
          reasoningDisableMode: lowest-effort
          maxTokensField: max_tokens
          alwaysSendMaxTokens: true
          supportsDeveloperRole: false
          supportsStore: false
          extraBody: {thinking_budget: 16384, temperature: 0.7, top_p: 0.95, top_k: 20}
          streamFirstEventTimeoutMs: 1800000
          streamIdleTimeoutMs: 1800000
```

### 2.3 Default Role, Local Tiny Title Model & Preset (`~/.omp/agent/config.yml`)
Keep `omp`'s background `title.generator: tiny` off `glmtf` so tiny title requests never collide with live chat turns
or overwrite SparkDash's live prefill readout:
```bash
omp tiny-models download lfm2.5-230m
```
```yaml
modelRoles:
  default: glmtf/GLM-5.3-Flash-EXL3
  tiny: local/lfm2.5-230m
defaultThinkingLevel: high
title:
  generator: tiny
modelPresets:
  glm53flash:
    modelRoles:
      default: glmtf/GLM-5.3-Flash-EXL3
      tiny: local/lfm2.5-230m
    defaultThinkingLevel: high
compaction:
  modelThresholds:
    glmtf/GLM-5.3-Flash-EXL3: f180000
```

If using the `spark-model-profile.ts` extension (`~/.omp/agent/extensions/spark-model-profile.ts`), set
`"glmtf/GLM-5.3-Flash-EXL3"` to `thinking: "high"` so switching models via `/model` or `Ctrl+P` applies `high`
automatically while preserving manual `Shift+Tab` overrides.

### 2.4 End-to-End Smoke Test
```bash
omp --no-session --model glmtf/GLM-5.3-Flash-EXL3 \
  -p "Without running any tools, write a 25-line thread-safe Python LRU cache with TTL."
```
Expected on warm prefix cache: `~170–250 ms` TTFT (`~54k–85k tok/s` effective total context rate; SparkDash's live
tile shows uncached `dComputed / dPrefillSec`, which is low on 50–150 token deltas due to the ~150 ms GB10 45-layer
weight-read floor), **`~95–120 tok/s`** decode on coding/chat turns, and **`~4,850–5,000+ tok/s`** raw client TTFT
when pasting heavy 16k–64k+ clinical charts or files.
