# Vince GLM5.3 Flash: the three builds (README.md "Modes"). scripts/local.sh sources this file after this setup's own
# values (vince/local.sh.example); Mia's scripts/config.sh sources scripts/local.sh first, and the environment wins
# over both: `VINCE_MODE=exact ./start-vince.sh restart`, `TF_GLM_MSA=0 ./start-vince.sh restart`.
#
#   fast  (default) the RoCE ring exchange + four prompt-precision switches (replies not bit-identical to Mia's stock
#                   build; quality-checked) + v2's five same-bits switches + v2.2's 12,288-row chunks and three more
#                   same-bits switches + v2.3's three short-prompt settings + v2.1's two decode switches + v2.4's
#                   32-row verify windows and heat bands + v2.7's rules for prompts that arrive while the server
#                   is busy
#   exact           the RoCE ring exchange + 6,144-row prompt chunks + v2.1's two decode switches + v2.4's heat bands
#                   + v2.8's drafter quantization (drafts only):
#                   every greedy reply
#                   bit-identical to Mia's stock build
#   stock           Mia's image and settings, unchanged
VINCE_IMAGE=${VINCE_IMAGE:-tensorfold-glm53:vince-v3.0}   # Mia's tensorfold-glm53:v0.6.0 + vince/overlay (vince/build-image.sh)
ENGINE=python                         # Mia's TensorFold v0.6.0 Python engine: the engine vince/overlay modifies
case "${VINCE_MODE:-fast}" in
  fast|exact)
    IMAGE=$VINCE_IMAGE
    PREPARE=0                         # scripts/prepare.sh would build Mia's stock image under this name: never run it
    export TF_GLM_PREFILL_ROWS=6144   # prompt chunks of 6,144 rows (exact mode; fast mode takes 12,288 below)
    export TF_GLM_PF_XCHG=1           # the row split's prompt exchanges over the RoCE ring exchange instead of NCCL
    # v2.1: two decode switches that change no arithmetic (fast and exact alike)
    export TF_GLM_DEC_CPUS=big        # every thread of a rank on the ten big cores (the round loop, the RoCE proxy)
    export TF_GLM_DEC_MSG=1           # a round's message to the other ranks as one RoCE frame, not two NCCL gathers
    # v2.8: TensorFold's switch for DFlash2's 4-bit copies: least-squares ranges, not min / max. Its deeper drafts
    # land more often (prose 93.9 -> 95.0 tok/s, story 74.3 -> 74.6, code 99.6 -> 100.0); drafts only propose, so
    # no reply changes (fast and exact alike)
    export TF_GLM_DRAFT_QUANT="${TF_GLM_DRAFT_QUANT:-mse}"
    # v3.0 (2026-12-07): decode PDL + BF16-wire 3-slot RoCE + EXL3 nc4 + L2 prefetch + responsive streaming
    export TF_GLM_PDL="${TF_GLM_PDL:-1}"                   # Programmatic Dependent Launch (RoCE, HC, QMM, KDA, EXL3)
    export TF_GLM_EXL3_LOADS="${TF_GLM_EXL3_LOADS:-nc4}"   # 4-step ahead ld.global.nc EXL3 decode trellis loads
    export TF_GLM_EXL3_DEC_ORDER="${TF_GLM_EXL3_DEC_ORDER:-2}" # EXL3 decode CTA launch order
    export TF_GLM_L2PF_MB="${TF_GLM_L2PF_MB:-16}"          # 16 MiB/site decode L2 weight prefetch + DFlash2 DraftPrefetch
    export TF_GLM_KVB="${TF_GLM_KVB:-fp8}"                 # FP8 KV/indexer cache
    DRAFT_POLICY="${DRAFT_POLICY:-fnc7:0.25}"              # balanced DFlash2 stop rule (~100 tok/s prose, fast omp turns)
    STREAM_SMOOTH="${STREAM_SMOOTH:-0}"                    # stream rounds immediately (no 400 ms playout buffer)
    # v2.4: heat bands, TensorFold's TF_HEAT_HIGH / TF_HEAT_LOW for this engine; no reply changes (fast and exact alike)
    export TF_GLM_HEAT_HIGH="${TF_GLM_HEAT_HIGH:-78}"   # the head holds a prompt's next chunk while its GPU reads above
    export TF_GLM_HEAT_LOW="${TF_GLM_HEAT_LOW:-72}"     #   78 C, until 72 C or less; decode is never held (since v2.8 the
                                                      #   chunk also waits while a reply is being written); 0 / 0: off
    if [[ "${VINCE_MODE:-fast}" == fast ]]; then
      # v1: four prompt-precision switches (they change the rounding of prompt arithmetic)
      export TF_GLM_PF_FP8=1          # FP8 activations for the 4-bit dense prompt projections
      export TF_GLM_PROMPT_PARTIALS=bf16   # Mia's switch: the row split's partial sums as bf16
      export TF_GLM_MSA=1             # Mia's switch: the msa.cu prompt sparse attention
      export TF_GLM_PF_EY16=1         # the routed experts' prompt outputs as bf16
      # v2: five switches that keep every bit of the fast build (replies identical to v1's, checked)
      export TF_GLM_PF_TAP_TAIL=1     # a prompt chunk updates the drafter only with its last ring of rows
      export TF_GLM_PF_LEAN=1         # two passes nothing read
      export TF_GLM_PF_PART16=1       # the bf16 partials written by the matmul / combine itself (no cast pass)
      export TF_GLM_PF_OWN_ROUTER=1   # the MoE router on a rank's own rows, picks shipped with the rows
      export TF_GLM_PF_ZC=1           # hc_post reads the peers' partials in the exchange's receive slots (no copy)
      # v2.2: larger prompt chunks and three more switches, replies still identical to v1's fast mode
      export TF_GLM_PREFILL_ROWS=12288     # the routed experts read their weights once per 6,144-row half (a 12,288-row
                                           # start hung once, on 2026-11-08, and not since; if a prompt ever hangs,
                                           # 8192 is the next best: -2% at 32k)
      export TF_GLM_PF_KQ=1           # before a KDA layer each rank quantizes only its own rows and ships the FP8 bytes
      export TF_GLM_PF_XCHG_BCAST=1   # a row broadcast staged once, not once a peer
      export TF_GLM_PF_FILL_WHOLE="${TF_GLM_PF_FILL_WHOLE:-0}" # v3.0: overlapped per-slice combine (+194 tok/s at 32k)
      # v2.3: short prompts; replies still identical to v1's fast mode
      export TF_GLM_PF_TAIL_MERGE=1   # a prompt's last 1-63 rows run in the chunk before them (no forward of their own)
      export TF_GLM_PROMPT_MICROBATCH_MIN_ROWS="${TF_GLM_PROMPT_MICROBATCH_MIN_ROWS:-2048}" # v3.0: avoid doubling MoE weight reads on 2k-4k chunks (-45 ms at 4.5k; same-bits)
      export TF_GLM_PF_SPLIT_MIN="${TF_GLM_PF_SPLIT_MIN:-256}"                              # v3.0: skip row-split RoCE on tiny 64-255 tok cached turns (-14 ms at 80 tok; same-bits)
      export TF_GLM_PF_BALANCE=1      # a prompt longer than a chunk in equal chunks, not full ones and a short last one
      # v2.4: 32-row verify windows, TensorFold 1.2.6's width (#2257) on this engine; replies identical
      export TF_GLM_MAX_ROWS=32       # a reply that repeats text it has seen (a file rewrite) takes up to 31 copied
      COPY_MAX="${COPY_MAX:-31}"      #   tokens a round, was 15: 252 -> 326 tok/s on a quoted file, 244 -> 316 on an edit
      WIDE_GRAPHS="${WIDE_GRAPHS:-16,32}"   # both widths replay CUDA graphs
      # v2.5: optional tool-call rules, OFF by default (replies as v2.4). TF_GLM_TOOL_RULES=1 appends four rules to
      # the system message of a request that offers tools (server/tools.py TOOL_RULES; TF_GLM_TOOL_RULES_TEXT replaces
      # them). They were tuned on one benchmark's harness: a harness's own system prompt is the better place.
      export TF_GLM_TOOL_RULES="${TF_GLM_TOOL_RULES:-0}"
      # v2.7: the tool-call guard, OFF by default. TF_GLM_TOOL_CALL_GUARD=1 keeps tool-call markup out of a reply
      # when the request could not have taken the call (no tools sent, or tool_choice "none", after a history with
      # calls: a closing system note, and the markup hidden; a call to a tool the request did not offer: hidden,
      # unless the reply would be empty). Leave it off for a client that reads calls out of the reply text itself.
      # TF_GLM_TOOL_CALL_DEBUG=1 adds the model's envelope text to each "tool call rejected" log line.
      export TF_GLM_TOOL_CALL_GUARD="${TF_GLM_TOOL_CALL_GUARD:-0}"
      # v2.7: prompts that arrive while the server is busy. Scheduling only: no reply changes (check.sh's
      # "concurrent == solo" and "beside a writer == solo")
      export TF_GLM_PF_GROUP_ROWS=1536     # cold prompts at once: only those with at most 1,536 rows to go share a
                                           #   chunk; longer ones fill alone, the one with the fewest rows left first
                                           #   (8 prompts of 8k: 3,097 -> 3,896 tok/s; the first done in 2.2 s, not 4-8)
      export TF_GLM_PF_BUSY_ROWS=12288     # a prompt that arrives while a reply is being written fills in full chunks,
      FILL_BUDGET_MS="${FILL_BUDGET_MS:-100}"   # a few layers (~100 ms) at a time between the reply's rounds, not in
                                           #   1,024-row chunks 200 ms at a time (32k prompt: 2,238 -> 2,832 tok/s
                                           #   while the reply being written keeps 19 tok/s instead of 11)
      # v2.9 (2026-11-30): prefill + decode kernel upgrades (EXL3p 0078 prompt kernels, single-pass CUDA
      # quantize_rows, vectorized rot_rows & kda float4 state, zero-copy DFlash2 taps, fused RoCE gather_hc_post +
      # gather_sum_bf16) and 3-stage Tensor-Core chunked KDA.
      # Set TF_GLM_KDA_TC=0 for bit-exact v2.8 replies.
      export TF_GLM_KDA_TC="${TF_GLM_KDA_TC:-1}"
      # v3.0 (2026-12-07): Blackwell cuBLASLt split-N FP8 dense prefill + MoE own-row Hadamard FP8 broadcast (PF_MQ)
      # + race-free EXL3 FP8 prefill + pushbuffer-flushed 3-slot cut-through RoCE ring (5,000+ tok/s prefill, ~100 prose c1).
      export TF_GLM_PF_W8="${TF_GLM_PF_W8:-1}"
      export TF_GLM_PF_CUBLAS_FP8="${TF_GLM_PF_CUBLAS_FP8:-1}"
      export TF_GLM_PF_MQ="${TF_GLM_PF_MQ:-1}"
      export TF_GLM_EXL3_PF_FP8="${TF_GLM_EXL3_PF_FP8:-2}"
      export TF_GLM_PF_FUSE_COMBINE="${TF_GLM_PF_FUSE_COMBINE:-0}"
      export TF_GLM_PF_XCHG_FLUSH="${TF_GLM_PF_XCHG_FLUSH:-1}"
      export TF_GLM_PF8_TILE="${TF_GLM_PF8_TILE:-1}"
      # exact mode keeps v1's settings: the same-bits prefill switches are not re-verified there yet (PART16 and ZC
      # only act on bf16 partials)
    fi
    ;;
  stock) ;;
  *) echo "vince/modes.sh: VINCE_MODE is fast, exact or stock, not '$VINCE_MODE'" >&2; return 1 ;;
esac
