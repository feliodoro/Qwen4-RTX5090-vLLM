# Qwen4-35B-A3B on one RTX 5090 with vLLM — 3,189 output tokens/s across 40 requests

**QAR · Independent benchmark · 7 December 2026**

## Contents

1. [Results](#results)
2. [VRAM budget](#vram-budget)
3. [The jump at C18](#the-jump-at-c18)
4. [Admission near capacity](#admission-near-capacity)
5. [MTP and concurrency](#mtp-and-concurrency)
6. [One million tokens](#one-million-tokens)
7. [Answer quality](#answer-quality)
8. [Throughput measurement](#throughput-measurement)
9. [Hardware and replication](#hardware-and-replication)

## Results

I measured **3,188.6 output tokens/s during decoding** and **3,175.6 output tokens/s end to end** on a single 32 GB RTX 5090. All 40 requests ran concurrently for most of the batch. Each received about 83 tokens/s during generation. The server reported zero preemptions and zero prefix-cache hits.

The most useful finding was the trade-off with multi-token prediction (MTP). At 22 concurrent requests, MTP improved throughput. Disabling it freed enough memory to serve a larger batch and increased the maximum context per request. I used the official Qwen4 vLLM development image without local kernel patches or recompilation. Vision remained enabled throughout these text tests.

**Practical choice.** I would use C22 with MTP=1 for interactive speed, C22 without MTP for million-token documents and C40 without MTP for many short requests. C denotes the configured concurrency limit.

[↑ Contents](#contents)

## VRAM budget

**Free VRAM** is what the driver can still allocate. **KV memory** is the block pool shared by requests. **Maximum context** limits input plus output for one request. Recurrent GDN state, the QSA index and page alignment affect how many sequences fit. Dividing advertised capacity by user count can substantially overestimate concurrent context.

### Why 5.49 GiB became 2.16 GiB

A fraction of 1.00 let vLLM budget the full 31.4 GiB visible to the engine. Extensible caching measured again after warmup and CUDA graph capture. The initial 5.49 GiB was provisional.

1. With 5.32 GiB free and 0.03 GiB already committed to KV, sizing starts at 5.35 GiB.
2. This build keeps a 1.36 GiB margin, the larger of 1 GiB and 75% of the 1.81 GiB transient peak.
3. It also allows 1.81 GiB for temporary activations, the larger of that peak and the 1.17 GiB growth in PyTorch reservations.
4. About 2.18 GiB remain before adjustments and rounding. The log confirms 164 blocks and 2.16 GiB physically allocated. The margin absorbs fluctuations and activations need room during computation. Growing context can fill the allocated blocks but cannot automatically reclaim these allowances.

### How we arrived at 0.97

We disabled extensible KV and selected BF16 for GDN state. Block size changed from 2,112 to 1,088 tokens. Both budgeting and page use changed. We then adjusted the VRAM fraction available to vLLM. Each row represents a server start.

|KV|Fraction|Max C|MTP|Final KV GiB|Max per request|
|---|---:|---:|---:|---:|---:|
|Ext|1.00|8|1|2.16|291,456|
|Fixed|0.950|8|1|3.11|470,016|
|Fixed|0.965|8|1|3.58|546,176|
|Fixed|0.965|12|1|3.49|530,944|
|Fixed|0.965|18|1|3.87|592,960|
|Fixed|0.965|20|1|3.86|590,784|
|Fixed|0.970|21|1|3.99|612,544|
|Fixed|0.970|22|1|3.97|609,280|
|Fixed|0.970|24|1|3.96|607,104|
|Fixed|0.970|22|OFF|5.95|1,024,896|
|Fixed|0.970|40|OFF|5.84|1,006,400|

The cleanest comparison is C8 with fixed KV. Moving from 0.950 to 0.965 added 0.015 × 31.4 ≈ 0.47 GiB, matching the observation. At 0.97 the budget is about 30.46 GiB. The remaining 3% lies outside the target and actual free VRAM may be lower. **Lowering the fraction from 1 to 0.97 cannot by itself create memory.** The sizing policy changed.

Halving the batch from 4,096 to 2,048 at C8 and 0.95 added only 11,968 context tokens. Mean time to first token (TTFT) rose from 10.08 to 12.69 s for eight 50K requests, with different scheduling. We kept 4,096. Vision stayed enabled and QSA indexing stayed FP8.

[↑ Contents](#contents)

## The jump at C18

**Moving from C12 to C18 added 62,016 context tokens at the same VRAM fraction with MTP=1.** Maximum concurrency limits active sequences and influences the batch sizes vLLM prepares for CUDA Graphs.

|Startup at 0.965|C8|C12|C18|
|---|---:|---:|---:|
|Capture count / largest size|7 · 32|9 · 48|13 · 72|
|Graph estimate (GiB)|0.81|0.90|0.52|
|Reported peak including estimate (GiB)|2.62|2.72|2.33|
|Measured final capture (GiB)|0.75|0.79|0.40|
|KV memory (GiB)|3.58|3.49|3.87|

The estimate follows from vLLM’s printed equivalent fraction. At C18, (0.9650 − 0.9484) × 31.4 ≈ 0.52 GiB. In this build, gpu_worker.py includes the estimate in peak_activation_memory. Subtracting it leaves an almost constant transient peak of 1.81–1.82 GiB. Adding graph memory again would double count it.

The estimated 0.38 GiB reduction from C12 to C18 matches the KV gain. Final capture also fell by 0.39 GiB. Both starts captured FULL and PIECEWISE graphs. Buffer reuse across capture sizes might explain the change. Identifying the mechanism would require holding capture sizes fixed and tracing allocations. The logs establish the saving while leaving its internal cause open.

At C18 and 0.965 we completed a request with 568,832 input and 4,096 output tokens. At 0.97 and C21–C24 the advertised limit exceeded 600,000. C21 gave the highest observed startup limit with MTP=1. The exact transition between C12 and C18 remains unknown.

[↑ Contents](#contents)

## Admission near capacity

**Watermark 0.05** asks the scheduler to leave headroom equivalent to 5% of KV blocks when admitting another request. Active requests can grow past 95% occupancy. Physical allocation and the individual limit stay unchanged. Preemption interrupts a request and can force recomputation. We compared automatic admission with an explicit margin without assuming the internal value of auto.

|Max C|Load|Margin|Peak RUN|Preemptions|TTFT (s)|Service (tok/s)|
|---|---:|---:|---:|---:|---:|---:|
|8|2 × 250K|auto|2|0|13.62|243.2|
|8|2 × 250K|0.05|2|0|13.57|240.6|
|8|2 × 264K|auto|2|2|26.65|139.0|
|8|2 × 264K|0.05|1|0|21.27|170.2|
|18|2 × 264K|0.05|2|0|14.41|226.5|
|18|2 × 270K|0.05|2|0|14.76|228.7|
|18|2 × 280K|0.05|1|0|22.84|165.3|

With MTP=1, fraction 0.965 and 4,096 requested output tokens, C8 retained parallelism at 250K. At 264K, queueing improved service throughput by 22% compared with two preemptions. C18 accommodated that same pair concurrently. I would keep 0.05 as a compromise. One preemption still occurred at eight 50K requests.

[↑ Contents](#contents)

## MTP and concurrency

| Server limit / requests submitted | MTP draft tokens | KV memory | Max tokens/request at startup | Output tokens/s, decode | Tokens/s per request |
|---|---:|---:|---:|---:|---:|
| 22 / 22 | 1 | 3.97 GiB | 609,280 | ≈2,622 | 130 |
| 22 / 22 | Off | 5.95 GiB | 1,024,896 | 2,198.4 | 103 |
| 40 / 40 | Off | 5.84 GiB | 1,006,400 | 3,188.6 | 83 |

Each row is one measured batch with 3,584 input tokens per request and a target of 4,096 output tokens. At fixed concurrency, disabling MTP increased the context limit by 68% and reduced aggregate decode throughput by 16%. Raising concurrency to 40 then increased aggregate throughput by 45% over the 22-request run without MTP. For interactive use, I would still consider MTP when individual response speed matters most.

In a dense model each token uses the same dense layer matrices. MTP can amortize reads by verifying several tokens together. In this MoE each token activates selected experts and requests can select different experts. Acceptance and batch size also matter. MTP still helps individual response speed here. Disabling it recovered **1.98 GiB** for KV and increased advertised capacity per GiB. The net change can include planning and auxiliary structures. These runs cannot isolate MTP weights or establish a general rule for MoE models.

[↑ Contents](#contents)

## One million tokens

With MTP off and the server limit set to **22**, I submitted **one request with 1,019,392 input tokens**. The client recorded 4,095 output tokens. Time to first token was 43.07 s, decode throughput was 185.7 tokens/s and total time was 65.13 s. Peak sampled KV occupancy reached 99% with zero preemptions and zero prefix hits.

This verifies that the server processed a million-token prompt. Retrieval accuracy at that length and image quality remain untested. The 40-request run used short prompts and shared one KV pool across all requests.

With C22 and MTP off, four concurrent inputs of 200,192 tokens each reached 359.9 decode tokens/s, 84% peak KV occupancy and zero preemptions.

[↑ Contents](#contents)

## Answer quality

**Five separate quality evaluations.** One answer per question, zero-shot, seed 42. Temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence penalty 0 and repetition penalty 1. Profiles and output caps varied. Each score applies to its own run.

|Test|Score|Count|Length cuts|Profile|Output cap|
|---|---:|---:|---:|---:|---:|
|AIME 2026 · exact match|**96.67%**|29/30|0|Default|124,928|
|MMLU-Redux 2.0 · exact match|**93.26%**|4,971/5,330|0|high|126,976|
|LiveCodeBench v6 · pass@1|**72.00%**|126/175|22|Default|129,024|
|RULER MultiValue · 32K|**99.85%**|499/500*|0|high|126,976|
|SuperGPQA · accuracy|**70.27%**|†|42†|Default|129,024|

- **AIME 2026.** The native evaluator scored all 30 problems with no empty responses. The single miss used 120,194 tokens. The revised evaluation avoided the early stops seen in the earlier task.
- **MMLU-Redux and RULER.** Both used lm-eval 0.4.13. For RULER (*) the task metric is 99.85%. The panel separately reports a binary count of 499/500 (99.8%). This test covers 32K.
- **LiveCodeBench.** The native evaluator scored 100% on easy, 82.69% on medium and 50% on hard problems. All 22 empty answers remain in the denominator. The report also lists 22 length cuts.
- **SuperGPQA (†).** The summary reports 18,642/26,529 and the detail reports 7,907/11,252. Both round to 70.27%. The 42 length cuts use the second denominator. The score and full coverage remain provisional pending reconciliation.

Configurations varied. The panel logged MTP activity in four runs and N/A for AIME. One pass cannot measure stability. Quantifying NVFP4 accuracy loss would require a matched reference. Retrieval at one million tokens remains untested.

[↑ Contents](#contents)

## Throughput measurement

The client recorded 143,360 input tokens and **163,779 output tokens**. Of 40 responses, 15 were exactly 4,096 tokens. The largest shortfall was 18 tokens. I used the client count throughout. The server counter increased by 163,845 tokens over a wider interval that included probes.

| Metric for the 40-request batch | Result |
|---|---:|
| First output token across the batch to last request completion | 51.36 s |
| First request start to last completion, including queueing and prefill | 51.57 s |
| Mean / maximum time to first token | 2.27 / 4.30 s |
| Mean completion time per request | 51.41 s |
| Mean individual decode rate and spread across requests | 83 ± 2 tokens/s |
| Mean overlapping decode intervals | 38.27 |
| Peak sampled KV occupancy | 94% |
| Mean / peak sampled GPU power over approximately 50 s | 411 / 568 W |

I divided total client output by each global time window using unrounded timestamps from the JSONL events. Both rates include reasoning tokens when counted by the client. The figures describe one finite batch. The spread across requests does not measure run-to-run variability.

[↑ Contents](#contents)

## Hardware and replication

- One GeForce RTX 5090, 32 GB, SM120. Intel Core Ultra 7, 64 GB DDR5, Ubuntu 24.04, NVIDIA driver 610.57.04.
- [Local Inference Lab Qwen4-35B-A3B-NVFP4](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4). ModelOpt mixed precision, NVFP4 routed experts, MXFP8 attention projections. Engram embeddings in host RAM. The startup log confirmed CPU offload enabled and disk offload disabled.
- Official Qwen4 Docker image pinned below. vLLM `0.1.dev26393+gf247de72b`, PyTorch `2.14.0+cu132`, CUDA 13.2, Transformers 5.24.1, Python 3.14.10. CUDA Graphs and FlashInfer autotuning enabled.
- Local llama-benchy client with QAR V91 event accounting. The commands below reconstruct the workload. Exact checkpoint revision, corpus hash and client commit for this run are unconfirmed.

Set the local model directory in both terminals. Review the model code before enabling remote code execution. The server runs offline against the local files. Start with a lower VRAM fraction if other processes share the GPU. Check the final context limit in the startup log.

```bash
export MODEL="$HOME/Modelos/Qwen4-35B-A3B-NVFP4-LIL"
mkdir -p "$HOME/.cache/vllm-qwen4"
docker run --rm --name qwen4-qar --gpus device=0 --ipc=host \
  --ulimit memlock=-1:-1 -p 127.0.0.1:8000:8000 \
  -v "$MODEL:/model:ro" -v "$HOME/.cache/vllm-qwen4:/root/.cache/vllm" \
  -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 \
  -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286 \
  /model --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 8000 --trust-remote-code \
  --quantization modelopt_mixed --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.97 --max-model-len auto \
  --max-num-seqs 40 --max-num-batched-tokens 4096 \
  --enable-prefix-caching --watermark 0.05 \
  --disable-extensible-kv-cache --mamba-ssm-cache-dtype bfloat16 \
  --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
```

In the second terminal, use a llama-benchy build supporting the flags below and the checkpoint’s compatible client tokenizer. The server uses its native tokenizer. Compare API input counts and prefix hits before comparing rates.

```bash
export MODEL="$HOME/Modelos/Qwen4-35B-A3B-NVFP4-LIL"
python3 -m llama_benchy \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen4-35B-A3B-NVFP4 --tokenizer "$MODEL/tokenizer-compat" \
  --pp 2048 --depth 1536 --tg 4096 --exact-tg --concurrency 40 \
  --no-warmup --skip-coherence --latency-mode generation --runs 1 \
  --exit-on-first-fail --no-results-on-fail \
  --emit-progress qar-c40.progress.jsonl --save-result qar-c40.md
```

For the long-context run, restart with `--max-num-seqs 22` and check that the effective limit exceeds 1,023,488 tokens. Use one request, a sufficiently long corpus and a depth of 1,017,344 with the same 2,048-token prompt component. Verify the actual input length at the API.

For the million-token run set the client options to `--depth 1017344 --concurrency 1` and change the output filenames. For the interactive profile near 600,000 tokens use C22 and add this server argument

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":1,"index_share_for_mtp_iteration":true}'
```

Primary memory evidence · QAR V91, JSONL, Docker EngineCore, `gpu_worker.py`, `extensible_kv_cache.py` · [vLLM KV manager](https://docs.vllm.ai/en/v0.33.0/api/vllm/v1/core/kv_cache_manager/).

Has anyone reproduced this MTP trade-off on SM120? I would particularly welcome results with the same input and output lengths, the model revision, the final KV allocation, and both timing windows. Has anyone measured retrieval accuracy near one million tokens with NVFP4 KV and BF16 recurrent state?

[Official Qwen4 serving guide](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) · [Qwen4 architecture and KV memory](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)

[↑ Contents](#contents)

