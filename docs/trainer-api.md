# Laminar Trainer API and Service Design

English | [简体中文](trainer-api-cn.md)

Laminar provides a standalone Trainer Service. The Megatron backend is implemented, and the veOmni backend is planned.

The standalone trainer runs without verl. Existing Laminar recipes still use verl. To try the service directly, see the [one-GPU example](#run).

## 1. Public API

### 1.1 Training methods

Each method returns a `TrainerFuture[T]` immediately. Use `future.result()` in synchronous code or `await future` in asynchronous code to get the result of type `T`. The service executes requests in submission order, even if you submit several before waiting for a result.

| Method | What the trainer does | Result type `T` |
| --- | --- | --- |
| `forward(batch, loss_fn, **kwargs)` | Compute token log probabilities and loss metrics without computing or changing gradients. | `ForwardBackwardOutput` |
| `forward_backward(batch, loss_fn, **kwargs)` | Compute the same outputs as `forward` and add this batch's gradients to the accumulated gradients. | `ForwardBackwardOutput` |
| `optim_step(optim_params=None)` | Apply the accumulated gradients once, then clear them. Fails if no gradients have accumulated. | `OptimStepResponse` |
| `train_step(batch, loss_fn, optim_params=None, **kwargs)` | Discard any accumulated gradients, run forward and backward passes on `batch`, take one optimizer step, then clear the gradients. | `TrainStepOutput` |
| `save_checkpoint(global_step)` | Save a checkpoint under the recipe's nonnegative integer `global_step`. Fails if gradients are still accumulated. | `SaveWeightsResponse` |

Suppose you start with no accumulated gradients and call `forward_backward(A, "ppo")`.

- `forward_backward(B, "ppo")` followed by `optim_step()` updates the model using A and B.
- `train_step(B, "ppo")` discards the gradients from A and updates the model using only B.

### 1.2 Batch fields

Pass a [`NeoTensorDict`](../src/laminar/data/neoproto.py) as `batch`. This `NeoProto` subclass maps field names to tensor references. At client startup, import `initialize_storage` and `NeoTensorDict` from `laminar.data` and call `initialize_storage()` before creating any references (see [storage configuration](#tensor-storage)). To create a batch of `B` samples, pass a flat `TensorDict` with `batch_size=[B]` to `NeoTensorDict.from_tensordict(data)`. Call `to_local()` or `materialize()` to read the referenced tensors into a local `TensorDict`.

Each row contains one sequence of length `S`, including padding. The last `R` columns of `input_ids` form the response window (`0 < R <= S`). The following fields apply to `forward`, `forward_backward`, and `train_step`.

| Field | Shape | Meaning |
| --- | --- | --- |
| `input_ids` | `[B, S]` | Required. Token IDs for the prompt and response, stored as `int32` or `int64`. |
| `response_mask` | `[B, R]` | Required. Selects tokens for the loss. Each selected token must be unpadded and have at least one preceding non-padding token. |
| `attention_mask` | `[B, S]` | Marks real tokens as 1 and padding as 0. If omitted, all positions count as real tokens. |
| `position_ids` | `[B, S]` | Use `int32` or `int64`. Real tokens in each row must be numbered consecutively from zero. The trainer generates these positions if omitted. |

Both masks accept only 0 and 1, including boolean equivalents. For tool output in the response window, set `attention_mask` to 1 and `response_mask` to 0. The model uses these tokens as context and excludes them from the loss. `forward` and `forward_backward` still return their log probabilities.

### 1.3 Loss functions and learning rate

`loss_fn` selects a [predefined loss](../src/laminar/trainer/losses.py). `"ppo"` and `"gspo"` are supported when optimizing the policy network.

| `loss_fn` | Additional required batch fields | Optional batch field | Computation |
| --- | --- | --- | --- |
| `"cross_entropy"` | None | `weights` | Negative log probability of each target token. |
| `"ppo"` | `old_log_probs`, `advantages` | `rollout_is_weights` | For each selected token, divide its current probability by its probability under the old policy. |
| `"gspo"` | `old_log_probs`, `advantages` | `rollout_is_weights` | Use one ratio per sequence, computed as `exp(mean(logprobs - old_log_probs))` over selected tokens. |

All additional fields have shape `[B, R]`. Optional weights multiply each selected token's loss before the trainer sums the losses.

PPO clamps each token's log probability difference to `[-20, 20]` before exponentiation. For GSPO, let `mean_delta` be the mean difference over selected tokens in one row, detached from the gradient graph. The trainer computes `(logprobs - logprobs.detach() + mean_delta).clamp_max(10).exp()`. Tokens in the row share the same ratio, but each token's gradient flows only through its own log probability.

For PPO and GSPO, the recipe computes `advantages`. To populate `old_log_probs` before the first update, call `forward` with `"cross_entropy"` and reuse the returned storage reference.

```python
result = await trainer.forward(batch, loss_fn="cross_entropy")
batch["old_log_probs"] = result.loss_fn_outputs["logprobs"]
```

Assigning the reference shares the stored tensors; it does not copy them. Wait for every request using `old_log_probs` before calling `delete_data()` on `batch` or `result.loss_fn_outputs`: both reference the same blocks.

Pass these options to `forward`, `forward_backward`, or `train_step` as keyword arguments. The trainer validates every supplied option and ignores valid options that do not apply to the selected loss. Numeric values must be finite. Unknown names, strings and booleans are rejected.

| Keyword | Applies to | Default and effect |
| --- | --- | --- |
| `temperature` | All three losses | Divide logits by this positive value in FP32 before computing log probabilities. Defaults to `1.0`. |
| `clip_ratio` | PPO and GSPO | Set both clipping widths to this nonnegative value. The default `0.2` gives the interval `[0.8, 1.2]`. |
| `clip_ratio_low`, `clip_ratio_high` | PPO and GSPO | Override either nonnegative width in `[1 - low, 1 + high]`. Omit a width or pass `None` to use `clip_ratio` on that side. |
| `clip_ratio_c` | PPO | Set the dual-clip bound for tokens with negative advantages. Defaults to `3.0` and must exceed 1. |

For example, use asymmetric clipping (`[0.9, 1.2]`) for PPO and set the learning rate to `5e-7` for one update.

```python
out = await trainer.forward_backward(batch, "ppo", clip_ratio_low=0.1, clip_ratio_high=0.2)
update = await trainer.optim_step(optim_params={"lr": 5e-7})
```

Megatron manages the optimizer. The recipe schedules the learning rate by passing `optim_params={"lr": lr}` to `optim_step` or `train_step`. Megatron accepts only `lr` in this dictionary. It must be finite and nonnegative. Omitting it restores the worker's `--lr` value (default `1e-6`).

### 1.4 Results

[`api.py`](../src/laminar/trainer/api.py) defines the future and result types as Python protocols. The Megatron backend returns the following values.

| Result type | Fields |
| --- | --- |
| `ForwardBackwardOutput` | `loss_fn_output_type` equals the requested loss name. `loss_fn_outputs` is a `NeoTensorDict` with one field, `logprobs`, of shape `[B, R]` in input row order. `metrics` covers this request only. |
| [`OptimStepResponse`](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/optimstepresponse/) | `metrics` contains the learning rate (`lr`), gradient norm (`grad_norm`), and `skipped_iter` (`1.0` if the optimizer skipped the update, `0.0` otherwise). |
| `TrainStepOutput` | `metrics` combines the batch and optimizer metrics. `skipped_iter` is also available as a boolean. This call returns no token log probabilities. |
| [`SaveWeightsResponse`](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/saveweightsresponse/) | `path` points to the saved checkpoint directory. `type` is `"save_weights"`. |

Column `j` of `logprobs` scores the token at `input_ids[:, S - R + j]` given its preceding context. Padding and tokens without preceding context receive zero. To read the tensor locally, use `result.loss_fn_outputs.to_local()["logprobs"]`.

`metrics["tokens"]` counts positions selected by `response_mask`. `metrics["loss"]` is the sum of the weighted token losses divided by this count. With no selected tokens, `forward` and `forward_backward` report zero loss.

PPO and GSPO report three more metrics over the selected tokens.

- `actor/ppo_kl` averages `old_log_probs - logprobs`. PPO clamps each difference to `[-20, 20]` first.
- `actor/pg_clipfrac` is the fraction of tokens for which ratio clipping increases the loss.
- `actor/pg_clipfrac_lower` is the fraction of tokens affected by PPO's dual clipping. It is zero for GSPO.

**Planned Tinker integration.** The recipe will convert `batch.to_local()` to Tinker's [`list[Datum]`](https://tinker-docs.thinkingmachines.ai/tinker/losses/) before submission. After the future resolves, it will group the [per-sample outputs](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/forwardbackwardoutput/) by field name and store them in a `NeoTensorDict`. A native future can serve as `TrainerFuture[T]` if both `.result(timeout=...)` and `await` yield `T`.

## 2. Trainer Service

### 2.1 Processes and communication

Each Trainer Service runs one HTTP server process and one worker group launched by `torchrun`. The service has a single training session that lasts for its lifetime. The recipe submits all requests through one `TrainerClient`.

```mermaid
flowchart LR
    subgraph Service["Trainer Service"]
        H["HTTP Server<br/>asyncio.Queue"]
        subgraph Workers["Trainer Workers"]
            R["Global Rank 0"] -->|"Broadcast commands and metadata over Gloo"| W["Other workers"]
            W -->|"Output references and metrics"| R
        end
        R -->|"Long poll /internal/next"| H
        H -->|"Command or idle signal"| R
        R -->|"Return result or error via /internal/result"| H
    end
    C["Laminar Client"] <-->|"HTTP"| H
    C <-->|"Write inputs and read outputs"| S[("Tensor stores")]
    Workers <-->|"Read and write tensors"| S
```

The client and workers read and write tensor data directly through their configured storage backends. HTTP carries commands, tensor references, scalar arguments, metrics, and errors. References identify the store by ID, not by endpoint. The HTTP server does not configure or connect to the tensor stores.

1. The [client](../src/laminar/trainer/client.py) takes a snapshot of the batch references at call time. Its submission thread sends `POST /requests`. The [server](../src/laminar/trainer/server.py) enqueues the request in a FIFO `asyncio.Queue` and returns HTTP 202 with a `request_id`. The client can now submit the next request while a separate thread waits on `GET /results/{request_id}`.
2. **Only global rank 0 polls for commands.** It calls `POST /internal/next` and broadcasts the command, arguments, and full batch metadata to every worker using [`broadcast_object_list`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/distributed/distributed_c10d.py#L3925-L3966). This broadcast uses host memory and Gloo. Megatron uses NCCL for model communication.
3. After execution, rank 0 gathers the workers' replies over Gloo and posts the result or error to `/internal/result` with the same `request_id`. The server returns that reply to the client, which resolves the corresponding future. Rank 0 polls for the next command only after the current request succeeds.

### 2.2 How workers consume a request

Each [worker](../src/laminar/trainer/worker.py) iterates directly over `RequestDataset`. Each iteration yields the same command on every rank. The worker executes `optim_step` and `save_checkpoint` without loading a batch.

For `forward`, `forward_backward`, and `train_step`, the worker creates an inner iterator for that request only.

1. **Split by data-parallel rank.** For a batch of `B` rows and `D` data-parallel (DP) ranks, each rank selects a contiguous slice of `B / D` rows from the metadata. `B` must be positive and divisible by `D`.
2. **Read the local shard before starting the model schedule.** The worker calls `to_local()` on its DP shard, reads each referenced block once per field, and splits the resulting tensors into micro-batches of up to `--micro-batch-size` rows. Megatron runs a smaller final micro-batch in a separate schedule call within the same request.
3. **Combine results.** For `forward` and `forward_backward`, one worker per DP shard writes its log probabilities to storage. Rank 0 concatenates the references in DP rank order to restore the input row order. For `train_step`, workers update the model once and return only metrics and the skip flag.

Workers synchronize storage errors over Gloo before entering the model schedule. With pipeline or expert parallelism, they also validate all micro-batches, including the tail, before scheduling. Intermediate GPT stages that use RoPE or YaRN and only consume incoming activations read the tensor shape from reference metadata without loading token or loss data.

### 2.3 Model loading and gradient normalization

On a fresh start, Megatron-Bridge's [`AutoBridge`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/v0.6.2/src/megatron/bridge/models/conversion/auto_bridge.py#L573-L629) reads the Hugging Face (HF) configuration and weights from `--model-path`. Megatron-Core handles distributed training, optimizer updates, and checkpoints.

The [Megatron engine](../src/laminar/trainer/backends/megatron/engine.py) uses the model's existing LM head to compute logits. On the last pipeline stage it negates `vocab_parallel_cross_entropy` to obtain target-token log probabilities, [aligns them with the response window](../src/laminar/trainer/tokens.py), and computes the loss. PPO and GSPO update the policy network. The backend has no value head for training a critic.

The trainer sums token losses before backpropagation. At the optimizer step, it divides the accumulated gradients by the total number of selected tokens across all contributing requests and DP ranks (`token-mean`). For example, if A contributes 10 tokens and B contributes 30, `optim_step()` divides the combined gradients by 40. An update with zero selected tokens fails.

### 2.4 One RL training iteration

Suppose the recipe collects 128 trajectories and updates the model every 32 trajectories. One recipe `global_step` then includes four optimizer steps.

1. The recipe computes advantages from rollout rewards and masks, then builds a batch with `input_ids`, `response_mask`, and `advantages`.
2. Before the first update, the recipe calls `forward(batch, "cross_entropy")` once on all 128 rows. Megatron runs with [`forward_only=True`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.19.2/megatron/rl/rl_utils.py#L1449-L1527). The recipe assigns the returned `logprobs` reference to `batch["old_log_probs"]`.
3. For rollout correction, the recipe reads the scores with `result.loss_fn_outputs.to_local()["logprobs"]` and compares them with the rollout engine's `rollout_log_probs`. It writes the resulting `rollout_is_weights` and updated `response_mask` to storage and attaches both references to the batch. Skip this step if correction is disabled.
4. The recipe calls `train_step` once per **mini-batch** of 32 rows. Each call uses its slice of the original `old_log_probs` and recomputes current log probabilities with the latest model weights. After the last request using those scores finishes, the training loop calls `result.loss_fn_outputs.delete_data()`.

With four DP ranks and `--micro-batch-size 2`, each rank processes eight rows in four **micro-batches**. The four ranks together perform one optimizer step for the 32 rows.

For a schedule that advances once per `global_step`, the recipe passes the same `optim_params={"lr": lr}` to all four calls and advances the scheduler after the fourth update.

### 2.5 Saving and resuming

Call `save_checkpoint(global_step)` when there are no pending gradients. For example, `trainer.save_checkpoint(4).result().path` returns `<checkpoint-dir>/global_step_4`. The distributed checkpoint contains the model weights, per-rank random number generator states, recipe `global_step`, and count of successful optimizer steps. It also includes optimizer state after the first successful update.

Workers write to a temporary directory alongside the destination. Once all shards have been saved, rank 0 renames it atomically. Saving to an existing `global_step` directory fails. Choose a new step or a new checkpoint directory when rerunning the example. For multi-node training, every rank must see the same shared checkpoint directory at the same path. The tensor store does not carry checkpoints.

To resume, pass the returned directory to `--resume-from`. Keep the same worker count and `--tp`, `--pp`, `--cp`, and `--ep` settings. The worker reads the model architecture from `--model-path` and restores the weights from the checkpoint. The recipe saves and restores its own scheduler state and data loading progress at the same `global_step`.

### 2.6 Timeouts and failures

The client opens one `GET /results/{request_id}` per request. While waiting, the server sends a newline every 15 seconds. Each heartbeat resets the 60-second read timeout, so a training step can take many minutes. The client's configured HTTP timeout still applies to submission and connection setup.

| Timeout | What happens when it expires |
| --- | --- |
| Server `--poll-seconds` (default 10 seconds, `0 < value < 60`) | If the queue is empty, rank 0 broadcasts an idle signal and polls again. The session and gradients stay unchanged. |
| `future.result(timeout=...)` | The caller gets a `TimeoutError`. The request can still complete. Wait on the same future again to get its result. |
| Server `--worker-timeout` (default 1,800 seconds) | The server aborts the session if it receives no result within this time, measured from when the request reaches the front of the queue. This includes time spent waiting for a worker to pick it up. |
| Worker `--distributed-timeout` (default 1,800 seconds) | Gloo and NCCL use this limit for distributed operations. Set it separately from the server's overall deadline. |

Rank 0 allows 90 seconds to read `/internal/next`. If it cannot establish a connection, it retries up to three times with backoff. It never replays a poll after losing a response because the server may already have dequeued the command.

A local JSON encoding error or an HTTP 422 rejection before enqueueing fails only that request. A worker error aborts the session. The failed request and all requests queued behind it report errors through their futures. The server rejects further submissions.

If a result connection fails or stays silent for 60 seconds, the client fails that future and subsequent requests. It never retries an update automatically. If you cannot tell whether an update took effect, restart the service and resume from the latest successful checkpoint.

<a id="run"></a>

## 3. Run the Trainer Service with Megatron on one GPU

### 3.1 Launch the service and client

On Linux with CUDA, run `uv sync --locked --extra megatron --extra dev` from the repository root. For a standalone trainer environment, you can add `--no-install-package verl`. Open three terminals in the repository root and run `source .venv/bin/activate` in each.

For a separate client or HTTP server environment, run `uv sync --locked --extra trainer --no-install-package verl`. The `megatron` extra already includes `trainer`.

**Terminal 1 — HTTP server.** Start one server process.

```bash
python -m laminar.trainer.server --port 8080
```

**Terminals 2 and 3 — tensor storage.** For this single-container example, run the following command in both the worker and client terminals. Their processes must see the same local path. The HTTP server does not need this variable. Use a fresh `namespace` for each run.

```bash
export LAMINAR_TENSOR_STORE='{"namespace":"trainer-demo","write_store":"local","stores":{"local":{"backend":"file","root":"/tmp/laminar/tensors"}}}'
```

**Terminal 2 — Megatron worker.** Set `MODEL_PATH` to a local HF text model directory supported by Megatron-Bridge. Choose a model that fits on one GPU with its gradients and optimizer state. The default backend is `megatron`. The worker CLI initializes tensor storage automatically on each rank.

```bash
torchrun --standalone --nproc-per-node=1 -m laminar.trainer.worker \
  --backend megatron \
  --url http://127.0.0.1:8080 --model-path "$MODEL_PATH" \
  --checkpoint-dir /tmp/laminar/checkpoints \
  --micro-batch-size 1 --lr 1e-6
```

**Terminal 3 — Python client.** Run the following code in Python. It scores the last two tokens of each sequence, uses those scores as `old_log_probs` for one GSPO update, and saves a checkpoint.

```python
import torch
from tensordict import TensorDict

from laminar.data import NeoTensorDict, initialize_storage
from laminar.trainer import TrainerClient

initialize_storage()
data = TensorDict(
    {
        "input_ids": torch.tensor([[1, 2, 3, 4], [1, 5, 6, 7]]),
        "response_mask": torch.ones(2, 2, dtype=torch.bool),
        "advantages": torch.tensor([[1.0, 1.0], [-1.0, -1.0]]),
    },
    batch_size=[2],
)
batch = NeoTensorDict.from_tensordict(data)
with TrainerClient("http://127.0.0.1:8080") as trainer:
    old = trainer.forward(batch, "cross_entropy").result()
    batch["old_log_probs"] = old.loss_fn_outputs["logprobs"]
    step = trainer.train_step(batch, "gspo", optim_params={"lr": 1e-6}).result()
    print(step.metrics)
    print(trainer.save_checkpoint(1).result().path)
batch.delete_data()  # Includes the referenced old_log_probs blocks.
```

**Storage cleanup.** The training loop explicitly calls `delete_data()` after the last request and local reader using the data have finished. The operation deletes every complete KV block referenced by the batch, including assigned fields and blocks referenced by only part of a slice. It invalidates other references to those blocks. Slicing, concatenating, and loading metadata do not copy or delete data. Workers do not delete inputs after individual requests. In the example, `batch.delete_data()` also deletes the `old_log_probs` blocks. If you call `forward_backward` only to accumulate gradients, delete `out.loss_fn_outputs` with `delete_data()` once you no longer need the scores.

Rank 0 deletes undelivered outputs if the server explicitly rejects the result. If an acknowledgement is lost, the client may already have received the references. Clean up leftover blocks for a run only after all writers and readers have stopped.

### 3.2 Megatron settings and limits

- **Inputs.** The backend uses BF16 and dense causal attention. It supports left and right padding. Packed independent sequences and multimodal position IDs are unsupported.
- **Parallelism.** `--tp`, `--pp`, `--cp`, and `--ep` set the tensor, pipeline, context, and expert parallel sizes. Each defaults to 1.
- **Padding.** With `--pp 1 --ep 1`, Megatron trims each micro-batch to the longest real sequence, rounded up for tensor and context parallelism. Other layouts keep the padded width. Group rows by length in the recipe before submission if needed.
- **Recomputation.** Off by default. Use `--recompute-granularity selective` or `--recompute-granularity full --recompute-method uniform --recompute-num-layers N`. For full recomputation, `uniform` groups layers in blocks of `N`, while `block` recomputes the first `N` layers per pipeline stage. `N` must be positive.
- **Optimizer.** Megatron uses AdamW with `--weight-decay 0.01`, `--adam-beta1 0.9`, `--adam-beta2 0.999` and `--adam-eps 1e-8`. The startup values also apply after restoring optimizer state. `--clip-grad 1.0` clips the global gradient norm. Set it to `0` to disable clipping.
- **Randomness.** `--seed` defaults to `1234`. Resuming restores each rank's saved random number generator states.
- **MoE.** The trainer disables router auxiliary losses and z-loss and freezes existing expert biases so padding cannot change them. Router replay and virtual pipeline parallelism are unsupported.
- **Multiple hosts.** The server binds to `127.0.0.1` by default. On a trusted network, set `--host` to a server interface reachable by the workers and client. Use that server's URL for the worker's `--url` and the `TrainerClient` constructor. Set the same `LAMINAR_TRAINER_TOKEN` on the server, the client, and every worker. Use the [Kvrocks example](#tensor-storage) to move tensors without a shared filesystem. Share the checkpoint directory across worker ranks separately.

The client and worker routes share a single token. Anyone with that token can access both sets of routes. The server logs a warning if you bind to a non-loopback address without setting the token.

<a id="tensor-storage"></a>

### 3.3 Configure tensor storage across Pods

`LAMINAR_TENSOR_STORE` is a JSON object. Use the same job-specific `namespace` and the same `stores` mapping on the client and every worker. Namespaces and store IDs are 1–80 characters long and may contain ASCII letters, digits, underscores, and hyphens. Each process selects its own `write_store`, which must name an entry in `stores`. Writes go to that store; reads and deletes follow the store ID in each reference.

Set `backend` to `file` with a `root` path, as in the [single-container example](#run), or to `kvrocks` with a `url`, as below. Use `redis://` for a plain connection or `rediss://` for TLS. Do not include a query string or fragment in the URL.

Optional top-level `chunk_bytes` sets the target chunk size in bytes (1 byte to 64 MiB; default: 4 MiB). Optional top-level `ttl_seconds` is a positive integer. Omit it if any store uses `file`. There is no expiry by default. If you set a TTL, make it longer than the job's hard lifetime so blocks do not expire while a reader can still use them.

`max_materialize_bytes` bounds the tensor payload size of one materialization (default: 512 MiB per process). The worker materializes its local DP shard before scheduling; split oversized requests or set a limit appropriate for the host memory budget. This is not a store-wide disk quota or a bound on total process memory.

Install the `kvrocks` extra in the client and worker environments: add `--extra kvrocks` to the corresponding `uv sync` commands above. The HTTP server does not need it.

For example, run two independent [standalone Apache Kvrocks instances](https://github.com/apache/kvrocks#quick-start) in separate Pods on different nodes. Configure each instance's data directory (`dir`) on its own node-local disk, and give each Pod a distinct, stable address (for example, a Kubernetes Service per instance). Do not put both behind one load-balanced address: a given store ID must always resolve to the same instance.

Set this configuration in the recipe Pod and on the node A worker launcher:

```bash
export LAMINAR_TENSOR_STORE='{
  "namespace": "trainer-job-42",
  "write_store": "node-a",
  "stores": {
    "node-a": {"backend": "kvrocks", "url": "redis://kvrocks-a.training.svc.cluster.local:6666"},
    "node-b": {"backend": "kvrocks", "url": "redis://kvrocks-b.training.svc.cluster.local:6666"}
  }
}'
```

On the node B worker launcher, use the same JSON with `"write_store": "node-b"`. Substitute your own service addresses; both instances must be reachable from the recipe and all workers on a trusted network. Client input blocks go to `node-a`. A worker on node B writes output blocks to `node-b`, and the client reads each output block from its referenced store. No shared filesystem is needed for tensor traffic. The distributed checkpoint still needs a shared path across worker ranks.

### 3.4 Tests

```bash
python -m pytest -q tests/test_data_neoproto_on_cpu.py tests/test_trainer*_on_cpu.py
torchrun --standalone --nproc-per-node=1 -m pytest -q tests/test_trainer_megatron_on_gpu.py
```

The CPU tests use a live HTTP server, two Gloo processes and a small PyTorch model to check request ordering, gradient accumulation and failure handling. The single-GPU test compares HF and Megatron log probabilities on a small Llama model and checks checkpoint recovery. Run with `--nproc-per-node=2` to test DP, TP, PP, CP and MoE EP separately. The EP case uses Qwen3 MoE. These tests do not measure peak memory use or throughput.

Keep CPU integration tests enabled by setting `LAMINAR_TEST_KVROCKS_URLS` to a JSON list of two independent test endpoints and installing `--extra kvrocks`. Without this variable, only the Kvrocks variant is skipped.

## 4. Add a training backend

The [worker](../src/laminar/trainer/worker.py) discovers packages under [`src/laminar/trainer/backends/`](../src/laminar/trainer/backends/). To add veOmni, create `backends/veomni/__init__.py` and expose two functions.

- `add_arguments(parser)` defines the backend's command-line options. The shared worker already handles `--backend`, `--url`, and `--micro-batch-size`, and initializes tensor storage from `LAMINAR_TENSOR_STORE`.
- `build_engine(**kwargs)` receives the backend-specific arguments, initializes the default distributed process group, and returns an object implementing `worker.Engine`.

The shared worker handles HTTP, batching, and result aggregation. The engine can reuse [`prepare_tokens`](../src/laminar/trainer/tokens.py) for token alignment and [`compute_loss`](../src/laminar/trainer/losses.py) for the three losses.

| Member | Required behavior |
| --- | --- |
| `dp_rank`, `dp_size` | Identify the worker's DP shard and the total number of shards. |
| `run(batches, count, loss_fn, *, forward_only, return_logprobs=True, **kwargs)` | Consume exactly `count` micro-batches. Preserve existing gradients when `forward_only=True` and accumulate gradients otherwise. Only retain token scores when `return_logprobs=True`. |
| `zero_grad()` | Clear accumulated gradients and the selected-token count. |
| `step(optim_params)` | Normalize gradients, attempt one optimizer update, clear the accumulators, and return metrics including `skipped_iter`. |
| `save_checkpoint(global_step)` | Save the trainer state and return the checkpoint path. |

For each `run` call, exactly one rank per DP shard returns nonempty metric sums. It returns `(logprobs, sums)` for `forward` and `forward_backward`. For `train_step`, the worker passes `return_logprobs=False` and that rank returns `(None, sums)`. All other ranks return `(None, {})`.

- `logprobs` has shape `[rows_consumed, R]`, in input order and aligned with the response window.
- `sums` contains the selected-token count (`tokens`), summed loss (`loss`), and any other metric sums. The worker adds these across micro-batches and DP shards, then divides each metric except `tokens` by `max(tokens, 1)`.

For backends that use pipeline or expert parallelism, expose `pipeline_parallel_size` or `expert_parallel_size` to enable input checks across workers before scheduling. Set `shape_only=True` only on stages that need just the `input_ids` dimensions. Those stages receive a meta tensor with no token data.

See Megatron's [engine](../src/laminar/trainer/backends/megatron/engine.py) and [initialization and checkpoint code](../src/laminar/trainer/backends/megatron/setup.py) for an implementation. Once the veOmni package exists, run `python -m laminar.trainer.worker --backend veomni --help` to check its options.
