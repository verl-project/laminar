# Laminar Trainer API 与服务设计

[English](trainer-api.md) | 简体中文

Laminar 提供独立的 Trainer Service。Megatron 后端已实现，veOmni 后端计划后续接入。

独立的 Trainer 可以脱离 verl 运行。Laminar 现有的 recipe 仍依赖 verl。可通过[单卡示例](#run)直接试用 Trainer Service。

## 1. 公共 API

### 1.1 训练接口

每个方法都会立即返回一个 `TrainerFuture[T]`。同步代码通过 `future.result()` 获取类型为 `T` 的结果，异步代码使用 `await future`。即使调用方连续提交多个请求后才等待结果，服务仍按提交顺序执行。

| 方法 | Trainer 执行的操作 | 结果类型 `T` |
| --- | --- | --- |
| `forward(batch, loss_fn, **kwargs)` | 计算 token 的对数概率和损失指标，不计算梯度，也不改变已累积的梯度。 | `ForwardBackwardOutput` |
| `forward_backward(batch, loss_fn, **kwargs)` | 计算与 `forward` 相同的输出，并将本批次的梯度累加到已有梯度上。 | `ForwardBackwardOutput` |
| `optim_step(optim_params=None)` | 用已累积的梯度执行一次优化器更新，随后清空梯度。如果没有累积梯度，请求会失败。 | `OptimStepResponse` |
| `train_step(batch, loss_fn, optim_params=None, **kwargs)` | 先丢弃已累积的梯度，再对整个 `batch` 执行前向计算、反向传播和一次优化器更新，最后清空梯度。 | `TrainStepOutput` |
| `save_checkpoint(global_step)` | 按 recipe 提供的非负整数 `global_step` 保存检查点。如果仍有未用于更新的累积梯度，请求会失败。 | `SaveWeightsResponse` |

假设初始时没有累积梯度，先调用 `forward_backward(A, "ppo")`。

- 接着调用 `forward_backward(B, "ppo")` 和 `optim_step()`，Trainer 会用 A 和 B 的梯度共同更新模型。
- 如果接着调用 `train_step(B, "ppo")`，Trainer 会丢弃 A 的梯度，只用 B 的梯度更新模型。

### 1.2 Batch 字段

`batch` 的类型是 [`NeoTensorDict`](../src/laminar/data/neoproto.py)。它继承自 `NeoProto`，按字段名保存张量引用。客户端启动时，从 `laminar.data` 导入 `initialize_storage` 和 `NeoTensorDict`，并在创建任何引用前调用 `initialize_storage()`（参见[存储配置](#tensor-storage)）。要创建包含 `B` 条样本的 batch，先准备一个 `batch_size=[B]`、字段不嵌套的 `TensorDict`，再调用 `NeoTensorDict.from_tensordict(data)`。调用 `to_local()` 或 `materialize()` 可将引用指向的张量读入本地 `TensorDict`。

每行是一条序列，含填充位置在内的长度为 `S`。`input_ids` 的最后 `R` 列构成回复窗口（`0 < R <= S`）。以下字段适用于 `forward`、`forward_backward` 和 `train_step`。

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `input_ids` | `[B, S]` | 必填。提示词和回复的 token ID，类型为 `int32` 或 `int64`。 |
| `response_mask` | `[B, R]` | 必填。选出参与损失计算的 token。每个被选中的 token 都必须是非填充 token，且前面至少有一个非填充 token。 |
| `attention_mask` | `[B, S]` | 真实 token 标为 1，填充位置标为 0。省略时，所有位置都视为真实 token。 |
| `position_ids` | `[B, S]` | 类型为 `int32` 或 `int64`。每行的真实 token 必须从 0 开始连续编号。省略时 Trainer 自动生成这些位置编号。 |

两个 mask 的值只能是 0 或 1，也可以使用对应的布尔值。对于回复窗口内的工具输出，将对应的 `attention_mask` 设为 1、`response_mask` 设为 0。模型将这些 token 作为上下文，计算损失时忽略它们。`forward` 和 `forward_backward` 仍会返回它们的对数概率。

### 1.3 损失函数与学习率

用 `loss_fn` 选择[预定义损失函数](../src/laminar/trainer/losses.py)。优化策略网络时支持 `"ppo"` 和 `"gspo"`。

| `loss_fn` | 额外必填的 batch 字段 | 可选的 batch 字段 | 计算方式 |
| --- | --- | --- | --- |
| `"cross_entropy"` | 无 | `weights` | 取每个目标 token 的负对数概率。 |
| `"ppo"` | `old_log_probs`、`advantages` | `rollout_is_weights` | 对每个选中的 token，用当前策略下的概率除以旧策略下的概率，得到该 token 的概率比。 |
| `"gspo"` | `old_log_probs`、`advantages` | `rollout_is_weights` | 每条序列共用一个概率比，对该序列中选中的 token 计算 `exp(mean(logprobs - old_log_probs))`。 |

表中额外字段的形状均为 `[B, R]`。如果提供了权重，Trainer 先将每个选中 token 的损失乘以对应权重，再求和。

PPO 在取指数前将每个 token 的对数概率差限制在 `[-20, 20]` 内。GSPO 对每行选中 token 的对数概率差求均值 `mean_delta`，并对该均值停止梯度传播。Trainer 计算 `(logprobs - logprobs.detach() + mean_delta).clamp_max(10).exp()`。同一行的 token 共用一个概率比，但每个 token 的梯度只通过它自身的对数概率回传。

使用 PPO 或 GSPO 时，由 recipe 计算 `advantages`。第一次更新前，调用 `forward` 并指定 `"cross_entropy"`，将返回的存储引用直接赋给 `old_log_probs`。

```python
result = await trainer.forward(batch, loss_fn="cross_entropy")
batch["old_log_probs"] = result.loss_fn_outputs["logprobs"]
```

赋值只是让 `batch` 借用这些张量，不会转移所有权。保留 `result.loss_fn_outputs`，等所有使用 `old_log_probs` 的请求完成后，再调用 `result.loss_fn_outputs.release()`。`batch.release()` 不会删除借用的张量。

以下选项作为关键字参数传给 `forward`、`forward_backward` 或 `train_step`。Trainer 检查所有传入的选项，并忽略当前损失函数用不到的合法选项。数值必须有限。未知参数名、字符串和布尔值都会被拒绝。

| 关键字参数 | 适用范围 | 默认值与作用 |
| --- | --- | --- |
| `temperature` | 三种损失函数 | 计算对数概率前，在 FP32 下将 logits 除以该正数。默认为 `1.0`。 |
| `clip_ratio` | PPO 和 GSPO | 同时设置概率比的上下裁剪宽度，必须非负。默认为 `0.2`，对应区间 `[0.8, 1.2]`。 |
| `clip_ratio_low`、`clip_ratio_high` | PPO 和 GSPO | 分别覆盖裁剪区间 `[1 - low, 1 + high]` 两侧的非负宽度。省略某一侧或传入 `None` 时，该侧使用 `clip_ratio`。 |
| `clip_ratio_c` | PPO | 设置优势值为负的 token 所用的双重裁剪（dual-clip）上限。默认为 `3.0`，必须大于 1。 |

下面的例子对 PPO 使用非对称裁剪区间 `[0.9, 1.2]`，并将本次更新的学习率设为 `5e-7`。

```python
out = await trainer.forward_backward(batch, "ppo", clip_ratio_low=0.1, clip_ratio_high=0.2)
update = await trainer.optim_step(optim_params={"lr": 5e-7})
```

Megatron 管理优化器。recipe 负责学习率调度，在调用 `optim_step` 或 `train_step` 时传入 `optim_params={"lr": lr}`。Megatron 只允许在该字典中设置 `lr`，其值必须有限且非负。省略时，本次更新使用 Worker 启动时的 `--lr` 值（默认为 `1e-6`）。

### 1.4 返回值

[`api.py`](../src/laminar/trainer/api.py) 使用 Python 协议定义 Future 和结果类型。下表列出 Megatron 后端的返回值。

| 结果类型 | 字段及含义 |
| --- | --- |
| `ForwardBackwardOutput` | `loss_fn_output_type` 等于请求中的损失函数名。`loss_fn_outputs` 是一个 `NeoTensorDict`，仅含 `logprobs` 字段，形状为 `[B, R]`，行序与输入一致。`metrics` 只统计本次请求。 |
| [`OptimStepResponse`](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/optimstepresponse/) | `metrics` 包含学习率（`lr`）、梯度范数（`grad_norm`）和 `skipped_iter`（优化器跳过本次更新时为 `1.0`，否则为 `0.0`）。 |
| `TrainStepOutput` | `metrics` 包含本批次的指标和优化器指标。结果还单独提供布尔字段 `skipped_iter`。此调用不返回 token 的对数概率。 |
| [`SaveWeightsResponse`](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/saveweightsresponse/) | `path` 指向已保存的检查点目录。`type` 为 `"save_weights"`。 |

`logprobs` 的第 `j` 列是给定前文时 `input_ids[:, S - R + j]` 中各 token 的对数概率。填充位置和没有前文的 token 对应的返回值为零。调用 `result.loss_fn_outputs.to_local()["logprobs"]` 可在本地读取该张量。

`metrics["tokens"]` 统计 `response_mask` 选中的 token 数。`metrics["loss"]` 等于选中 token 的加权损失之和除以该数量。如果没有选中任何 token，`forward` 和 `forward_backward` 返回的损失为零。

PPO 和 GSPO 还会对选中的 token 统计以下三个指标。

- `actor/ppo_kl` 是 `old_log_probs - logprobs` 的均值。PPO 在求均值前会将每个差值限制在 `[-20, 20]` 内。
- `actor/pg_clipfrac` 是裁剪概率比后损失增大的 token 所占的比例。
- `actor/pg_clipfrac_lower` 是受 PPO 双重裁剪影响的 token 所占的比例。GSPO 的该指标恒为零。

**Tinker 接入计划。** recipe 在提交请求前将 `batch.to_local()` 的结果转换为 Tinker 的 [`list[Datum]`](https://tinker-docs.thinkingmachines.ai/tinker/losses/)。Future 完成后，recipe 将[按样本返回的输出](https://tinker-docs.thinkingmachines.ai/tinker/api-reference/types/forwardbackwardoutput/)按字段名归集，存入 `NeoTensorDict`。如果使用 `.result(timeout=...)` 和 `await` 都能得到类型为 `T` 的结果，就可以直接将原生 Future 用作 `TrainerFuture[T]`。

## 2. Trainer Service

### 2.1 进程与通信

每个 Trainer Service 由一个独立的 HTTP Server 进程和一组通过 `torchrun` 启动的 Worker 组成。每个服务只有一个训练 session，生命周期与服务一致。recipe 通过同一个 `TrainerClient` 提交所有请求。

```mermaid
flowchart LR
    subgraph Service["Trainer Service"]
        H["HTTP Server<br/>asyncio.Queue"]
        subgraph Workers["Trainer Workers"]
            R["Global Rank 0"] -->|"通过 Gloo 广播指令和元数据"| W["其他 Worker"]
            W -->|"输出引用和指标"| R
        end
        R -->|"长轮询 /internal/next"| H
        H -->|"指令或空闲信号"| R
        R -->|"通过 /internal/result 回传结果或错误"| H
    end
    C["Laminar Client"] <-->|"HTTP"| H
    C <-->|"写入输入张量、读取输出张量"| S[("张量存储")]
    Workers <-->|"读写张量"| S
```

客户端和 Worker 直接通过各自配置的存储后端读写张量数据。HTTP 传输指令、张量引用、标量参数、指标和错误信息。引用用存储 ID 标识张量所在的存储实例，不包含连接地址。HTTP Server 不需要配置或连接张量存储。

1. [客户端](../src/laminar/trainer/client.py)在调用时复制一份 batch 中的引用，由提交线程发送 `POST /requests`。[服务端](../src/laminar/trainer/server.py)将请求放入先进先出（FIFO）的 `asyncio.Queue`，返回 HTTP 202 和 `request_id`。此时客户端就可以提交下一个请求，另一个线程通过 `GET /results/{request_id}` 等待结果。
2. **只有全局 rank 0 轮询服务端获取指令。** 它调用 `POST /internal/next`，再用 [`broadcast_object_list`](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/distributed/distributed_c10d.py#L3925-L3966) 将指令、参数和整批数据的元数据广播给所有 Worker。广播使用主机内存和 Gloo。Megatron 的模型训练通信使用 NCCL。
3. 请求执行完毕后，rank 0 通过 Gloo 收集各 Worker 的返回值，将结果或错误连同原 `request_id` 提交到 `/internal/result`。服务端将结果或错误返回给客户端，客户端据此完成对应的 Future。只有当前请求成功后，rank 0 才会继续拉取下一条指令。

### 2.2 Worker 如何处理请求

每个 [Worker](../src/laminar/trainer/worker.py) 都直接遍历 `RequestDataset`。每次迭代时，所有 rank 取得同一条指令。执行 `optim_step` 和 `save_checkpoint` 时无需加载 batch。

执行 `forward`、`forward_backward` 和 `train_step` 时，Worker 为当前请求单独创建一个内部迭代器。

1. **按数据并行 rank 切分。** 假设 batch 有 `B` 行，数据并行（DP）共有 `D` 个 rank。每个 DP rank 从元数据中选取自己负责的连续 `B / D` 行。`B` 必须是 `D` 的正整数倍。
2. **调度前读取本地分片。** Worker 对自己的 DP 分片调用 `to_local()`，同一字段的存储块只读一次，再把本地张量拆成最多 `--micro-batch-size` 行的 micro-batch。如果最后一个 micro-batch 较小，Megatron 会在同一请求内为它单独调用一次调度函数。
3. **合并结果。** 对于 `forward` 和 `forward_backward`，每个 DP 分片由一个 Worker 将对数概率写入存储。rank 0 按 DP rank 的顺序拼接引用，恢复输入的行序。对于 `train_step`，所有 Worker 共同执行一次参数更新，只返回指标和是否跳过更新的标志。

Worker 在进入模型调度前通过 Gloo 同步存储读取错误。开启流水线并行或专家并行时，也会在进入调度前检查所有 micro-batch，包括较小的最后一批。对于使用 RoPE 或 YaRN 且只需接收上一阶段激活值的 GPT 中间阶段，Worker 从引用的元数据中读取张量形状，不加载 token 或损失字段的数据。

### 2.3 模型加载与梯度归一化

首次启动时，Megatron-Bridge 的 [`AutoBridge`](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/v0.6.2/src/megatron/bridge/models/conversion/auto_bridge.py#L573-L629) 从 `--model-path` 读取 Hugging Face（HF）模型配置和权重。Megatron-Core 负责分布式训练、优化器更新和检查点管理。

[Megatron 引擎](../src/laminar/trainer/backends/megatron/engine.py)使用模型已有的 LM head 计算 logits。在流水线的最后一个阶段，引擎对 `vocab_parallel_cross_entropy` 的结果取负，得到目标 token 的对数概率，再[将其与回复窗口对齐](../src/laminar/trainer/tokens.py)并计算损失。PPO 和 GSPO 更新策略网络。该后端没有用于训练 critic 的 value head。

Trainer 先对各 token 的损失求和，再做反向传播。执行优化器更新时，将累积梯度除以参与本次更新的所有请求、所有 DP rank 选中的 token 总数（`token-mean`）。例如，A 选中 10 个 token，B 选中 30 个 token，`optim_step()` 就会将两者的累积梯度除以 40。如果本次更新选中的 token 总数为零，更新会失败。

### 2.4 一轮 RL 训练

假设 recipe 一次采样得到 128 条轨迹，每 32 条更新一次模型。此时 recipe 的一个 `global_step` 包含四次优化器更新。

1. recipe 根据 rollout 的奖励和掩码计算优势值，再用 `input_ids`、`response_mask` 和 `advantages` 构建 batch。
2. 第一次更新前，recipe 对全部 128 行数据调用一次 `forward(batch, "cross_entropy")`。Megatron 以 [`forward_only=True`](https://github.com/NVIDIA/Megatron-LM/blob/core_v0.19.2/megatron/rl/rl_utils.py#L1449-L1527) 执行前向计算。recipe 将返回的 `logprobs` 引用赋给 `batch["old_log_probs"]`。
3. 启用 rollout correction 时，recipe 用 `result.loss_fn_outputs.to_local()["logprobs"]` 读出对数概率，与 rollout 引擎返回的 `rollout_log_probs` 比较。recipe 将算出的 `rollout_is_weights` 和更新后的 `response_mask` 写入存储，再将两者的引用放入 batch。未启用校正时跳过这一步。
4. recipe 将 batch 切成每批 32 行的 **mini-batch**，每个 mini-batch 调用一次 `train_step`。每次调用都取用第一次更新前算出的 `old_log_probs` 中对应的行，并用最新的模型权重重算当前的对数概率。最后一个使用这些分数的请求完成后，recipe 释放原始的 `result.loss_fn_outputs`。

如果有四个 DP rank，且设置了 `--micro-batch-size 2`，每个 rank 分四个 **micro-batch** 处理八行数据。四个 rank 共同用这 32 行数据执行一次优化器更新。

如果学习率调度器每个 `global_step` 推进一次，recipe 会给四次调用传入相同的 `optim_params={"lr": lr}`，并在第四次更新后推进调度器。

### 2.5 保存与恢复

没有待更新的累积梯度时，可以调用 `save_checkpoint(global_step)`。例如，`trainer.save_checkpoint(4).result().path` 返回 `<checkpoint-dir>/global_step_4`。分布式检查点包含模型权重、各 rank 的随机数生成器状态、recipe 的 `global_step` 和优化器成功更新的次数。第一次成功更新后，检查点还会包含优化器状态。

Worker 先将分片写入目标目录旁的临时目录。所有分片保存完成后，rank 0 通过原子重命名发布检查点。如果对应的 `global_step` 目录已经存在，保存会失败。重复运行示例时，请换一个步数或检查点目录。多机训练时，所有 rank 必须通过同一路径访问共享的检查点目录。张量存储不承载检查点。

恢复时，将返回的目录传给 `--resume-from`。Worker 数量和 `--tp`、`--pp`、`--cp`、`--ep` 设置必须与保存时一致。Worker 从 `--model-path` 读取模型架构，从检查点恢复权重。recipe 负责按同一个 `global_step` 保存和恢复学习率调度器的状态及数据读取进度。

### 2.6 超时与失败处理

客户端为每个请求发起一次 `GET /results/{request_id}`。等待期间，服务端每 15 秒发送一个换行符作为心跳。每次收到心跳后，60 秒的读取超时会重新计时，因此单次训练可以持续十几分钟。提交请求和建立连接仍使用客户端配置的 HTTP 超时。

| 超时设置 | 超时后的行为 |
| --- | --- |
| 服务端 `--poll-seconds`（默认 10 秒，`0 < value < 60`） | 如果队列仍为空，rank 0 广播空闲信号并再次轮询。session 状态和梯度保持不变。 |
| `future.result(timeout=...)` | 调用方收到 `TimeoutError`。请求仍可完成，调用方可以再次等待同一个 Future 获取结果。 |
| 服务端 `--worker-timeout`（默认 1,800 秒） | 从请求排到队首时开始计时，包括等待 Worker 取走请求的时间。如果在时限内没有收到结果，服务端会中止整个 session。 |
| Worker `--distributed-timeout`（默认 1,800 秒） | Gloo 和 NCCL 将其作为分布式操作的超时时限。该参数与服务端等待整个请求完成的时限独立设置。 |

rank 0 读取 `/internal/next` 的超时时限为 90 秒。如果无法建立连接，最多退避重试三次。如果响应丢失，服务端可能已经将指令移出队列，因此不会重试。

本地 JSON 编码失败或入队前收到 HTTP 422 时，只有该请求失败。Worker 报错会中止整个 session。失败的请求和排在它后面的所有请求都通过各自的 Future 返回错误，服务端拒绝后续提交。

如果读取结果时连接中断或连续 60 秒没有收到数据，客户端会将该 Future 和后续请求标为失败。客户端不会自动重试参数更新。如果无法判断某次更新是否生效，请重启服务并从最近一次成功保存的检查点恢复。

<a id="run"></a>

## 3. 使用 Megatron 后端在单卡上运行 Trainer Service

### 3.1 启动服务和客户端

在支持 CUDA 的 Linux 环境中，从仓库根目录执行 `uv sync --locked --extra megatron --extra dev`。如果使用独立的 Trainer 环境，可以加上 `--no-install-package verl`。在仓库根目录打开三个终端，分别执行 `source .venv/bin/activate`。

如需单独安装客户端或 HTTP Server 环境，执行 `uv sync --locked --extra trainer --no-install-package verl`。`megatron` 已包含 `trainer` 依赖。

**终端 1 — HTTP Server。** 启动单个服务端进程。

```bash
python -m laminar.trainer.server --port 8080
```

**终端 2 和 3 — 张量存储。** 本例在单个容器内运行。分别在 Worker 和客户端的终端中执行以下命令，确保两个进程看到同一个本地目录。HTTP Server 不需要此变量。每次运行请使用新的 `namespace`。

```bash
export LAMINAR_TENSOR_STORE='{"namespace":"trainer-demo","write_store":"local","stores":{"local":{"backend":"file","root":"/tmp/laminar/tensors"}}}'
```

**终端 2 — Megatron Worker。** 将 `MODEL_PATH` 设为 Megatron-Bridge 支持的本地 HF 文本模型目录。选择模型时，确保单卡能容纳模型、梯度和优化器状态。默认后端为 `megatron`。Worker 命令行会在每个 rank 上自动初始化张量存储。

```bash
torchrun --standalone --nproc-per-node=1 -m laminar.trainer.worker \
  --backend megatron \
  --url http://127.0.0.1:8080 --model-path "$MODEL_PATH" \
  --checkpoint-dir /tmp/laminar/checkpoints \
  --micro-batch-size 1 --lr 1e-6
```

**终端 3 — Python 客户端。** 运行以下 Python 代码。示例计算每条序列最后两个 token 的对数概率，将其作为 `old_log_probs` 执行一次 GSPO 更新，然后保存检查点。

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
batch.release()
old.loss_fn_outputs.release()
```

**清理张量存储。** `from_tensordict()` 创建的 batch 拥有它写入的数据块；客户端收到的 Trainer 结果中，`loss_fn_outputs` 拥有输出数据块。切片、拼接和赋值已有引用都只是借用底层数据块。等所有使用这些数据块的请求和本地读取操作结束后，再对每个所有者调用 `release()`。本例中，`batch.release()` 只删除 batch 拥有的输入数据块，不会删除借用的 `old_log_probs`。如果只用 `forward_backward` 累积梯度，拿到结果后，确认不再需要分数时调用 `out.loss_fn_outputs.release()`。

如果服务端明确拒收结果，rank 0 会释放输出。如果确认响应丢失，客户端可能已收到这些引用。清理某次运行残留的数据块之前，先确保所有读写方都已停止。

### 3.2 Megatron 参数与限制

- **输入。** 后端使用 BF16 和稠密因果注意力。支持左填充和右填充，不支持将多条独立序列打包到同一行，也不支持多模态位置编号。
- **并行度。** `--tp`、`--pp`、`--cp` 和 `--ep` 分别设置张量并行、流水线并行、上下文并行和专家并行的并行度，默认均为 1。
- **填充。** 设置 `--pp 1 --ep 1` 时，Megatron 将每个 micro-batch 裁到最长真实序列的长度，再按张量并行和上下文并行的要求向上对齐。其他并行布局保留原填充宽度。需要按长度分组时，由 recipe 在提交前排列样本。
- **激活重计算。** 默认关闭。可使用 `--recompute-granularity selective` 或 `--recompute-granularity full --recompute-method uniform --recompute-num-layers N`。全量重计算时，`uniform` 将每 `N` 层分为一组，`block` 只对每个流水线阶段的前 `N` 层做重计算。`N` 必须为正数。
- **优化器。** Megatron 使用 AdamW，默认参数为 `--weight-decay 0.01`、`--adam-beta1 0.9`、`--adam-beta2 0.999` 和 `--adam-eps 1e-8`。恢复优化器状态后仍使用本次启动指定的值。`--clip-grad 1.0` 按全局梯度范数裁剪，设为 `0` 可关闭裁剪。
- **随机种子。** `--seed` 默认为 `1234`。恢复检查点时使用各 rank 保存的随机数生成器状态。
- **MoE。** Trainer 关闭路由器的辅助损失和 z-loss，冻结已有的专家偏置，避免填充 token 改变偏置。暂不支持路由重放和虚拟流水线并行。
- **多机运行。** 服务端默认监听 `127.0.0.1`。在可信网络中，将 `--host` 设为 Worker 和客户端都能访问的服务端监听地址。将该服务的 URL 传给 Worker 的 `--url` 和 `TrainerClient` 构造函数。在服务端、客户端和所有 Worker 上设置相同的 `LAMINAR_TRAINER_TOKEN`。可按 [Kvrocks 示例](#tensor-storage)配置张量存储，无需使用共享文件系统传输张量。各 Worker rank 仍需单独共享检查点目录。

客户端和 Worker 的接口共用一个令牌。持有令牌的调用方可以访问两组接口。未设置令牌且监听非回环地址时，服务端会记录警告。

<a id="tensor-storage"></a>

### 3.3 配置跨 Pod 张量存储

`LAMINAR_TENSOR_STORE` 是一个 JSON 对象。客户端和所有 Worker 使用该任务专属的同一个 `namespace`，并使用相同的 `stores` 映射。命名空间和存储 ID 的长度为 1 至 80 个字符，只能包含 ASCII 字母、数字、下划线和连字符。每个进程自行选择 `write_store`，其值必须是 `stores` 中的一个存储 ID。进程向选定的存储写入数据，读取和释放则按引用中的存储 ID 路由。

使用 `file` 后端时配置 `root` 路径，参见[单容器示例](#run)；使用 `kvrocks` 后端时配置 `url`，参见下例。普通连接使用 `redis://`，TLS 连接使用 `rediss://`。URL 不得包含查询参数或片段。

可选的顶层字段 `chunk_bytes` 指定目标数据块大小，范围为 1 字节至 64 MiB，默认为 4 MiB。可选的顶层字段 `ttl_seconds` 必须为正整数。只要有一个存储使用 `file` 后端，就不要设置该字段。默认不设置过期时间。如果设置 TTL，应使其超过任务的最长允许时长，避免数据块仍在使用时过期。

`max_materialize_bytes` 限制单次 materialize 的张量载荷字节数（每进程默认 512 MiB）。Worker 在调度前 materialize 本地 DP 分片；超限时拆分请求，或按主机内存预算调整配置。这不是整个存储服务的磁盘配额，也不是进程总内存上限。

在客户端和 Worker 环境中安装 `kvrocks` 可选依赖：在上文对应的 `uv sync` 命令中加上 `--extra kvrocks`。HTTP Server 不需要此依赖。

例如，在不同节点上的两个 Pod 中各运行一个独立的 [Apache Kvrocks 实例](https://github.com/apache/kvrocks#quick-start)。将每个实例的数据目录（`dir`）配置在各自的节点本地磁盘上，并为每个 Pod 提供不同的稳定地址（例如每个实例各对应一个 Kubernetes Service）。不要将两个实例放在同一个负载均衡地址后面：同一个存储 ID 必须始终指向同一个实例。

在 recipe Pod 和节点 A 上启动 Worker 的进程中设置：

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

在节点 B 上启动 Worker 时，使用相同的 JSON，仅将 `write_store` 改为 `"node-b"`。请替换成实际的服务地址，并确保 recipe 和所有 Worker 都能通过可信网络访问这两个实例。客户端将输入数据块写入 `node-a`；节点 B 上的 Worker 将输出数据块写入 `node-b`；客户端按引用从对应实例读取每个输出数据块。张量传输不需要共享文件系统；分布式检查点仍需要各 Worker rank 共享同一路径。

### 3.4 测试

```bash
python -m pytest -q tests/test_data_neoproto_on_cpu.py tests/test_trainer*_on_cpu.py
torchrun --standalone --nproc-per-node=1 -m pytest -q tests/test_trainer_megatron_on_gpu.py
```

CPU 测试通过真实的 HTTP Server、两个 Gloo 进程和一个小型 PyTorch 模型验证请求顺序、梯度累积和失败处理。单卡测试用小型 Llama 模型比较 HF 和 Megatron 的对数概率，并检查检查点恢复。设置 `--nproc-per-node=2` 可分别测试 DP、TP、PP、CP 和 MoE EP。EP 用例使用 Qwen3 MoE。这些测试不测量峰值内存占用或吞吐量。

如需运行真实 Kvrocks CPU 集成测试，将 `LAMINAR_TEST_KVROCKS_URLS` 设为两个独立测试节点地址的 JSON 列表，并安装 `--extra kvrocks`。不设置时只跳过 Kvrocks 变体。

## 4. 接入新的训练后端

[Worker](../src/laminar/trainer/worker.py) 自动发现 [`src/laminar/trainer/backends/`](../src/laminar/trainer/backends/) 下的后端包。接入 veOmni 时，创建 `backends/veomni/__init__.py`，并在其中提供两个函数。

- `add_arguments(parser)` 定义后端专用的命令行参数。公共 Worker 代码已处理 `--backend`、`--url` 和 `--micro-batch-size`，并根据 `LAMINAR_TENSOR_STORE` 初始化张量存储。
- `build_engine(**kwargs)` 接收后端专用参数，初始化默认分布式进程组，返回实现 `worker.Engine` 接口的对象。

公共 Worker 代码负责 HTTP 通信、批次切分和结果汇总。引擎可以复用 [`prepare_tokens`](../src/laminar/trainer/tokens.py) 对齐 token，并用 [`compute_loss`](../src/laminar/trainer/losses.py) 计算这三种损失。

| 成员 | 实现要求 |
| --- | --- |
| `dp_rank`、`dp_size` | 分别表示 Worker 所属 DP 分片的编号和分片总数。 |
| `run(batches, count, loss_fn, *, forward_only, return_logprobs=True, **kwargs)` | 恰好读取 `count` 个 micro-batch。`forward_only=True` 时保留已有梯度，否则累加梯度。仅在 `return_logprobs=True` 时保留每个 token 的对数概率。 |
| `zero_grad()` | 清空累积梯度，将选中的 token 计数清零。 |
| `step(optim_params)` | 对梯度做归一化，尝试执行一次优化器更新，清空累积梯度和 token 计数，返回包含 `skipped_iter` 的指标。 |
| `save_checkpoint(global_step)` | 保存 Trainer 状态并返回检查点路径。 |

每次调用 `run` 时，每个 DP 分片必须恰好有一个 rank 返回非空的指标总和。该 rank 在 `forward` 和 `forward_backward` 时返回 `(logprobs, sums)`。执行 `train_step` 时，Worker 传入 `return_logprobs=False`，该 rank 返回 `(None, sums)`。其他 rank 均返回 `(None, {})`。

- `logprobs` 的形状为 `[rows_consumed, R]`，行序与输入一致，各列与回复窗口对齐。
- `sums` 包含选中的 token 数（`tokens`）、损失总和（`loss`）及其他指标的总和。Worker 汇总所有 micro-batch 和 DP 分片的结果，再将 `tokens` 以外的每项指标除以 `max(tokens, 1)`。

使用流水线并行或专家并行的后端应提供 `pipeline_parallel_size` 或 `expert_parallel_size`，使 Worker 在调度前共同检查输入。如果某个阶段只需要 `input_ids` 的形状，可设置 `shape_only=True`。该阶段收到的 meta 张量不含 token 数据。

实现时可参考 Megatron 的[训练引擎](../src/laminar/trainer/backends/megatron/engine.py)和[初始化及检查点代码](../src/laminar/trainer/backends/megatron/setup.py)。创建 veOmni 后端包后，执行 `python -m laminar.trainer.worker --backend veomni --help` 即可查看其参数。
