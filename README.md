# ReasoningDistill

单卡数学推理后训练实验。用 Qwen2.5-3B-Instruct 在 GSM8K 上比较 TokenSkip 压缩微调与在线自蒸馏，再用 vLLM 测量相同权重下的解码时延。训练和推理均使用单张 RTX 4090 24 GB。

| 实验 | 对照 | 结果 |
| --- | --- | --- |
| [压缩微调](scripts/train_sft.py) | 基座与第 600 步 LoRA | 平均推理长度减少 **17.67%**，答对 1,104 → 1,105 题 |
| [在线自蒸馏](fusion/train.py) | 同起点、同数据的短解 SFT 与 SFT + OPD | 答对 978 → 985 题，准确率差 **+0.53 个百分点**，配对区间跨零 |
| [解码加速](serving/benchmark.py) | 合并权重后对比 Eager 与 CUDA Graph | 单并发 HTTP p50 从 **5.00 s 降至 2.44 s**，定长吞吐为 2.06 倍 |

## 结果复算

在仓库根目录运行以下命令。仅需 Python 3.10 或更高版本的标准库，无需下载模型。

```bash
python -B scripts/verify.py
```

[复算脚本](scripts/verify.py)读取 [results](results) 中的逐题判分、训练统计和请求计时，核对检查点选择、准确率、输出长度及配对差异。仓库不包含模型权重、原题、生成全文或服务日志。

## TokenSkip 压缩微调

使用 [TokenSkip](https://github.com/hemingkx/TokenSkip/tree/7b958cdb98e0b2a84056e26e885b260987f2e64f) 发布的 3B 压缩样本。按题面去重并检查测试集交集后，固定 5,974 道训练题和 664 道验证题。[预处理](scripts/prepare.py)逐条检查对话模板与监督范围。LoRA 覆盖注意力和前馈层的七类投影，rank 8，α = 16，训练 3 轮，共 2,241 次更新。

在验证集中按压缩条件和长度分层抽取 192 道题，对 [8 个检查点](results/checkpoints.json)统一以 γ = 0.9 生成。保留距最高正确率不超过 1 个百分点的候选，再选平均输出最短者。第 600 步答对 182 道，最高为 183 道。验证损失最低的第 1,500 步答对 176 道。

| GSM8K 测试集 | 答对 / 1,319 | 准确率 | 平均 CoT tokens |
| --- | ---: | ---: | ---: |
| 基座，原始提示 | 1,104 | 83.70% | 317.03 |
| 作者 LoRA，γ = 0.9 | 1,099 | 83.32% | 262.91 |
| 自训第 600 步，γ = 0.9 | 1,105 | 83.78% | 261.00 |

[逐题结果](results/tokenskip.jsonl)中有 87 题由错转对，86 题由对转错。两组共同答对的 1,018 题上，推理长度减少 17.89%。[六档压缩实验](results/compression_curve.json)中，γ 降至 0.5 时平均长度为 169.02，准确率降至 74.75%。

## 在线蒸馏

[独立 OPD 实验](fusion/opd.py)基于 [TuFT](https://github.com/agentscope-ai/TuFT/tree/72d3fbf8da6828435b4eeef16074f1795bcfda9c/examples/on_policy_distillation) 的 Qwen3-1.7B 配置。教师额外读取四组示范，学生按当前策略采样。生成上限为 512 tokens 时，底座、教师和两个抽题种子的四步学生分别答对 1,017、954、978、982 题。[逐题结果](results/tuft.jsonl)

**配对续训**使用 Qwen2.5-3B 的同一份第 600 步 LoRA 初始化两组学生。两组以相同顺序学习 96 道[算术核验](fusion/arithmetic.py)后的短解，各更新 16 步，交叉熵覆盖相同的 8,319 个目标 token。

融合组让冻结的第 600 步教师额外读取本题参考解。学生轨迹须满足数值正确、自然结束和答案边界唯一等[筛选条件](fusion/trajectory_gate.py)。只对答案分隔符之前的推理段计算师生对数概率差，裁剪到 [−3, 3] 后按有效推理 token 数归一化，权重为 0.35。[48 条采样中 33 条参与在线更新](results/updates.jsonl)，覆盖 7,507 个推理 token。

| TuFT 同后端重评 | 答对 / 1,319 | 准确率 | 平均 CoT tokens | 平均完整输出 tokens | 截断 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 600 步 | 1,082 | 82.03% | 260.62 | 271.83 | 20 |
| 短解 SFT | 978 | 74.15% | 126.10 | 137.21 | 9 |
| 短解 SFT + OPD | 985 | 74.68% | 128.27 | 139.49 | 13 |

相对短解 SFT，加入 OPD 后纠正 48 题、回退 41 题，准确率差的配对 95% 区间为 [−0.83, +1.90] 个百分点。两组更新用时分别为 24.6 秒和 334.0 秒，包含在线采样和教师打分。

相对第 600 步，联合续训后平均 CoT 缩短 **50.78%**，完整输出缩短 **48.69%**，准确率下降 7.35 个百分点。因此服务实验保留第 600 步权重。[逐题对照](results/fusion.jsonl)

两张表的第 600 步采用不同评测流程。压缩实验用 Transformers FP16 与 TokenSkip 判分器，续训对照用 TuFT BF16 和精确数值判分。各项差值均在同一流程内计算。

## vLLM 服务性能

[分片合并](serving/merge_step600.py)第 600 步的 LoRA 和 BF16 基座，固定权重与输入，比较 Eager 和仅解码阶段启用 CUDA Graph 的性能。服务预热后，通过本机 HTTP 发送 16 道开发题，正序、逆序各一轮。

| 并发 | Eager p50 | Graph p50 | p50 降幅 | 定长 128-token 吞吐比 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.00 s | 2.44 s | 51.29% | 2.06× |
| 8 | 5.32 s | 2.79 s | 47.49% | 1.90× |

每档的 32 对请求均得到相同的归一化答案。[定长测试](results/fixed_seconds.json)另发 8 个请求，按总输出量除以整组墙钟时间计算吞吐。[逐请求计时](results/serving.jsonl)

<details>
<summary>评测协议与结果字段</summary>

GSM8K 官方测试集使用贪心解码，生成上限为 512 tokens。选模规则在首次训练后确定，官方集经过多轮诊断。置信区间按题成对、有放回抽样 3,500 次，随机种子为 3523，取 2.5% 与 97.5% 分位。区间仅反映题目抽样的不确定性。

| 结果文件 | 每行字段 |
| --- | --- |
| [tokenskip.jsonl](results/tokenskip.jsonl) | 题号和各模型的 [正确标记, CoT 长度] |
| [tuft.jsonl](results/tuft.jsonl) | 题号和各模型的 [正确标记, 返回长度, 是否触顶] |
| [fusion.jsonl](results/fusion.jsonl) | 题号和各模型的 [正确标记, 完整输出长度, 是否截断, 是否答对且自然结束] |
| [updates.jsonl](results/updates.jsonl) | 每组每步的监督量、负对数似然、采样及接收数、推理段 token 数、用时 |
| [serving.jsonl](results/serving.jsonl) | 并发、题目指纹、轮次和两种模式下的 [端到端秒数, 生成长度]。轮次 0 为定长组 |

题号从 0 开始。续训组完整输出长度去除末尾 EOS。CoT 长度另按 TokenSkip 规则，将原始回复按 `\n\nThe final answer is:` 切分，取首段重新分词。缺少分隔串时计入整段。上表三组 CoT 总量依次为 343,763、166,322 和 169,192。仓库仅提供续训 CoT 的汇总值，重新分词需重新生成回复。

</details>

## 复现

GPU 实验使用 Linux 与三个独立 Python 环境。下列入口已做 CPU 数据检查和指标复算，尚未在全新 GPU 环境端到端复跑。所有命令从仓库根目录执行，重复运行需更换输出目录。

<details>
<summary>1. 环境和素材</summary>

基准环境为 Ubuntu 24.04 x86-64、Python 3.12、单张 RTX 4090 24 GB。训练和两套推理环境各自有独立包目录。TuFT 依赖 CUDA 13.0 版本的 PyTorch，需匹配的驱动。启动器使用 `flock` 和 `nvidia-smi`，检测到已有计算进程或空闲显存小于 20,000 MiB 时退出，返回码为 75。

```bash
mkdir -p sources models
git clone https://github.com/hemingkx/TokenSkip.git sources/TokenSkip
git -C sources/TokenSkip checkout 7b958cdb98e0b2a84056e26e885b260987f2e64f
git clone https://github.com/hiyouga/LLaMA-Factory.git sources/LLaMA-Factory
git -C sources/LLaMA-Factory checkout ca75f1edf3cb50343ed1c98605141c3e22075b5f
git clone https://github.com/agentscope-ai/TuFT.git sources/TuFT
git -C sources/TuFT checkout 72d3fbf8da6828435b4eeef16074f1795bcfda9c

python3.12 -m venv envs/tokenskip_train
python3.12 -m venv envs/tokenskip
python3.12 -m venv envs/tuft
bash scripts/run.sh tokenskip_train cpu python -m pip install --require-hashes -r configs/training/linux-py312.lock.txt
bash scripts/run.sh tokenskip_train cpu python -m pip install --no-build-isolation --no-deps ./sources/LLaMA-Factory
bash scripts/run.sh tokenskip cpu python -m pip install -r configs/evaluation.txt
bash scripts/run.sh tuft cpu python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 --require-hashes -r configs/tuft/linux-cp312-cu130.lock.txt
for env in tokenskip_train tokenskip tuft; do
  bash scripts/run.sh "$env" cpu python -m pip check
done
```

训练用 Transformers 4.49.0，原版评测用 4.47.0，TuFT 0.2.2 与 vLLM 0.24.0 在第三套环境。下载模型可使用训练环境的 Hugging Face Hub 客户端。下面三个目录分别对应压缩实验、独立 OPD 和作者适配器对照。下载需要网络与充足磁盘。

```bash
bash scripts/run.sh tokenskip_train cpu python - <<'PY'
from huggingface_hub import snapshot_download

for repo, revision, folder in [
    ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1", "qwen2.5_3b_instruct"),
    ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", "qwen3_1.7b"),
    ("hemingkx/TokenSkip-Qwen2.5-3B-Instruct-GSM8K", "e5d68b17146eff33722874f59d181aadc7428c91", "tokenskip_3b_official"),
]:
    snapshot_download(repo, revision=revision, local_dir="models/"+folder,
                      allow_patterns=["*.json","*.safetensors","*.txt","*.model"])
PY
```

</details>

<details>
<summary>2. 压缩 SFT 和选模</summary>

准备脚本读取 TokenSkip 的 3B 压缩文件，按题面去除控制标记后计算指纹，核查与官方测试集的交集，再通过 LLaMA-Factory 的模板与 collator 检查监督区间。固定划分只需生成一次。脚本拒绝覆盖已有目录。更换批次时给 `RUN` 赋新值。

```bash
bash scripts/run.sh tokenskip_train cpu python -B scripts/prepare.py
RUN=outputs/tokenskip_train/sft01
bash scripts/run.sh tokenskip_train gpu python -B scripts/train_sft.py --batch "$RUN"
for step in 0300 0600 0900 1200 1500 1800 2100 2241; do
  bash scripts/run.sh tokenskip gpu python -B scripts/evaluate.py \
    --batch "$RUN" --adapter "$RUN/snapshots/step-$step" --suite panel \
    --ratio 0.9 --out "$RUN/panel/step-$step"
done
python3 scripts/select_checkpoint.py "$RUN"
```

每个检查点保存独立 Adapter，完整训练状态保留最近两份。`loss/train_intervals.jsonl` 是训练窗口，`loss/validation_step_*.jsonl` 是逐题验证损失。`--suite validation` 使用全部 664 题，`--suite segments` 在分层面板内抽取 48 题，对参考推理段和答案段分别计算 NLL。

基准对照固定第 600 步。六档扫参可将 `--ratio` 依次设为 1.0、0.9、0.8、0.7、0.6、0.5。

```bash
RUN=outputs/tokenskip_train/sft01
ADAPTER="$RUN/snapshots/step-0600"
bash scripts/run.sh tokenskip gpu python -B scripts/evaluate.py --batch "$RUN" --suite test --out "$RUN/test/base"
bash scripts/run.sh tokenskip gpu python -B scripts/evaluate.py --batch "$RUN" --suite test --adapter models/tokenskip_3b_official --ratio 0.9 --out "$RUN/test/author"
bash scripts/run.sh tokenskip gpu python -B scripts/evaluate.py --batch "$RUN" --suite test --adapter "$ADAPTER" --ratio 0.9 --out "$RUN/test/step600"
```

</details>

<details>
<summary>3. 独立 TuFT OPD</summary>

`fusion/opd.py` 使用固定版 TuFT 示例的提示、样本构造和判分函数，在本地独立服务上执行采样、打分与更新。训练上限 200，评测上限 512。默认评测 84 道开发题，加 `--official` 使用完整官方集。4 步双种子和 16 步里程碑是独立运行。种子控制训练问题的有放回抽取。

```bash
bash scripts/run.sh tuft gpu python -B fusion/opd.py --batch outputs/tuft/opd16 --steps 16
bash scripts/run.sh tuft gpu python -B fusion/opd.py --batch outputs/tuft/opd4-s0 --steps 4 --seed 0 --official
bash scripts/run.sh tuft gpu python -B fusion/opd.py --batch outputs/tuft/opd4-s1 --steps 4 --seed 1 --official
```

</details>

<details>
<summary>4. 短解监督与在线蒸馏</summary>

`fusion/run.py check` 从 GSM8K 原始行号重建训练、开发、确认和测试题，复核训练目标数、问题去重与答案掩码。训练和评测要求启动器授予独占 GPU。每次运行启动独立的 TuFT 服务，仅监听本机 17610 端口。第 8 和 16 步输出在训练批次的 `adapters/`，全量对照固定第 16 步。评测脚本会校验初始适配器与待评权重的哈希。

```bash
ADAPTER=outputs/tokenskip_train/sft01/snapshots/step-0600
PAIR=outputs/tuft/paired01
bash scripts/run.sh tuft cpu python -B fusion/run.py check
bash scripts/run.sh tuft gpu python -B fusion/run.py train --adapter "$ADAPTER" --batch "$PAIR"
bash scripts/run.sh tuft gpu python -B fusion/run.py confirm --adapter "$ADAPTER" --trained "$PAIR" --batch outputs/tuft/confirm01
bash scripts/run.sh tuft gpu python -B fusion/run.py official --adapter "$ADAPTER" --trained "$PAIR" --batch outputs/tuft/test01
```

</details>

<details>
<summary>5. 同权重部署实测</summary>

在第 600 步目录核对 `snapshot.json`，通过 CPU 将 LoRA 分片合并到 BF16 权重，在同一份权重上交替运行 eager、Graph、eager。服务仅绑定 127.0.0.1:17622。合并要求 `/tmp` 至少 8 GiB 可用空间，临时权重随本次进程退出清理。日志、分片审计、逐请求耗时和 `summary.json` 写入新批次。

```bash
bash scripts/run.sh tuft gpu python -B serving/benchmark.py \
  --adapter outputs/tokenskip_train/sft01/snapshots/step-0600 \
  --batch outputs/tuft/serving01
```

模型加载、图捕获与预热耗时单独记录。

</details>

## 来源

[TokenSkip 论文](https://arxiv.org/abs/2502.12067) · [TokenSkip 实现与训练数据](https://github.com/hemingkx/TokenSkip/tree/7b958cdb98e0b2a84056e26e885b260987f2e64f) · [TuFT OPD](https://github.com/agentscope-ai/TuFT/tree/72d3fbf8da6828435b4eeef16074f1795bcfda9c/examples/on_policy_distillation) · [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory/tree/ca75f1edf3cb50343ed1c98605141c3e22075b5f) · [GSM8K](https://github.com/openai/grade-school-math)

模型、上游代码和数据按各自的许可使用。
