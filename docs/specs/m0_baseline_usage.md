# M0 实现与手动运行指南

> 本轮交付：完整实验功能、单元测试及小规模 smoke 闭环。
>
> 正式多种子训练和独立测试由使用者后续手动执行。本指南中的正式配置是候选模板，不是已经验证的精度或预算承诺。

## 1. 安装与测试

在仓库根目录执行：

```bash
uv sync --locked --extra m0 --group dev
DDE_BACKEND=pytorch uv run --locked --extra m0 python -m pytest -q
```

`m0` 是可选依赖集合。`uv.lock` 锁定 DeepXDE、PyTorch、Parquet 及资源采样依赖；uv 对 PyTorch 使用显式 CPU wheel 源。原 Sagittarius commit 约束未变，不需要运行 Julia 或量子模拟。

实现使用 DeepXDE 的 `FNN` 和前向 AD 接口，底层为 PyTorch `torch.func.jvp`；优化器为 PyTorch Adam/L-BFGS。由于需要固定数据隔离、逐 closure 日志及明确的保存流程，训练使用显式循环，不依赖 `dde.Model` 自动重采样。网络无 BatchNorm 等跨样本耦合层。

默认 CPU、float64。配置请求不可用的 CUDA 时明确报错，不静默切换设备；本轮没有验证 GPU 路径。

## 2. 复跑 smoke test

每次使用新的输出目录：

```bash
uv run --locked --extra m0 python experiments/m0_mlp_baseline.py run \
  --config configs/m0_smoke.yaml \
  --output artifacts/runs/m0_smoke_manual_01
```

该配置为：32 个内部配点、16 个到期点、上下边界各 8 个、`16×8` 测试网格及 32 个独立 Sobol 测试点；网络为 `2-32-32-32-32-1`，Adam 5 步、L-BFGS 最多 3 次迭代。L-BFGS 的线搜索可能产生多次 closure 调用，不等于只做 3 次前向计算。

`training.timeout_seconds=180` 限制每个训练/评估 worker 进程的 wall time；父进程数据准备单独计时。超时或失败不会自动增加预算，也不会从汇总中删除。

Smoke 只验证计算链路。其报告固定标记 `not_assessed_smoke`，不使用正式精度门槛判定通过，不产生五种子稳定性结论。

## 3. 正式执行前的配置确认

复制候选配置后再编辑，不必改动 smoke 配置：

```bash
cp configs/m0_baseline.yaml configs/m0_local.yaml
```

正式模板建议使用 2,048 个内部配点、256 个到期点、上下边界各 128 个、`256×128` 测试网格和 2,048 个 Sobol 测试点。Adam 5,000 步和 L-BFGS 最多 1,000 次迭代只是候选预算；单 seed 的 worker 超时模板为 3,600 秒。使用者须结合实际机器确认这些设置，本文不保证达到精度目标。

正式运行前须明确：

1. 网络、dtype、设备、采样数量、损失权重、优化步数、超时预算和区域窗口。
2. `acceptance.price_rule`：选择 `every_seed` 或 `mean`，分别表示每个种子价格误差都达标或种子均值达标。
3. `acceptance.delta_rmse_max`：全域有效点上物理 Delta 的 RMSE 上限。
4. `acceptance.smooth_gamma_rmse_max`：平滑区域内物理 Gamma 的 RMSE 上限，单位为价格单位的倒数。
5. `acceptance.price_relative_l2`：默认 0.01，保留研究计划的首期建议目标性质。

为避免事后选择阈值，正式模板中的前三个验收字段留为 `null`，程序在填写前会拒绝启动正式流程。`evaluation.*_slack` 是离散违反比例的诊断容差，不等同于 Greeks 误差验收阈值。

不利用最终测试集调参或早停。当前实现没有解析标签调参流程；如需调参，应另行设计独立验证集，冻结最终测试集后再运行，不能把测试结果反复用于选配置。

## 4. 生成并冻结正式数据

确认并填写 `configs/m0_local.yaml` 后执行：

```bash
uv run --locked --extra m0 python scripts/generate_synthetic_data.py \
  --config configs/m0_local.yaml \
  --output data/synthetic/m0_formal_01
```

输出包括：

- `collocation.parquet`：仅有坐标与标识，无价格标签；
- `initial.parquet`、`boundary.parquet`：条件坐标及 `target_u`；
- `test_grid.parquet`、`test_sobol.parquet`：冻结测试坐标；
- `reference_grid.parquet`、`reference_sobol.parquet`：与测试 ID 一一关联的解析价格、Greeks 和有效性掩码；
- `metadata.json`、`manifest.json`：参数、单位、采样配置、实际计数、拒绝重合点数量、生成耗时、来源和 SHA-256。

网格包含端点；训练到期点和边界点不使用网格角点。先冻结测试坐标，再拒绝与其重合的训练候选点，不事后删减测试点。到期点一半在全空间域采样，另一半在 `s∈[0.9,1.1]` 加密。各类采样种子都保存；D1 只是相同测试输入的参考输出，不作为另一组独立样本重复计数。

`tau` 的单位为年，只有价格和空间已无量纲化。到期执行价处 Delta/Gamma 保存为 NaN 并显式掩码；到期其他位置使用 payoff 的普通导数，`S=0,tau>0` 使用右侧解析极限。

加载时验证 manifest、坐标与标签结构、有效性掩码和训练/测试重合情况；已存在的目录不会被覆盖。

## 5. 正式训练与独立测试

### 单个种子

```bash
uv run --locked --extra m0 python experiments/m0_mlp_baseline.py run \
  --config configs/m0_local.yaml \
  --data data/synthetic/m0_formal_01 \
  --output artifacts/runs/m0_formal_seed0_01 \
  --seeds 0
```

### 五个种子顺序执行

```bash
uv run --locked --extra m0 python experiments/m0_mlp_baseline.py run \
  --config configs/m0_local.yaml \
  --data data/synthetic/m0_formal_01 \
  --output artifacts/runs/m0_formal_five_seeds_01
```

默认种子列表为 `[0,1,2,3,4]`。它们只改变网络初始化；训练数据和测试数据均固定。每个 seed 在独立进程中执行训练、保存/加载检查和独立评估，然后生成汇总；任一 seed 失败时，CLI 返回非零退出码，同时保留已完成和失败记录。

也可省略 `--data`，让程序在新运行目录下生成数据。但若后续要跨运行汇总，必须复用同一冻结数据目录；仅重新生成相同坐标并不等于拥有同一个 dataset manifest 身份。

### 单独加载模型评估，不再训练

```bash
uv run --locked --extra m0 python experiments/m0_mlp_baseline.py evaluate \
  --run artifacts/runs/m0_formal_five_seeds_01/seed_0 \
  --data data/synthetic/m0_formal_01 \
  --output artifacts/runs/m0_formal_seed0_reevaluation_01
```

程序核对模型文件 manifest、数据 manifest 和已保存配置，不允许悄悄更换参数、测试数据或指标口径。输出目录必须是新目录。

### 汇总分别执行的种子

```bash
uv run --locked --extra m0 python experiments/m0_mlp_baseline.py summarize \
  --runs artifacts/runs/m0_formal_five_seeds_01/seed_0 \
         artifacts/runs/m0_formal_five_seeds_01/seed_1 \
         artifacts/runs/m0_formal_five_seeds_01/seed_2 \
         artifacts/runs/m0_formal_five_seeds_01/seed_3 \
         artifacts/runs/m0_formal_five_seeds_01/seed_4 \
  --expected-seeds 0 1 2 3 4 \
  --output artifacts/runs/m0_formal_summary_01
```

汇总拒绝重复种子，以及数据、配置协议、代码/依赖身份不同的记录。失败和缺失 seed 单独列出；少于 5 个成功的正式 seed 不判为完整重复实验。标准差采用 `ddof=1`，单个 seed 的标准差为 `null`，不伪造稳定性。

## 6. 产物与指标解释

```text
<run_root>/
├── config.yaml                  # 实际配置副本
├── preparation.json             # 数据准备/加载资源与环境记录
├── data/                        # 未指定 --data 时生成
├── seed_0/
│   ├── model.pt                 # 网络配置、参数、金融参数、最终优化器状态
│   ├── history.jsonl            # 各 optimizer closure 的分项损失
│   ├── metrics.json             # 指标、状态、来源、成本、哈希
│   ├── predictions_grid.parquet
│   ├── predictions_sobol.parquet
│   ├── conditions.parquet
│   ├── report.md
│   ├── worker.log
│   └── manifest.json
├── summary.json
├── summary.md
└── manifest.json
```

- `pred_u` 无量纲；`pred_price=K*pred_u`；Delta 为 `u_s`；Gamma 为 `u_ss/K`。
- 规则网格和 Sobol 测试分别报告，不混合平均。
- 价格报告相对 L2、MAE、最大绝对误差和 RMSE/K；不使用逐点相对百分比误差。局部参考价格范数接近零时，区域相对 L2 仍可能很大，应结合绝对误差解释。
- 报告全域、近执行价、近到期及平滑 Gamma 区域。平滑区域默认 `tau>=0.05, s∈[0.5,2.5]`；小型 smoke 的部分区域样本可能很少，不能用于稳定性判断。
- PDE 残差统计 `abs(Lu)` 的均值、95% 分位和最大值；排除到期面和空间边界，并保存 `residual_valid`。
- 初边值误差使用独立网格上的条件点评估，上边界近似相对解析解的截断误差单列。
- 记录模型初始化、训练、保存/重载、单次价格/Greeks 推理、独立评估耗时。RSS 为每 20ms 采样并包含阶段端点的进程驻留内存峰值，不是精确分配器峰值；单次推理计时不构成性能基准或加速结论。
- 代码来源不仅记录 Git commit/dirty 状态，还保存源文件及锁文件哈希；不能仅将当前 HEAD 视为未提交代码的精确版本。

数值目标状态和完整科学验收分开。即使五种子价格与 Greeks 数值目标通过，仍需人工核对数学测试、金融一致性、初边值、复现和成本证据，程序不自动认证全部 M0 要求。

## 7. 故障处理与本轮限制

- **正式模板拒绝运行**：先填写 `acceptance` 留空项，不能为跳过检查而把正式配置改标为 smoke。
- **目录已存在**：选用新的输出目录；不覆盖既有证据。
- **超时/失败**：查看 `metrics.json`、`worker.log`、`traceback.txt` 或 `preparation_traceback.txt`；调整预算后作为新协议/新运行记录，不删除失败记录。
- **PyTorch JIT FutureWarning**：当前 DeepXDE 依赖触发，已验证不阻塞本轮测试；不表示可以忽略非有限值或导数错误。
- **价格不达标**：先检查尺度、时间方向、条件、采样与优化，不将低 PDE 残差等同于正确价格。
- **上游示例**：`scripts/check_deepxde_reference.py` 可对固定版本官方示例执行短训练检查，源代码、来源与修改记录单独保存。该脚本保留上游物理坐标和默认 reverse AD；生产 M0 使用无量纲坐标和 forward AD。它不是官方完整精度实验，也不是 M0 技术路线的替代。

本轮没有执行正式五种子训练，没有验证价格 `relative L2<=1e-2`、Greeks 正式容差或 GPU 性能，也没有给出市场有效性或量子优势结论。
