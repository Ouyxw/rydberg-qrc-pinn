# M0 实现与 smoke 验证报告

> 日期：2026-12-03。范围：单元测试、小规模 CPU 端到端验证；不是正式精度实验或 M0 全部验收。
>
> 操作说明：[M0 手动运行指南](../specs/m0_baseline_usage.md)。需求：[M0 需求文档](../requirements/m0_baseline_analytical_mlp_pinn.md)。

## 1. 结论

**M0 实验链路已打通。** 已实现解析参考、D0/D1 生成和隔离、DeepXDE FNN/前向 AD、Adam → L-BFGS、模型保存/重载、独立价格/Greeks/残差评估、初边值诊断、逐种子汇总、失败记录和报告生成。

- 本项目测试：**61 通过**，包含既有回归测试；本轮没有重跑 Sagittarius 上游完整测试套件。
- 确认配置下的 smoke：1 个种子执行成功，两个优化阶段均执行，参数已更新，重载预测最大绝对差为 0。
- 单独加载模型重新评估：指标与原运行完全一致。
- 数据与运行 manifest 校验通过。
- 正式五种子训练、价格目标和 Greeks 正式阈值：**尚未验证**。

## 2. 环境与实际配置

本轮环境：Python 3.12.3，PyTorch 2.15.0+cpu，DeepXDE 1.15.1，NumPy 2.5.5，SciPy 1.18.1，pandas 3.1.1，PyArrow 26.0.1，psutil 7.2.2。依赖见 `pyproject.toml` 的 `m0` extra 与 `uv.lock`；Sagittarius commit 约束未变。

| 配置 | 实际使用 |
| --- | --- |
| 金融参数 | K=50, r=0.05, sigma=0.2, T=1, s_max=3 |
| 网络 | 2-32-32-32-32-1，tanh，3,297 个可训练参数 |
| 精度/设备 | float64 / CPU |
| 自动微分 | DeepXDE forward AD，底层 torch.func.jvp；支持参数反传 |
| 内部配点 | 32，无价格标签 |
| 到期点 | 16 |
| 上下边界点 | 各 8 |
| 评估 | 16×8 固定网格及 32 个独立 Sobol 点 |
| 优化预算 | Adam 5 步，随后 L-BFGS 最多 3 次迭代 |
| 网络种子 | 0；训练采样与测试采样分别固定并保存 |

完整配置为 [`configs/m0_smoke.yaml`](../../configs/m0_smoke.yaml)。正式候选配置与其分离，未在本轮执行。

## 3. 已执行命令与证据

在仓库根目录执行：

```bash
DDE_BACKEND=pytorch .venv/bin/python -m pytest -q

.venv/bin/python scripts/check_deepxde_reference.py \
  --output artifacts/runs/m0_upstream_smoke_20261203

.venv/bin/python experiments/m0_mlp_baseline.py run \
  --config configs/m0_smoke.yaml \
  --output artifacts/runs/m0_smoke_20261203

.venv/bin/python experiments/m0_mlp_baseline.py evaluate \
  --run artifacts/runs/m0_smoke_20261203/seed_0 \
  --data artifacts/runs/m0_smoke_20261203/data \
  --output artifacts/runs/m0_smoke_20261203_reevaluation

.venv/bin/python experiments/m0_mlp_baseline.py summarize \
  --runs artifacts/runs/m0_smoke_20261203/seed_0 \
  --expected-seeds 0 \
  --output artifacts/runs/m0_smoke_20261203_summary

.venv/bin/python scripts/generate_synthetic_data.py \
  --config configs/m0_smoke.yaml \
  --output artifacts/runs/m0_smoke_20261203_generated_data
```

上述目录为本地运行产物，依既有 `.gitignore` 不自动纳入版本管理；复跑必须换新输出目录，不覆盖证据。

关键证据：

- `artifacts/runs/m0_smoke_20261203/seed_0/metrics.json`
- `artifacts/runs/m0_smoke_20261203/seed_0/history.jsonl`
- `artifacts/runs/m0_smoke_20261203/seed_0/model.pt`
- `artifacts/runs/m0_smoke_20261203/summary.json`
- `artifacts/runs/m0_smoke_20261203_reevaluation/metrics.json`
- 原始数据、预测明细及各级 `manifest.json`

运行记录保存 Git commit、dirty 状态和源文件/依赖锁哈希；本轮为工作区修改，不能仅以当前 HEAD 冒充精确实现版本。

## 4. 测试覆盖与实际 smoke 结果

测试覆盖：

- 已知 Black–Scholes 数值、标量/广播输入、无效参数和坐标；
- S=0、到期条件与执行价 kink 掩码；
- 单位转换、价格齐次性与 Gamma 的 1/K 尺度；
- 使用独立时间差分核对剩余期限 PDE 符号；
- 已知多项式的一、二阶前向 AD，以及物理损失到网络参数的反传；
- 数据可复现、Parquet 往返、标签隔离、坐标重合拒绝和 manifest 篡改检测；
- 两阶段优化、参数更新、保存/加载、单独评估；
- 超时及数据准备失败记录、重复 seed 拒绝、缺失 seed、汇总协议一致性；
- 正式模板留空阈值时拒绝启动，单 seed 不输出虚构标准差。

测试中的合成汇总 fixture 只验证判定逻辑，不是五种子实验结果。

实际短训练后的指标如下，仅用于证明评估链路工作：

| 独立测试 | 价格 relative L2 | 全域 Delta RMSE | 平滑区域 Gamma RMSE |
| --- | ---: | ---: | ---: |
| 规则网格 | 0.3540133793 | 0.6278499142 | 0.0246180815 |
| Sobol | 0.3671605721 | 0.6208382879 | 0.0213756146 |

价格误差明显未达到原计划建议的 0.01；该模型仅短训练数步，不能据此判断正式预算下的最终能力。原始报告还保留初边值偏差、金融一致性违反比例和区域误差，不只展示较好的指标。

单次记录中，训练阶段约 0.103 秒，worker 进程 wall time 约 2.794 秒。采样得到的 worker 阶段最大 RSS 约 549 MB；这不是精确分配器峰值，也不是正式规模的资源预算预测。依赖安装耗时不包含在这些数字中。未执行 GPU 性能测量。

## 5. 官方示例检查及差异

已定位并下载固定版本的官方示例：

`https://raw.githubusercontent.com/lululxvi/deepxde/v1.15.1/examples/pinn_forward/black_scholes_call.py`

源文件 SHA-256：`bd042b977bc0184277638f4a997a5adf89bc7a1a669847baccd6da452b74e1c6`。

检查采用小规模改编：内部配点从 2,047 缩至 31，边界/初始点各设 16，测试请求数设 32，仅执行 Adam 5 步，不执行原例 20,000 步、L-BFGS 或绘图。DeepXDE 实际生成的上游测试点数为 70，而非请求的 32；控制台也保留了上游 Sobol 点数平衡性提示。不能将其当作原例完整精度复现。

上游例保留物理坐标 S、价格 V 和默认 reverse AD；本项目生产实现使用无量纲 s/u 和 forward AD。此处是单独的上游兼容性检查，不是修改 M0 的前向 AD 路线。另在三个光滑输入核对了上游解析价格与本项目解析参考的一致性。

上游源代码、短检查设置及结果保存在 `artifacts/runs/m0_upstream_smoke_20261203/`。

## 6. 尚未完成的科学验收

| 项目 | 状态 |
| --- | --- |
| 代码与小规模链路 | 已实现并验证 |
| 正式预算训练 | 未执行，留待手动运行 |
| 至少五个正式种子 | 未执行 |
| 价格 relative L2 ≤ 0.01 | 未验证；当前短训练结果不达此目标 |
| Greeks 正式精度阈值 | 待使用者预先确认 |
| 正式金融一致性/初边值及资源评价 | 未执行完整实验 |
| GPU、参数泛化、市场或量子优势 | 不在本轮范围 |

因此本轮结论为 **“实现与 smoke 链路通过”**，不是 **“M0 全部验收通过”**。下一步由使用者按指南确认正式配置，冻结数据，手动运行训练与独立测试。
