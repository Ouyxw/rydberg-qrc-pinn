# Rydberg-QRC-PINN

基于 Sagittarius 的固定 Rydberg 量子储备池特征与 PINN 研究项目，首期以欧式看涨期权 Black–Scholes PDE 为数学基准，比较 MLP-PINN、经典固定随机特征和固定量子特征的误差与计算成本。

当前状态：M-1 环境与求解器核验已完成，结论为**通过，但能力受限**。CPU 已完成 20 原子标准动力学探测；CUDA 在 1/2/4/8/12 原子配置下完成数值对照，16 原子超时、20 原子未执行。4/8 原子复现与第二隔离环境重建通过。该结果不代表 20 原子 QRC-PINN 闭环或量子加速。其余里程碑仍主要为待实现骨架。证据与限制见 [M-1 核验报告](docs/reports/m_minus1_runtime_report.md)。

## 项目入口

- [研究实施方案](docs/plan/Rydberg_QRC_PINN_Research_Plan.md)：数学设定、实验矩阵、验收条件和第 9 节仓库结构。
- [AI 工作规范](AGENTS.md)：先回答七项决策卡并提交方案，经人工明确确认后执行。
- [科学决策卡 skill](skills/scientific-decision-card/SKILL.md)：必答问题、范围说明和方案模板。

## 目录职责

| 路径 | 职责 |
| --- | --- |
| `src/qrc_pinn/finance/` | Black–Scholes 数学定义、数据生成与数据契约 |
| `src/qrc_pinn/classical/` | MLP-PINN、RFF/RBF 与按需引入的 FDM 基线 |
| `src/qrc_pinn/quantum/` | Sagittarius 适配、固定输入编码、观测、导数与缓存 |
| `src/qrc_pinn/training/` | 固定经典/量子特征共用的残差矩阵与最小二乘读出 |
| `src/qrc_pinn/benchmark/` | 精度、成本、重复试验统计与报告 |
| `configs/` | 按主题和原子规模划分的待配置 YAML 骨架 |
| `data/` | D0/D1 主线数据、固定划分及可选 D2/D3 数据 |
| `scripts/` | 数据准备入口骨架 |
| `experiments/` | M-1 至 M5 及可选参数泛化、市场实验入口骨架 |
| `tests/` | 待实现的数学、数据与数值链路验证 |
| `docs/requirements/`、`docs/specs/` | 后续需求、验收条件与接口契约 |
| `docs/reports/` | 基准报告、统计表和图 |
| `artifacts/cache/`、`artifacts/runs/` | 本地缓存及实际运行时生成的试验记录 |

## 数据与运行记录

内部 PDE 配点不带价格监督标签；解析价格和 Greeks 默认用于独立评估。D2 参数化合成数据和 D3 市场数据为可选扩展。数据 manifest 当前为待生成模板，真实数据产生后再填写来源、参数、随机种子和文件哈希。

数据负载与运行产物按 `.gitignore` 管理；空目录通过 `.gitkeep` 保留，数据 manifest 模板可进入版本管理。市场数据的使用和分享遵循研究计划中的许可要求。

`artifacts/runs/<run_id>/` 保存实际试验记录。M-1 已在本地生成环境、配置、日志、manifest 和校准指标；训练阶段再按需保存模型权重。目录初始化时未生成试验实例，后续记录只对应实际执行。

## 后续开发

M-1 需求见 [环境与求解器前置核验](docs/requirements/m-1_prerequisite_verification.md)。`pyproject.toml` 与真实生成的 `uv.lock` 已锁定本次核验所用 Python 依赖及 Sagittarius commit；Julia 使用独立项目，其实际 Project/Manifest 保存在本地运行证据中。

```bash
uv sync --locked --group dev
uv run python experiments/m_minus1_runtime.py --help
```

M-1 的冻结用例与验收阈值保存在 `configs/m_minus1.yaml`。最终上游测试为 632 通过、1 个已披露的 NOTICE 打包元数据失败、5 个 opt-in 跳过；本项目新增核验基础测试为 17 通过。运行记录包括物理参考、raw-state 范数、CPU/CUDA 实际动力学对照、full/reduced 偏差、超时与资源证据。下一步建议按研究计划推进 M0 解析参考与经典基线；后续特征二阶导数仍须独立验证。

各里程碑按研究计划逐步实现。当前配置和入口仍不足以启动 PINN 训练；空测试骨架不代表功能测试通过。
