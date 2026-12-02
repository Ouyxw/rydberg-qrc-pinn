# M-1 Sagittarius V1.0.12 分级耗时复测报告

> **结论：本次获批的运行矩阵全部完成。16/20 原子 reduced-basis CPU/CUDA 探测均完成，并通过同模型数值对照。**
>
> 这是缩减投影模型的运行能力验证，**不是 16/20 原子 full-space 验证，也不证明该缩减模型能高精度近似原完整模型**。4/8/12 原子的 full/reduced 布居最大差约 0.165–0.167，明显高于旧报告的 `1e-3` 推荐门槛。

## 1. 范围、确认与证据

- 执行日期：2026-12-01，本文时间均为 UTC。
- 前序：[M-1 原报告](m_minus1_runtime_report.md)。旧版 16/20 原子 **CPU full-space 已完成**；CUDA 16 原子超时，20 原子未执行。
- 用户确认的修订范围：4/8 原子 full/reduced CPU+CUDA 及 reduced MCWF CPU；12 原子 full/reduced CPU+CUDA；16/20 原子仅 reduced CPU+CUDA，不运行高规模 MCWF。
- 新增 1/2 原子标准链 CPU/CUDA 独立参考检查作为升级后的正确性门槛；不将其描述为重跑旧报告的全部 Rabi/失谐用例。
- 获批整体预算 12 小时，从 `2026-12-01T12:13:47Z` 到 `2026-12-02T00:13:47Z`；计算入口预留最后 300 s 汇总。16 原子每进程上限 6000 s，20 原子 12000 s，小规模 600 s，安装命令 1800 s。
- 新任务独立预算，不重置或改写旧任务预算。所有计时命令顺序运行；相同目录不允许重新运行 suite 覆盖证据。
- 原始记录：`artifacts/runs/m_minus1_v1_0_12_20261201/`。
- 分享表格：[m_minus1_v1_0_12_scaling.csv](tables/m_minus1_v1_0_12_scaling.csv)。包含环境准备失败及重试，不只有成功结果。

### 证据索引

| 文件（相对运行目录） | 内容 |
| --- | --- |
| `config.yaml` | 版本、物理参数、阈值、MCWF 参数、绝对截止线 |
| `environment.json`、`environment_effective.json` | 主机、实际包版本、direct_url、Julia 项目、CUDA 诊断 |
| `environment_files/requirements.lock` | 实际安装环境的 `uv pip freeze`，不是根目录旧版锁文件 |
| `environment_files/Project.toml`、`Manifest.toml` | 新隔离 Julia 环境快照 |
| `environment_files/sdk_source_hashes.json` | 安装 SDK 的 Python/Julia 源码及配置哈希 |
| `metrics.json`、`logs/` | 命令、环境覆盖、退出状态、子进程耗时、采样资源峰值 |
| `specs/`、`cases/`、`results/` | 物理用例、SDK 原始产物、数值检查 |
| `validation/projected_*.json` | 上游投影验证、独立参考对实际 SDK 的误差及物理截断偏差 |
| `validation/mcwf_*.json` | MCWF 主运行耗时及小规模 Lindblad sanity 检查 |
| `artifact_audit.json` | 22 份 SDK 产物的有效配置、实际基底维度与 MCWF seed 审计 |
| `suite.json`、`summary.json`、`scaling.csv` | 顺序执行状态与汇总 |
| `project-tests-final.xml` | 本项目监督器/用例/专项入口回归测试 |
| `source_snapshots/`、`manifest.yaml` | 受控命令的源码快照、产物 SHA-256 清单 |

原始目录受 `.gitignore` 管理；报告和 CSV 是可分享摘要。环境证据包含本机路径，分享原始产物前应检查隐私。

## 2. 版本和环境

| 项目 | 实测/锁定值 |
| --- | --- |
| 上游 | `https://github.com/Ouyxw/Sagittarius.git` |
| 正式标签 | `v1.0.12`（不是本地工作副本的 candidate 标签） |
| 精确 commit | `7963f5cc023e5da2260bd53cd0dc36b153cbd86b` |
| Python / Julia Sagittarius 版本 | 均为 1.0.12 |
| Python / Julia | 3.12.3 / 1.11.9 |
| NumPy / SciPy | 2.5.5 / 1.18.1 |
| JuliaCall / JuliaPkg | 0.9.37 / 0.1.28 |
| CPU / GPU | Intel Core i7-14700KF / NVIDIA GeForce RTX 5070 Ti |
| GPU 报告总显存 | 16,303 MiB |
| 环境目录 | `artifacts/environments/m_minus1_v1_0_12/` |
| 工作线程 | Julia、OpenBLAS、OMP 和 Julia 预编译并发均为 2 |

安装后以 `direct_url.json` 确认 Git commit；以 active Julia project 确认独立项目。未使用 SDK 向上发现的研究仓库 Git 信息充当 SDK 来源证明。未修改根目录 `pyproject.toml`、`uv.lock`，未覆盖旧 Python/Julia 环境，也未修改上游源码。

允许复用下载和 Julia depot 编译缓存。因此下文“单次 SDK 调用”是新进程的首次测量，不是全冷缓存基准；本轮也未执行独立第二环境重建或完整上游测试套件。

## 3. 物理配置和验收口径

封闭二能级纯态、全基态、`hbar=1`、complex128，标准链：

- spacing = 1 um，C6 = 3 `(rad/us)*um^6`；
- 每原子 Omega = 2 rad/us，Delta = 0.4 rad/us；
- 演化 1 us，保存 21 个等距时间点；
- 自适应 Tsit5，`atol=rtol=1e-9`；
- full-space 使用 radius=0；reduced-basis 使用 blockade radius=1.1 um，排除最近邻双激发；
- 金融剩余期限不参与本阶段物理时间设置。

哈密顿量约定保持 `sum(Omega_i X_i/2) - sum(Delta_i n_i) + sum(C6/r_ij^6 n_i n_j)`。没有为了完成探测而减少输出点、放宽积分精度或更换物理参数。reduced 模型不是该有限相互作用完整模型的无误差等价物。

数值门槛沿用旧报告：独立参考布居误差 `<=1e-7`，平方范数偏差 `<=1e-7`，布居有限且位于 `[-1e-7,1+1e-7]`，同模型 CPU/CUDA 布居最大差 `<=1e-6`。上游投影工具用默认 `atol=1e-10`。

MCWF 独立用例使用 reduced 空间、激发态衰减率 gamma=0.1 us^-1、gamma_phi=0、100 条轨迹、seed=42、CPU。它不是与封闭系统等价的性能任务。小规模 sanity 使用上游默认候选门槛并在运行前冻结：trace `1e-6`、positivity `1e-7`、各观测量时间平均绝对误差的最大值 `0.08`。这个宽松筛查不是随机收敛或高精度物理验收。

## 4. 主要结果：16/20 原子 reduced-basis

| 原子数 | 实际基底维度 | 后端 | 单次 SDK/s | 整个子进程/s | CPU RSS 峰值/GiB | GPU 全设备峰值/GiB | 结果 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 16 | 2,584 | CPU | 3.9842 | 14.8871 | 1.265 | 不计为本进程显存 | 完成 |
| 16 | 2,584 | CUDA | 20.3036 | 31.6444 | 2.283 | 1.926 | 完成，对照通过 |
| 20 | 17,711 | CPU | 5.9486 | 14.1559 | 1.375 | 不计为本进程显存 | 完成 |
| 20 | 17,711 | CUDA | 21.0361 | 32.5306 | 2.326 | 2.551 | 完成，对照通过 |

16、20 原子的 CPU/CUDA 布居最大差均为 **3.8858e-16**。实际基底维度来自 SDK 初态及 simulation 元数据，并独立与最近邻排斥链的组合计数核对；不是将名义 `2^N` 当作执行维度。

- 四个高规模配置均未触发 timeout 或资源停止条件。
- 16/20 原子 full-space 和 MCWF 均按获批范围**未运行**，不是失败或预算耗尽。
- 本轮的高规模结果不能直接与旧版 full-space 超时计算加速比，因为空间不同。
- 本轮单次 SDK 计时中 CPU 快于 CUDA；未测预热后稳定性能、纯积分时间或 GPU kernel 加速比。

## 5. 小规模与 12 原子

### 5.1 单次 SDK 耗时

| 原子数 | 空间 | 维度 | CPU/s | CUDA/s |
| --- | --- | ---: | ---: | ---: |
| 4 | full | 16 | 4.5093 | 20.0123 |
| 4 | reduced | 8 | 3.5794 | 18.5599 |
| 8 | full | 256 | 4.8515 | 21.1258 |
| 8 | reduced | 55 | 3.7129 | 18.7931 |
| 12 | full | 4,096 | 5.1169 | 20.5935 |
| 12 | reduced | 377 | 3.7881 | 19.1392 |

上述所有配置均完成并通过同空间 CPU/CUDA 对照。12 原子 full-space CUDA 的本轮单次 SDK 耗时为 20.5935 s，旧报告为 98.3404 s；这是相同标准链任务上的历史观测差异，**不将一次测量归因为某个上游优化或视为稳定加速比**。依赖环境、启动/编译及设备负载也可能影响时间。

### 5.2 数值正确性与实际 CUDA 路径

- 1/2 原子标准链独立谱分解参考检查最大布居误差：**8.8773e-11**。
- 1/2/4/8 原子执行了额外 raw-state 范数检查；最大平方范数偏差：**7.2862e-10**。
- 小规模 CUDA raw-state 类型验证为 CuArray，retcode 成功，计时边界显式同步 CUDA；不是只依赖 `use_gpu=True` 声明。
- 所有封闭系统 CPU/CUDA 对照的最大布居差：**1.2212e-15**。
- 12/16/20 原子没有额外高维 raw-state 范数轨迹或独立高维真值。高规模验收限于已核查路径上的输出有效性、实际配置/维度、CPU/CUDA 一致性和资源成本。

### 5.3 上游 reduced 验证工具究竟验证什么

正式 V1.0.12 导出 `dense_vs_reduced_validation()`，实现位于安装包的 `sagittarius/api.py`，对应上游 `tests/test_dense_vs_reduced_validation.py`。

它对静态驱动、最多 10 原子的用例比较：

1. 完整稠密哈密顿量在保留基底上的投影 `P† H_full P`；
2. 直接构造的缩减哈密顿量；
3. 两个矩阵通过 SciPy 矩阵指数得到的演化态。

这验证投影模型构造一致性，**不验证 `exp(-i P†HP t)` 与完整演化后再投影等价，也不直接调用 Julia/CUDA ODE 求解器**。

本轮在 4/8 原子执行该工具，并额外使用独立 bit 构造和谱分解参考与实际 SDK 布居比较：

| 原子数 | 上游工具 | SDK vs 独立投影参考最大差 | full vs reduced 最大布居差 |
| --- | --- | ---: | ---: |
| 4 | 通过 | 8.3098e-11 | 0.1646808 |
| 8 | 通过 | 2.1887e-10 | 0.1668744 |
| 12 | 未调用（超出工具限制） | 未建立独立稠密参考 | 0.1668736 |

**结论：缩减投影模型的数值实现通过，但本标准链的物理截断偏差较大，不推荐 radius=1.1 um 作为原完整模型的默认高精度替代。** 旧报告 `7.3815e-6` 的 full/reduced 偏差来自另一组 4 原子强相互作用参数（C6=100、Omega=1 等），不能迁移到本轮 C6=3 的标准链。

## 6. 小规模 MCWF

| 原子数 | reduced 维度 | 主 SDK 调用/s | 子进程/s | MCWF–Lindblad 最大时间平均绝对误差 | 最大逐点差 | sanity |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 4 | 8 | 6.2930 | 20.9559 | 0.0036397 | 0.0124581 | 通过 |
| 8 | 55 | 6.7370 | 22.4294 | 0.0031015 | 0.0134427 | 通过 |

`open_system_sanity_checks()` 另外运行 Lindblad raw density、Lindblad 布居和同 seed 的 MCWF 对照；主 SDK 时间只计首次 MCWF 调用，子进程时间包含全部检查。后一次同 seed MCWF 不是独立随机复测。

Lindblad trace 最大偏差分别为 `1.1102e-16`、`2.2204e-16`，最小密度矩阵本征值分别约 `-1.0688e-12`、`-3.0235e-10`，通过已冻结容差。持久化元数据核实有效 seed=42、100 条轨迹、CPU 和 reduced 维度。

本轮没有多 seed/轨迹数扫描、抽样置信区间或独立大规模开放系统真值；因此只说明该具体配置通过小规模 sanity。未保留单轨迹输出，不声称分析了完整抽样不确定性。

## 7. 预算、失败和计量限制

- 主运行矩阵 **24 项全部成功**：20 项封闭系统 CPU/CUDA 用例、2 项投影参考检查、2 项 MCWF 用例。
- 受控命令（含安装、失败与重试）累计 **799.09 s，约 13.32 分钟**。首条受控命令始于 12:17:32，最后物理 worker 约在 12:32:44 完成；这不等于全部人工检查、实现及文档整理时间，但整体明显在 12 小时截止线内。
- 本项目回归测试：**25 passed**，覆盖原有监督器及新增矩阵限制、预算、独立项目、投影参考、汇总和重入保护。22 份 SDK 产物的后处理有效配置审计通过；审计不是新增仿真。
- 安装阶段保留两项非数值失败：
  1. 最初 CUDA 安装命令误用 `--backend`，正式版本 CLI 要求位置参数 `cuda`；修正本项目调用后成功。
  2. 本项目环境快照直接 JSON 序列化 Julia `DictValue` 失败；改用与上游 CLI 相同的代理对象字符串表示后成功。仅影响诊断 JSON，数值数组及验收仍使用严格数值 JSON。
- 没有删掉上述失败、覆盖其日志或因此放宽科学阈值；它们不是 Sagittarius 数值求解失败。
- 资源停止线保持进程树 RSS 8 GiB、可用 RAM 至少 3 GiB、GPU 总占用低于 80%且剩余至少 2 GiB。本轮受控命令的采样最大进程树 RSS 为约 **2.326 GiB**，最大 GPU 全设备占用约 **2.551 GiB**。
- 每秒采样可能漏掉短时峰值；RSS 加总可能重复计入共享页，GPU 读数包括桌面和其他进程，不代表本项目独占显存。
- SDK wall time 含构建、诊断、编译、演化、观测与传输等工作，不等于纯 ODE 积分；子进程时间另含初始化、额外正确性检查、序列化和监督开销。
- 每个性能配置仅一次主测量，无预热后重复均值、标准差或性能置信区间。

## 8. 复现与后续边界

专项入口：

```bash
.venv/bin/python experiments/m_minus1_v1_0_12_scaling.py --help
```

入口提供 `init`、`setup`、显式 `setup-retry`、`suite`、`worker`、`audit`、`summarize`。受控子进程使用独立环境的 Python，并显式设置独立 Julia 项目。根项目默认 `uv run` 仍锁定旧版本，不能当作本次 V1.0.12 的运行环境。

配置中的绝对截止线属于本次获批任务；将来复测应另行确认、新建运行目录并更新绝对时间，不应直接重用本目录或绕过预算。可以无需量子后端地重做产物审计和汇总，但这不等于重跑实验。

本轮结论仅为：**所测参数下 reduced-basis 16/20 原子 CPU/CUDA 可以完成；实际求解与小规模投影参考一致。** 未验证 16/20 full-space CUDA、新物理参数下的缩减误差、MCWF 高规模收敛、金融 PDE/Greeks、完整 QRC-PINN 闭环或量子优势。
