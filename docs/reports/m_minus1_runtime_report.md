# M-1 环境与求解器核验报告

> 结论：**通过，但能力受限（passed with limits）**。
>
> CPU 基础、4/8 原子复现、小规模物理正确性和隔离环境重建已验证。CUDA 在已测试的 1/2/4/8/12 原子配置下完成数值对照；16 原子超时，20 原子按停止规则未执行。上游根目录缺失 NOTICE 的非数值失败经人工同意保留。
>
> 本报告不宣称量子优势，也不等同于 M4 的 20 原子 QRC-PINN 完整闭环验收。

## 1. 依据、确认与证据

- 依据：[M-1 前置核验需求](../requirements/m-1_prerequisite_verification.md)及[研究计划](../plan/Rydberg_QRC_PINN_Research_Plan.md)。
- 执行日期：2026-11-25，日志时间使用 UTC。
- 校准记录：`artifacts/runs/m_minus1_20261125_calibration/`。
- 正式记录：`artifacts/runs/m_minus1_20261125_formal/`。
- 汇总表：[solver_benchmark.csv](tables/solver_benchmark.csv)。
- 校准后已向用户提交具体物理用例和数值阈值；用户确认继续后才冻结 `configs/m_minus1.yaml` 并启动正式运行。未在失败后放宽标准、降低精度或缩短任务。

完整配置、环境、日志、原始数值结果、源码快照和 manifest 位于本地运行目录，受 `.gitignore` 管理。报告与 CSV 是可分享摘要；分享完整证据时应检查其中的机器路径等环境信息。

### 1.1 主要正式证据

| 文件（相对正式运行目录） | 内容 |
| --- | --- |
| `config.yaml` | 正式运行前冻结的配置与阈值 |
| `environment.json`、`environment_effective.json` | 初始及有效环境、包版本、VCS 来源与文件哈希 |
| `environment_files/` | Python 依赖锁文件及 Julia Project/Manifest 副本 |
| `budget_parent.json` | 校准阶段的累计耗时与证据哈希，防止新目录重置预算 |
| `metrics.json`、`logs/` | 实际命令、退出码、耗时、资源采样与失败记录 |
| `specs/`、`cases/`、`results/` | 每项用例的展开设置、检查结果和 Sagittarius 原始结果 |
| `suite.json` | 顺序执行和未执行项记录；超时最终状态以 metrics 为准 |
| `rebuild_setup.json`、`rebuild_verified.json` | 第二隔离环境的依赖版本与 Julia 文件哈希核验 |
| `upstream-tests-final.xml` | 最终环境下含 CUDA opt-in 的上游测试 |
| `project-tests-final.xml`、`project-tests-postreport.xml` | 本项目核验基础测试及报告汇总逻辑回归 |
| `formal_summary.json` | 机器可读汇总、逐用例状态和阶段判定 |
| `prior_solver_benchmark.csv` | 更新汇总表前保存的校准期表格，保留历史哈希对应版本 |
| `source_snapshots/`、`manifest.yaml` | 实现与配置快照及证据文件 SHA-256 清单 |

校准阶段的早期命令尚未启用源码快照，日志和运行环境仍保留；正式阶段已对受控命令保存实现与配置快照。

## 2. 实际环境与锁定边界

| 项目 | 核验结果 |
| --- | --- |
| 系统 | WSL2 Linux，内核 `6.6.114.1-microsoft-standard-WSL2` |
| CPU | Intel Core i7-14700KF |
| 系统可见 RAM | 16,637,784,064 bytes，约 15.50 GiB，而非计划设备表中的 32 GB |
| GPU | NVIDIA GeForce RTX 5070 Ti，`nvidia-smi` 报告 16,303 MiB 显存 |
| 驱动 | Linux/WSL 组件 610.57.01，KMD 610.88 |
| Python / uv / Julia | 3.12.3 / 0.11.16 / 1.11.9 |
| Sagittarius Python/Julia 包版本 | 1.0.8 |
| 实际 VCS 来源 | `https://github.com/Ouyxw/Sagittarius.git` |
| 精确 commit | `89ceac39181235a34d4b11501068c736f2e31ed8` |
| NumPy / SciPy | 2.5.5 / 1.18.1 |
| JuliaCall / JuliaPkg | 0.9.37 / 0.1.28 |
| OrdinaryDiffEq / LowOrderRK | 7.8.1 / 2.2.6 |
| SciMLBase / StaticArrays / DiffEqCallbacks | 3.58.0 / 1.9.25 / 4.19.6 |
| CUDA.jl | 6.2.0 |
| CUDA.jl 探测的 driver/runtime API 版本 | 13.3.0 / 13.3.0；不等于本地 Toolkit 安装版本 |
| 本地 nvcc | 未找到；未安装系统 Toolkit 或修改驱动 |
| 工作线程 | Julia、OpenBLAS、OMP 均为 2；预编译并发为 2 |

来源与复现约束：

1. 上游来源不同于研究计划列出的 `Qosmos-Technology/Sagittarius`。本次按获批方案使用上述 Ouyxw commit，不默认两个仓库等价。
2. `uv.lock` 由真实解析生成；安装后的 `direct_url.json` 确认相同 Git commit。
3. 本项目从 Git 依赖构建安装，使用包内 Julia backend resource；上游测试在独立 Git 副本中执行。核查时包内与源仓库的 Julia `src/` 文件及 `juliapkg.json` 无差异。
4. 主 Julia 项目位于 `artifacts/environments/m_minus1/julia/`，第二项目位于 `artifacts/environments/m_minus1/rebuild/julia/`。未修改全局 Julia 项目的依赖。
5. 两次环境使用共享下载和 Julia depot 缓存。已验证隔离项目重建，不声称全冷缓存或独立机器复现。
6. 上游 `version_info.build.source` 可能向上发现本研究仓库，故不用于判断 SDK commit；以锁文件、`direct_url.json` 和代码哈希为准。

## 3. 诊断、失败与测试

### 3.1 初始化问题

首次 CPU doctor 退出码为 `-11`，日志出现 JuliaCall 多线程信号处理警告。设置 `PYTHON_JULIACALL_HANDLE_SIGNALS=yes` 后 CPU doctor 和后续运行成功。该设置是有效规避措施，但不能据此唯一确定首次崩溃根因。受控超时由外层监督器处理，不依赖 worker 内部 Ctrl-C。

CPU-first 环境初始缺少 CUDA.jl，CUDA doctor 的 JSON 为 `available=false`，但 CLI 退出码为 0。安装独立项目的 CUDA profile 后，设备枚举、分配、functional 和稀疏后端探针通过。正式阶段又完成了实际动力学对照，未仅凭 doctor 或配置标志宣称 CUDA 可用。

首次校准另有一次本项目产物父目录未创建的保存错误；修正目录创建后重试成功。失败记录仍保留，不归咎于上游物理求解器。

### 3.2 上游测试

| 轮次 | 通过 | 失败 | 跳过 |
| --- | ---: | ---: | ---: |
| 初始依赖 | 620 | 9 | 9 |
| 修正兼容依赖后 | 628 | 1 | 9 |
| 最终环境，启用 CUDA opt-in | 632 | 1 | 5 |

依赖修正：

- 约束 `pulp>=3.3.0,<4`，实际为 3.3.2，兼容上游 `LpVariable(..., cat="Binary")` 与 CBC 用法。
- 加入上游打包测试所需的开发依赖 `twine`。

最终唯一失败：

```text
tests/test_packaging_artifacts.py::test_packaging_readme_and_license_match_repository_root
```

该测试逐字节比较仓库根目录与 Python 包目录的 README、LICENSE、NOTICE。锁定 commit 的根目录缺少 NOTICE，包目录存在一个空 NOTICE，导致 `FileNotFoundError`，并非数值计算失败。用户已同意将其作为已披露的非数值问题继续核验。未修改上游、未伪造 NOTICE、未删改失败测试；这也不构成许可证合规审查结论。

最终 5 个跳过项是 release wheel、sdist、卸载重装、CUDA wheel 和 wheel recipe 的显式 opt-in 发布测试。独立消费项目的 Python/Julia 环境重建已另行完成，但不宣称这 5 项也已通过。

本项目最终新增基础测试为 **17 passed**，覆盖参考计算、物理域检查、冻结配置、哈希、超时与退出码、后代进程、累计预算及超时汇总。其余里程碑的空测试骨架不计为已验证功能。

## 4. 物理用例与冻结阈值

### 4.1 约定

封闭二能级纯态，初态全基态，`complex128`、`hbar=1`。坐标为 um，物理时间为 us，角频率为 rad/us，C6 为 `(rad/us)*um^6`。

哈密顿量为：

```text
H = sum(Omega_i X_i / 2) - sum(Delta_i n_i) + sum(C6 / r_ij^6 n_i n_j)
```

Python 原子 i 对应独立参考中的 bit i。金融剩余期限不参与本阶段物理时间设置。保存时间网格不等于积分器内部步长。

### 4.2 正式用例

| 用例 | 配置 |
| --- | --- |
| 单原子共振 | Omega=2pi，Delta=0，C6=0，时长 1 us，21 点 |
| 单原子失谐 | Omega=2pi，Delta=1.7，C6=0，时长 1 us，21 点 |
| 双原子相互作用 | spacing=1，Omega=[2,1.3]，Delta=[0.4,-0.7]，C6=3，时长 1 us，21 点 |
| 标准链与规模探测 | spacing=1，C6=3，全局 Omega=2、Delta=0.4，时长 1 us，21 点，full-space |
| full/reduced 对照 | 4 原子，spacing=1，C6=100，Omega=1、Delta=0.3，时长 0.5 us，21 点，半径 0 与 1.1 um |

主求解器为自适应 Tsit5，`atol=rtol=1e-9`。4/8 原子跨方法参考为 Vern9，`atol=rtol=1e-11`。独立小规模真值为解析 Rabi 公式及独立构建的小矩阵谱分解；稠密参考实现只允许 1/2 原子。

| 检查 | 已冻结阈值 |
| --- | ---: |
| 1/2 原子独立参考布居最大绝对误差 | <= 1e-7 |
| 小规模平方范数最大偏差 | <= 1e-7 |
| 布居允许区间 | [-1e-7, 1+1e-7]，且全部有限 |
| CPU 4/8 跨求解器布居最大差 | <= 1e-6 |
| CPU/CUDA 布居最大差 | <= 1e-6 |
| 确定性独立进程复跑布居最大差 | <= 1e-10 |
| reduced 用例建议门槛 | 偏差 > 1e-3 时不推荐该缩减设置作默认 |

最后一项是模型截断偏差，不与积分器误差混为一谈。

## 5. 正确性与复现结果

### 5.1 校准收敛

| 用例 | tol=1e-5 | tol=1e-7 | tol=1e-9 |
| --- | ---: | ---: | ---: |
| 共振布居最大绝对误差 | 5.8141e-7 | 1.3590e-8 | 1.8455e-10 |
| 失谐布居最大绝对误差 | 6.4618e-7 | 1.3752e-8 | 9.8382e-11 |
| 双原子相互作用布居最大绝对误差 | 4.7011e-7 | 5.5677e-9 | 5.0851e-11 |

三组在本用例范围内均随容差收紧而收敛。正式独立参考检查重现了 `tol=1e-9` 的误差，并通过冻结门槛。

### 5.2 CPU、CUDA 与范数

| 检查 | 实测最大绝对差/偏差 | 判定 |
| --- | ---: | --- |
| CPU 4 原子 Tsit5 vs Vern9 | 1.5199e-10 | 通过 |
| CPU 8 原子 Tsit5 vs Vern9 | 5.5511e-10 | 通过 |
| CPU 8 原子独立进程复跑 | 0 | 通过；不据此要求所有平台逐位一致 |
| CPU/CUDA 共振 | 6.6613e-16 | 通过 |
| CPU/CUDA 失谐 | 5.5511e-16 | 通过 |
| CPU/CUDA 双原子相互作用 | 3.3307e-16 | 通过 |
| CPU/CUDA 4 原子标准链 | 3.3307e-16 | 通过 |
| CPU/CUDA 8 原子标准链 | 3.8858e-16 | 通过 |
| CPU/CUDA 12 原子标准链 | 1.3323e-15 | 通过；单次探测 |
| 正式 raw-state 检查的最大平方范数偏差 | 约 7.2863e-10 | 通过 |

范数由无观测量的 raw-state solution 在输出网格上直接计算，未用归一化后的 readout 概率替代。raw solution 同时检查了成功 retcode。CUDA 小规模原始状态类型为 `CuArray{ComplexF64, 1, CUDACore.DeviceMemory}`，并在计时边界同步 GPU，确认并非仅声明使用 GPU 或静默 CPU 回退。

12/16/20 原子 CPU 探测没有额外保存 raw-state 范数轨迹或建立独立高维真值；其验收范围是已验证求解路径上的有限布居、物理域、输出网格、有效配置与运行资源。12 原子另有 CPU/CUDA 对照。不能把高规模冒烟结果扩展为所有物理参数下的精度保证。

### 5.3 full/reduced 对照

- 4 原子完整空间维度：16；半径 1.1 um 的缩减空间维度：8。
- 相同物理参数和输出网格上的布居最大差：**7.3815e-6**。
- 两条路径的专用范数检查均通过。
- 该特定强相互作用用例低于 `1e-3` 建议门槛，但不是 full/reduced 的无误差等价证明。
- 后续改变几何、脉冲、C6 或演化时长时必须重新核查；默认仍建议 full-space。

### 5.4 第二环境重建

- 在 `artifacts/environments/m_minus1/rebuild/.venv/` 使用同一 `uv.lock` 新建 Python 环境。
- 将已保存的 Julia Project/Manifest 复制到第二独立项目并执行 `Pkg.instantiate()`。
- 对比安装包版本，确认一致；确认实际 active Julia project 为第二项目，Project/Manifest 的哈希与保存版本一致。
- 在第二环境运行共振和 8 原子链，参考差分别为 **0、0**；范数与小规模解析参考检查通过。
- 下载和编译缓存允许复用，不等同于冷缓存安装或跨机器验证。

## 6. 性能、规模与停止条件

### 6.1 预热后计时

每组 1 次冷运行后，进行 3 次预热后运行。下表为 **SDK `sim.run` 级 wall time**，不是纯 ODE 积分时间。

| 原子数 | 后端 | 预热后中位数/s | 样本标准差/s | 重复数 |
| --- | --- | ---: | ---: | ---: |
| 4 | CPU | 1.2003 | 0.1218 | 3 |
| 4 | CUDA | 1.4580 | 0.0118 | 3 |
| 8 | CPU | 1.2757 | 0.1257 | 3 |
| 8 | CUDA | 3.5398 | 0.0925 | 3 |

这些数值包含 SDK 诊断、问题构建相关工作、观测与传输。当前测量未分离纯积分耗时，不能用此表声称 GPU kernel 加速或量子优势；在本测试口径下 CUDA 没有胜过 CPU。

### 6.2 高规模探测

每个高规模配置先运行一次，没有重复试验置信区间。

| 原子数 | 后端 | SDK 单次运行/s | 整个子进程/s | CPU RSS 采样峰值/GiB | GPU 全设备占用峰值/GiB | 结果 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 12 | CPU | 5.3311 | 13.1113 | 1.317 | 不作本进程显存计量 | 完成 |
| 16 | CPU | 13.8601 | 21.7870 | 1.515 | 不作本进程显存计量 | 完成 |
| 20 | CPU | 143.6890 | 156.2656 | 2.804 | 不作本进程显存计量 | 完成 |
| 12 | CUDA | 98.3404 | 108.2435 | 2.270 | 1.740 | 完成，并通过 CPU 对照 |
| 16 | CUDA | 未完成 | 605.1641 | 2.345 | 2.566 | 达到 600 s 上限后终止，含清理宽限 |
| 20 | CUDA | 未运行 | — | — | — | 前一级超时，按顺序停止规则不启动 |

20 原子 CPU 运行使用 full-space，维度 `2^20=1,048,576`，未构造高维稠密哈密顿量。它只验证本表的标准动力学用例，**不构成 20 原子输入编码、特征导数、读出拟合和金融 PDE 验证闭环**。

CUDA 16 原子超时不意味着显存不足或设备不支持 16 原子；本次结果只说明指定任务在指定时间预算内未完成。源码检查发现 `_state_probability` 的 CUDA 分支在逐基态观测循环中调用 `Array(state)`，提示主机传输可能是瓶颈；尚未做分阶段 profiler 归因，因此这只是待验证的性能线索。本任务未修改上游或通过更改输出网格绕过瓶颈。

### 6.3 资源预算与计量限制

- 跨校准及正式阶段的受控命令累计上限 120 分钟；当前约 **42.8 分钟**，准确值见 `formal_summary.json`。
- 安装/编译命令上限 30 分钟，测试上限 20 分钟，单个物理 worker 上限 600 秒。
- 进程树 RSS 达到 8 GiB、系统可用 RAM 低于 3 GiB、GPU 总占用达到 80% 或剩余不足 2 GiB 时停止。
- 约 1 秒采样，峰值可能漏掉短暂分配；不是无越限的硬保证。
- RSS 求和覆盖后代进程，可能重复计入共享页。校准早期曾使用同进程组 RSS，工具差异记录在各命令 metadata。
- GPU 计量是整个设备的占用，包含桌面和其他负载；不能解释为本项目独占显存。
- 子进程级时间包含启动、编译、运行及监督清理；`sim.run` 时间另行记录；原始状态范数检查为额外运行，不混入 SDK 主运行时间。
- 校准用例共享进程，其整进程峰值不复制为每项校准的独立峰值；CSV 中命令、物理运行和用例判定分行保存。

## 7. 逐项需求验收

| 需求 | 判定 | 证据与限制 |
| --- | --- | --- |
| REQ-M1-001 环境盘点 | 完成 | 初始/有效环境、版本与设备记录 |
| REQ-M1-002 依赖锁定 | 完成 | 精确 commit、真实锁文件、Julia 快照与第二项目重建 |
| REQ-M1-003 能力清单 | 完成于本次范围 | 初态、局域/全局常数控制、单体布居、索引、单位、full/reduced、实际后端；不覆盖全部波形和开放系统 |
| REQ-M1-004 诊断与上游测试 | 完成，保留例外 | 最终 632 通过 / 1 已披露非数值失败 / 5 opt-in 跳过 |
| REQ-M1-005 小规模正确性 | 通过 | 独立参考、收敛与 raw-state 范数 |
| REQ-M1-006 CPU 4/8 复现 | 通过 | 两组预热后各 3 次，8 原子独立进程复跑 |
| REQ-M1-007 CUDA 一致性 | 已测试范围通过 | 1/2/4/8/12 原子；16 原子超时，20 未执行 |
| REQ-M1-008 求解器精度 | 通过于本次范围 | Tsit5 容差扫描，4/8 原子 Vern9 更紧参考；不等于 PDE 二阶导数精度验收 |
| REQ-M1-009 分级扩展 | 完成，能力受限 | CPU 到 20；CUDA 到 12，16 超时和 20 未执行均有原因 |
| REQ-M1-010 full/reduced | 完成 | 4 原子 16→8 维及显式截断偏差 |
| REQ-M1-011 性能与资源 | 完成于所披露口径 | 冷/预热后区分，子进程资源；纯积分时间未单独分离 |
| REQ-M1-012 预算与失败 | 完成 | 预算跨阶段承接，超时实际触发并清理；原始失败保留 |
| REQ-M1-013 可追溯与复现 | 完成于本机范围 | 配置与源码快照、manifest、独立进程和第二环境；未做跨机器复现 |

## 8. 复现入口与后续推荐

### 8.1 入口

```bash
uv sync --locked --group dev
uv run python experiments/m_minus1_runtime.py --help
```

核验入口提供 `init`、`command`、`formal-suite`、`case`、`snapshot`、`rebuild-suite`、`verify-rebuild`、`summarize-formal` 等子命令。正式目录中的 `metrics.json` 保存本次准确命令和环境覆盖；不应直接覆盖已有结果目录。

新建正式目录的示例（会执行实验，必须按项目规范另行确认）：

```bash
RUN=artifacts/runs/<new_run_id>
uv run python experiments/m_minus1_runtime.py init \
  --run-dir "$RUN" --phase formal \
  --budget-parent artifacts/runs/m_minus1_20261125_calibration
uv run python experiments/m_minus1_runtime.py formal-suite --run-dir "$RUN"
```

`formal-suite` 顺序执行并记录失败，不意味着每项均通过；必须查看用例状态。相同目录重入不会自动重试失败用例或覆盖已完成结果。新目录也会承接指定校准目录的历史预算。

第二环境重建的执行顺序是：保存主环境 snapshot，通过 `command` 监督 `env UV_PROJECT_ENVIRONMENT=<second_venv> uv sync --locked --group dev`，再执行 `rebuild-suite`。后者从 snapshot 恢复独立 Julia Project/Manifest、instantiate 并复跑；具体命令已保存在正式目录中。

### 8.2 推荐后续默认值

- **CPU、full-space、complex128、自适应 Tsit5、atol=rtol=1e-9**，沿用明确单位与线程设置。
- M2 从 4/8 原子开始，不因本次 CPU 20 原子完成而直接扩到大量金融配点。
- CUDA 只在已验证范围内按需使用；当前成本不支持将其设为默认性能路径。
- blockade reduced 仅作为带偏差审计的可选近似，不默认替代完整空间。
- 后续有限差分二阶导数仍须独立校准，不能由动力学布居误差直接推定。
- 向上游反馈 NOTICE 一致性和 CUDA 观测路径的性能线索；修复不包含在本次范围内。

### 8.3 后续复测（不改写本报告历史结论）

2026-12-01 的 [Sagittarius V1.0.12 分级耗时复测](m_minus1_v1_0_12_scaling_report.md)已完成：16/20 原子 **reduced-basis** CPU/CUDA 均完成并通过同模型数值对照；4/8/12 原子 full/reduced 截断偏差约 0.165–0.167。该复测没有运行 16/20 原子 full-space CUDA，不能据此将本报告的 full-space 超时/未运行项改为通过，也不能将缩减模型视为原完整模型的高精度替代。

## 9. 最终结论

**M-1：通过，但能力受限。** 已具备继续推进解析数学参考、经典基线及后续 4/8 原子量子闭环的可信运行基础。

已验证的是特定版本、设备、物理配置和预算下的数值能力与成本；尚未验证 16/20 原子 CUDA 完成能力、跨机器复现、PDE 特征导数、金融定价精度、20 原子 QRC-PINN 闭环或任何量子加速结论。
