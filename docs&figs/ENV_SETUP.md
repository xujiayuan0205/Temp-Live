# 多模型运行环境落地方案（4 套环境）

本文档用于在同一台机器上稳定运行你当前对比实验中的全部模型。核心策略是：

- 按依赖代际拆分为 4 个独立 Conda 环境
- 固定数据切分和随机种子，保证结果可比
- 分批次运行，统一结果落盘格式

---

## 1. 环境矩阵（模型 -> 环境）

| 环境名 | 主要模型 | 说明 |
|---|---|---|
| `env_modern_ml` | ARIMA/SARIMA、Prophet、LightGBM/XGBoost | 现代统计/树模型依赖，Python 新版本 |
| `env_torch111` | LSTM/GRU、TCN、Vanilla Transformer、PatchTST(纯 backbone) | 以 Torch 1.11 为主的深度学习环境 |
| `env_informer_legacy` | Informer/Autoformer | 旧版长序列模型依赖（更老的 numpy/pandas/sklearn） |
| `env_mtgnn_legacy` | MTGNN、Graph Attention LSTM（可选） | 图时序模型环境；若该环境下 PyTorch 导入失败（如 iJIT_NotifyEvent），脚本已改为用 `env_torch111` 跑 MTGNN / Graph Attention LSTM |

---

## 2. 文件说明

本目录下已提供 4 个草案文件：

- `environment.modern_ml.yml`
- `environment.torch111.yml`
- `environment.informer_legacy.yml`
- `environment.mtgnn_legacy.yml`

> 说明：这是“可落地草案”，优先保证可安装和可运行；若某仓库强依赖更老版本，再在对应环境内局部下调版本。

---

## 3. 一键创建环境

在仓库根目录（本项目的 `Temp-Live/`）下执行：

```bash
conda env create -f environment.modern_ml.yml
conda env create -f environment.torch111.yml
conda env create -f environment.informer_legacy.yml
conda env create -f environment.mtgnn_legacy.yml
```

如已存在可更新：

```bash
conda env update -f environment.modern_ml.yml --prune
conda env update -f environment.torch111.yml --prune
conda env update -f environment.informer_legacy.yml --prune
conda env update -f environment.mtgnn_legacy.yml --prune
```

---

## 4. 推荐运行顺序（分批）

1. `env_modern_ml`（先确认数据和指标流程）
2. `env_torch111`（主要深度学习 baseline）
3. `env_informer_legacy`
4. `env_mtgnn_legacy`

---

## 5. 每个环境的执行模板

### 5.1 modern_ml

```bash
conda activate env_modern_ml
cd /path/to/Temp-Live
python codes/run_comparison_experiments.py --models arima_sarima prophet xgboost_lightgbm
```

### 5.2 torch111

```bash
conda activate env_torch111
cd /path/to/Temp-Live
python codes/run_comparison_experiments.py --models lstm_gru tcn vanilla_transformer patchtst_backbone
```

### 5.3 informer_legacy

```bash
conda activate env_informer_legacy
cd /path/to/Temp-Live
python codes/run_comparison_experiments.py --models informer_autoformer
```

### 5.4 mtgnn_legacy（或改用 env_torch111）

若 `env_mtgnn_legacy` 下 PyTorch 导入报错（如 `undefined symbol: iJIT_NotifyEvent`），可直接用 `env_torch111` 跑 MTGNN 与 Graph Attention LSTM：

```bash
conda activate env_torch111
cd /path/to/Temp-Live
python codes/run_comparison_experiments.py --models mtgnn graph_attention_lstm
```

原 env_mtgnn_legacy 方式（仅当该环境内 `import torch` 正常时）：

```bash
conda activate env_mtgnn_legacy
cd /path/to/Temp-Live
python codes/run_comparison_experiments.py --models mtgnn graph_attention_lstm
```

---

## 6. 结果可比性的强约束（必须统一）

- 固定同一份 session 切分（建议落盘）
- 固定 `seed`（如 42）
- 固定评估脚本和指标
- 固定目标定义（4-step）
- 固定结果目录结构（每模型单独目录）

---

## 7. 常见问题

### Q1. GPU 不可用怎么办？

- 把 `environment.*.yml` 中 `pytorch-cuda=...` 删掉，改为 CPU 版：
  - 保留 `pytorch`
  - 新增 `cpuonly`（在 `pytorch` channel 可用时）

### Q2. 某老仓库版本过旧无法安装？

- 先用当前草案运行；若失败，再在对应环境里局部降级：
  - `numpy/pandas/scikit-learn`
  - `torch`（Informer/MTGNN 可能需要更老）

### Q3. Prophet 运行慢/下载 Stan？

- 首次会编译或下载依赖，耐心等待。
- 可在环境内先跑 `python -c "import prophet"` 预热。

---

## 8. 你下一步建议

先执行第 3 节创建环境，然后每个环境跑一次 `--models` 子集。如果你愿意，我下一步可以继续帮你补一个 `run_all_batches.sh`，一条命令串行跑完 4 批并汇总结果。

