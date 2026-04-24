# Temp-Live 项目

直播间 GMV 预测项目 - 基于 PatchTST 的多模态融合模型

本仓库面向**直播带货场景下的成交额（GMV）预测**：从多场直播的时序行为、选品与场次属性、口播文本等多源信息中建模，预测未来步的 GMV 变化（增量 / ΔGMV）。核心模型 **Graph OMVD V2** 以 **PatchTST** 为时序骨干，并结合图结构、事件编码与多模态融合等模块；同时提供传统统计、树模型与多种深度学习 baseline 的对比实验管线，以及数据预处理、训练、验证与消融脚本。

**数据与预训练权重**：完整数据集与预训练好的模型 checkpoint 体积过大，**未包含在本仓库中**。

## 📁 项目结构

```
Temp-Live/                      # 仓库根（data/、log/、docs&figs/ 等）
├── codes/                      # Python 源码与配置
│   ├── config.py               # 路径与超参（定义 PROJECT_ROOT = 本目录上一级）
│   ├── experiment_models_config.py
│   ├── run_comparison_experiments.py
│   ├── utils.py
│   ├── models/
│   ├── preprocessing/
│   ├── tools/
│   ├── train/
│   └── val/
├── checkpoints/                # 模型权重 .pth（训练默认保存于此）
├── data/                       # 数据集与映射（含 raw/、processed/）
├── docs&figs/
├── envs/
├── log/
├── results/
├── run_comparison_all_envs.sh
└── README.md
```

## 🚀 快速开始

### 1. 环境配置

```bash
# 根据需要使用不同的 conda 环境
conda env create -f envs/environment.torch111.yml
conda activate env_torch111
```

### 2. 数据准备

数据与权重均使用**相对仓库根目录**的路径（由 `codes/config.py` 解析 `PROJECT_ROOT` 后拼接）：

| 用途 | 默认位置 |
|------|----------|
| 原始场次等数据 | `data/raw/`（如预处理脚本中的 `RAW_DATA_PATH`） |
| 预处理产出（`processed_data.pkl`、`stats.pkl`、文本特征 CSV 等） | `data/processed/` |
| 商品映射等小文件 | `data/` 下各 txt/json |
| 训练保存的模型权重（`.pth`） | `checkpoints/`（即 `MODEL_SAVE_PATH`） |
| 实验与验证输出 CSV 等 | `results/` |
| 可选：本地 LLM（口播分类、商品分类等脚本） | `data/external_models/`（见 `codes/config.py` 中 `EXTERNAL_MODELS_DIR`） |

将他人提供的数据集/权重放到上表对应目录即可；如需自定义，可改 `codes/config.py` 中的路径常量。完整数据与预训练 checkpoint 默认不在仓库内，见文首说明。

### 2.1 预处理流水线（自原始数据到 `processed_data.pkl`）

按依赖关系建议顺序如下（路径均相对仓库根目录）：

1. **原始数据**：将场次等数据放入 `data/raw/`，并保证预处理所需辅助文件齐全（例如 `data_preprocess.py` 会用到 `data/livestream_anchors.csv`、`data/goods_id_name_mapping_with_category_v4.txt` 等，详见脚本内常量）。
2. **（可选）商品分类** — 需本地大模型，耗时较长：  
   `python codes/preprocessing/classify_goods_by_keywords_v4.py`  
   用于生成/更新商品 ID 与类别映射（输出写入 `data/` 下映射文件，供后续步骤使用）。
3. **（可选）口播文本特征** — 需将口播数据放在 `data/raw/explain.json`，并将本地 GLM 模型置于 `data/external_models/glm-4-9b-chat/`（与 `prepare_text.py` 中 `MODEL_PATH` 一致）：  
   `python codes/preprocessing/prepare_text.py`  
   生成口播五类标签等，输出至 `data/processed/`（与 `config.TEXT_FEATURES_CSV` 一致）。
4. **核心：构建训练用 pickle**：  
   `python codes/preprocessing/data_preprocess.py`  
   无命令行参数，直接运行；从 `data/raw/` 与上述映射/文本特征生成 `data/processed/processed_data.pkl`、`stats.pkl` 等。
5. **（可选）数据集统计报告**：  
   `python codes/preprocessing/dataset_statistics.py --help`  
   支持 `--data_path`、`--blacklist`、`--seed`、`--out`、`--format` 等。

其他脚本：`codes/preprocessing/convert_feature_names.py` 用于将 `docs&figs/selected_features.txt` 等特征名转为带业务含义的展示（与论文/图表整理相关，不参与训练数据构建）。

### 3. 训练模型

```bash
# 训练主模型（OMVD V2）
python codes/train/train_graph_omvd_v2.py --epochs 50 --lr 1e-4

# 使用特定 GPU
CUDA_VISIBLE_DEVICES=7 python codes/train/train_graph_omvd_v2.py --epochs 50 --lr 1e-4 --gpu 0
```

### 4. 验证模型

```bash
python codes/val/validate_session.py --help
```

### 5. 运行对比实验

对比实验依赖**多套 Conda 环境**（不同模型栈互不兼容），需分别创建。YAML 位于 `envs/`：

| 环境名（示例） | 创建命令 | 典型用途 |
|----------------|----------|----------|
| `env_torch111` | `conda env create -f envs/environment.torch111.yml` | 主模型 Graph OMVD V2、LSTM/GRU、TCN、Transformer 系等 |
| `env_modern_ml` | `conda env create -f envs/environment.modern_ml.yml` | XGBoost/LightGBM、ARIMA/SARIMA、Prophet |
| `env_informer_legacy` | `conda env create -f envs/environment.informer_legacy.yml` | Informer / Autoformer |
| `env_mtgnn_legacy` | `conda env create -f envs/environment.mtgnn_legacy.yml` | MTGNN 等（若该环境下 PyTorch 导入异常，可改用 `env_torch111`，见 `docs&figs/ENV_SETUP.md`） |

一键按模型切换环境并顺序跑 baseline，使用仓库根目录脚本（内部为 `conda run -n <env> python codes/run_comparison_experiments.py ...`）：

```bash
# 仅跑指定若干模型（否则脚本会按内置列表依次跑多个模型）
bash run_comparison_all_envs.sh --models xgboost_lightgbm lstm_gru

# 常用参数（详见脚本内注释）
bash run_comparison_all_envs.sh --output_csv results/my_run.csv --data_path /path/to/processed_data.pkl --gpu 0 --seed 42 --models graph_omvd_v2

# 若 conda 不在默认 PATH（例如使用 miniconda 安装目录）
CONDA_ROOT=$HOME/miniconda3 bash run_comparison_all_envs.sh --models lstm_gru
```

也可在**已激活的对应环境**中直接调用：

```bash
python codes/run_comparison_experiments.py --models lstm_gru tcn --gpu 0 --seed 42
```

更细的环境矩阵、分批运行顺序与结果可比性约束见 **`docs&figs/ENV_SETUP.md`**。

### 6. 消融实验与训练日志可视化

**Remove-one 消融**（Graph OMVD V2，依次关闭 OMVD / 图 / 事件 / 融合 / 后处理等模块，结果写入 CSV）：

```bash
python codes/train/run_graph_omvd_v2_remove_one_ablation.py --help

# 示例
python codes/train/run_graph_omvd_v2_remove_one_ablation.py --data_path data/processed/processed_data.pkl --gpu 0 --seed 42
# 指定输出：--output_csv results/ablation.csv；跳过黑名单：--no_blacklist
```

**从训练日志绘制 loss 曲线**（解析 `log/train.log` 中的 `Epoch` / `Train Loss` / `Val Loss`）：

```bash
python codes/val/visualize_training.py --help

# 示例（默认读取 log/train.log，图保存到 docs&figs/training_loss.png）
python codes/val/visualize_training.py --log_path log/train.log --output 'docs&figs/training_loss.png' --no-show
```

## 📊 可视化

```bash
# 绘制训练曲线
python codes/tools/plot_training_loss.py

# 生成论文图表
python 'docs&figs'/generate_fig4_3.py
```

## 🔧 工具脚本

| 脚本 | 说明 |
|------|------|
| `codes/tools/analyze_data.py` | 数据分布与相关性诊断 |
| `codes/tools/export_session_npz.py` | 导出场次数据用于可视化 |
| `codes/tools/feature_name_mapping.py` | 特征名与业务含义映射 |
| `codes/tools/feature_selection_analysis.py` | 时序特征相关性 / 特征选择 |
| `codes/tools/find_sessions.py` | 查找可用场次数据 |
| `codes/tools/plot_training_loss.py` | 绘制训练曲线 |

## 📝 说明

- **数据与权重**：默认放在仓库根下 `data/`、`checkpoints/` 等目录，由 `codes/config.py` 统一配置；**完整数据集与预训练 checkpoint 因体积过大未随仓库分发，需要时请联络作者**（见文首）。
- **模型检查点**：保存在 `codes/config.py` 中指定的 `MODEL_SAVE_PATH`
- **日志**：运行日志保存在 `log/` 目录

## 📚 参考文档

- `docs&figs/ENV_SETUP.md` - 环境配置说明
- `docs&figs/paper_content_outline.md` - 论文内容大纲
