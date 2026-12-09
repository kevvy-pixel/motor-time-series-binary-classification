# 电机时序二分类实验

使用 4 秒、48 kHz 单通道电机声压录音进行 OK/NG 二分类。主模型将标准化 Log-Mel 声谱图经二维 CNN 编码为 99 × 192 的序列，再用 Mamba 建模并输出 NG 分数。本仓库收录实际使用的训练、评估、消融和绘图代码。

| 实验 | 入口 |
| --- | --- |
| 固定划分及主实验 | `freeze_motor_split.py`、`run_experiment.py`、`verify_and_report.py` |
| 第一批基线 | `run_baselines.py`（RBF-SVM、CNN＋GRU、ResNet-18） |
| 前端消融 | `run_frontend_ablation.py`（Log-Mel 线性投影、原始波形线性投影） |
| 三种子复验 | `run_multi_seed_validation.py`、`report_multi_seed_validation.py` |
| 扩展基线 | `run_extended_baselines.py`、`report_extended_baselines.py`（1D-CNN、1D-CNN＋Mamba、CNN＋BiGRU、CNN＋Transformer、MobileNetV2） |
| 补充分析 | `probe_duration_noise.py`、`tune_cnn_mamba_threshold.py` |

以上入口均位于 `code/`。训练集、验证集、测试集分别包含 902、193、194 条录音，训练种子为 42、43、44。主评估在验证集 OK 过杀率不高于 5% 的条件下最大化 NG 召回率，并将该阈值用于固定测试集。ROC-AUC 从连续分数计算。原始数据分组按文件名前缀和波形哈希进行。

## 安装

原实验使用 Windows、Python 3.12 和 PyTorch 2.5.1 CUDA 12.1。以下命令在仓库根目录运行。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

CPU 环境可将 PyTorch 索引改为 `https://download.pytorch.org/whl/cpu`，训练命令对应使用 `--device cpu`。

## 复现实验

将环境变量指向本地原始数据目录，该目录下应有 `OK/` 与 `NG/`。使用原版数据及原目录名可重新生成固定划分，脚本会校验该清单和每条录音的哈希。已有原始划分时，也可以将清单直接复制到 `data/电机数据集划分_seed42.json`。

```powershell
$env:MOTOR_AUDIO_ROOT = 'X:\path\电机测试数据过筛_20261124'
New-Item -ItemType Directory -Force data | Out-Null
python code/freeze_motor_split.py "$env:MOTOR_AUDIO_ROOT" data/电机数据集划分_seed42.json

python code/run_experiment.py --device cuda
python code/verify_and_report.py
python code/run_baselines.py --device cuda
python code/run_frontend_ablation.py --device cuda
python code/probe_duration_noise.py
python code/run_multi_seed_validation.py --device cuda
python code/report_multi_seed_validation.py
python code/run_extended_baselines.py --device cuda
```

补充基线的汇总脚本需要已有主报告的附录标记。可以创建本地报告骨架并生成实验表格和论文图。

```powershell
@(
    '# 电机声学二分类实验报告'
    '## 附录　统一 0.5 阈值'
) | Set-Content -Encoding utf8 results/电机声学二分类实验报告.md
python code/report_extended_baselines.py --report results/电机声学二分类实验报告.md
python code/plot_motor_paper_figures.py
python code/tune_cnn_mamba_threshold.py .
```

`run_extended_baselines.py --check --device cpu` 可在不读取数据集的情况下检查扩展模型的前向和反向计算。其余可视化代码包括标准化 CNN 输入、选定录音的原始 STFT、波形与时频图对照，以及 CNN＋Mamba 架构图。选定录音的拼图需要本地截图。两个历史 PPTX 生成脚本依赖原生成环境的 `@oai/artifact-tool`，PPTX 校验还需通过 `MOTOR_PPT_SKILL` 指定原环境的演示文稿工具目录。

原始 TDMS、数据划分清单、特征缓存、权重、逐条预测和本地环境由本机实验目录管理。实验使用的 PyTorch Mamba 文件保留来源，[Vision-Mamba-Experiments](https://github.com/kevvy-pixel/Vision-Mamba-Experiments) 的对应 Git blob 为 `689599e3f836ea6061d52eba62ceec7c04239b47`。
