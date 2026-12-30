# SkyDiffusion · 昇腾 910B3 联合训练指南

## 1. 准备训练环境

| 服务器状态 | 执行顺序 |
| --- | --- |
| **已建立环境** | **1.1 激活原环境 → 1.3 检查设备 → 第 2 节** |
| 尚未建立环境 | 1.2 创建环境 → 1.3 检查设备 → 第 2 节 |

先在 Linux 服务器的 Bash 终端中进入含有 `train_910b.py` 的外层项目目录。请将示例路径换成实际路径。

```bash
cd "$HOME/SkyDiffusion-910B"
```

### 1.1 已建立环境（当前服务器）

沿用上次测试通过的 Python 环境，无需重新安装依赖。若当前终端已经激活该环境，直接进入 **1.3**。

```bash
conda activate sky910b
```

`sky910b` 是项目配置中的环境名。若实际名称不同，可用 `conda env list` 查看并替换。使用容器或其他虚拟环境时，沿用上次测试的激活方式。**跳过 1.2，继续 1.3。**

### 1.2 尚未建立环境（仅首次部署）

先确认服务器已安装昇腾驱动和 CANN。[项目环境文件](skydiffusion-main/environment-910b.yml) 面向 CANN 8.5.x，使用 Python 3.10、PyTorch 2.7.1 和 torch-npu 2.7.1.post2。其他 CANN 版本请先核对[昇腾版本配套表](https://github.com/Ascend/pytorch/blob/master/COMPATIBILITY.md)。

版本匹配后，在项目根目录创建并激活环境。

```bash
conda env create -f skydiffusion-main/environment-910b.yml
conda activate sky910b
python -m pip check
```

若基础镜像已配好 PyTorch 和 torch-npu，仅缺少项目依赖，可跳过上述创建命令，在镜像的 Python 环境中执行 `python -m pip install -r skydiffusion-main/requirements-910b.txt`，然后执行 `python -m pip check`。

### 1.3 加载运行环境并检查设备（两种情况共用）

在已激活的终端中加载 CANN 和项目变量。以下脚本会检查常见的 CANN 安装位置，并保留当前终端已设置的 `WHU_ROOT`。若 CANN 安装位置不同，请使用服务器上已验证的 `set_env.sh` 路径。保留调度器设置的 `ASCEND_RT_VISIBLE_DEVICES`，本项目使用一张 910B3。

```bash
npu-smi info
if [ -z "${ASCEND_HOME_PATH:-}" ]; then
  for script in /usr/local/Ascend/cann/set_env.sh \
                /usr/local/Ascend/ascend-toolkit/set_env.sh \
                "$HOME/Ascend/cann/set_env.sh" \
                "$HOME/Ascend/ascend-toolkit/set_env.sh"; do
    if [ -f "$script" ]; then
      source "$script"
      break
    fi
  done
fi

test -f .env || cp .env.example .env
whu_root_before_load="${WHU_ROOT:-}"
set -a
source .env
set +a
export SKY_DEVICE=npu
if [ -n "$whu_root_before_load" ]; then
  export WHU_ROOT="$whu_root_before_load"
fi
unset whu_root_before_load
```

检查当前 Python 环境能否访问 NPU，以及 OpenCV 是否支持 OpenEXR 深度图。

```bash
python - <<'PY'
import cv2
import torch
import torch_npu

assert torch.npu.is_available(), "请检查 CANN 环境和 NPU 可见性"
print("PyTorch", torch.__version__)
print("NPU", torch.npu.get_device_name(0))
exr = next((line.strip() for line in cv2.getBuildInformation().splitlines()
            if "OpenEXR" in line), "")
assert exr and "NO" not in exr.upper(), "请检查 OpenCV 的 OpenEXR 支持"
print(exr)
PY
```

确认终端显示 NPU 型号和 OpenEXR 支持信息后，在同一终端继续第 2 节。若服务器已有数据，可直接从 **2.2** 核对路径。

## 2. 放置和检查 WHU-OMVS 数据集

### 2.1 数据放在哪里

**默认位置为项目根目录下的 `skydiffusion-main/datasets/WHU_OMVS/`。** 数据已在服务器其他位置时可直接使用原目录，按第 2.2 节设置路径，无需复制原图。

还没有数据时，从 [WHU-OMVS 官方页面](https://gpcv.whu.edu.cn/data/WHU_OMVS_dataset/WHU_dataset.htm) 获取 [train.zip](https://gpcv.whu.edu.cn/data/WHU_OMVS_dataset/train.zip) 和 [test.zip](https://gpcv.whu.edu.cn/data/WHU_OMVS_dataset/test.zip)。在项目根目录执行 `mkdir -p skydiffusion-main/datasets/WHU_OMVS`，将解压后的目录按下图放置。文件名取自当前清单。

```text
SkyDiffusion-910B/
├── .env
├── train_910b.py
└── skydiffusion-main/
    └── datasets/
        └── WHU_OMVS/                    ← WHU_ROOT 指向这一层
            ├── train/train/
            │   ├── area1/
            │   │   ├── images/4/013_001.png
            │   │   ├── cams/4/013_001.txt
            │   │   ├── depths/4/013_001.exr
            │   │   └── masks/4/013_001.png
            │   ├── area4/
            │   ├── area5/
            │   └── area6/
            └── test/test/
                └── area2/
                    ├── images/4/027_015.png
                    └── cams/4/027_015.txt
```

保留 `train/train`、`test/test` 两级同名目录和相机编号子目录。联合训练的三张源图和一张目标图都要有相同相机编号、相同文件名主干的 TXT 标定、EXR 深度和 PNG 掩码。掩码放入每个训练区域的 `masks/` 子目录，尺寸须与原图一致。若之前只上传过 `images/`、`cams/`、`depths/`，请从原始数据集补齐 `masks/`。

| 用途 | 区域 | 组数 | 必需目录 |
| --- | --- | ---: | --- |
| 联合训练 | Area1、4、5、6 | 4,306 | `images/`、`cams/`、`depths/`、`masks/` |
| 纠偏校准 | Area1、4、5、6 | 16 | `images/`、`cams/`、`depths/` |
| 验证 | Area2 | 20 | `images/`、`cams/` |
| 示例预测 | Area2 | 40 | `images/`、`cams/` |

项目已包含 [4,306 组训练清单](skydiffusion-main/data_splits/whu_large/train_manifest.json) 和[筛选报告](skydiffusion-main/data_splits/whu_large/report.json)。每组包含三张斜视源图和一张下视目标图，训练与校准无共享帧。目标图和深度标签用于监督，预测只读取源图和相机标定。数据使用和引用请参阅官方说明及 [WHU-OMVS 原论文](https://doi.org/10.1016/j.isprsjprs.2023.08.015)。

### 2.2 设置数据根目录

数据放在默认位置时，沿用 `.env` 中的 `WHU_ROOT=datasets/WHU_OMVS`。这个相对路径以内层 `skydiffusion-main/` 为基准。

数据保存在服务器数据盘时，请在加载 `.env` **之后**设置绝对路径。例如，一张训练图位于 `/data/WHU_OMVS/train/train/area1/images/4/013_001.png`，则执行以下命令。

```bash
export WHU_ROOT=/data/WHU_OMVS
```

长期使用该路径时，可将它写入外层 `.env` 的 `WHU_ROOT`。请指向同时包含 `train/` 和 `test/` 的目录。

### 2.3 检查清单和文件

```bash
python pack_v64.py --check
```

默认检查 `large` 清单的文件是否存在且非空。确认输出包含 `4306 train, 16 holdout, 20 validation, 40 prediction groups`。如果提示缺文件，先核对 `WHU_ROOT`、目录层级和相机编号。

## 3. 联合训练命令

### 3.1 训练配置

**共享残差编码器、6 层多视角 Transformer、粗细两级几何投影匹配、BEV Feedback 和双尺度体素融合在同一个模型中联合训练。** 使用 `--branch feedback` 从头训练时自动启用，沿用原环境即可。每批数据计算一次联合损失，执行一次反向传播，由同一个 AdamW 优化器更新参数。

Transformer 在 96×48 网格上交换三张源图的特征，结果分别加到 192×96 的粗粒度特征和 384×192 的细粒度特征上。两级继续使用相机标定，逐个深度候选投影到邻图做匹配。BEV Feedback 将目标视角的证据送回细粒度网络。最终在 768×384 原图网格上渲染并计算 RGB 损失。

| 设置 | 本次取值 |
| --- | --- |
| 初始权重 | 随机初始化，从头训练 |
| 训练集 | 新训练默认 `large`，每轮 4,306 组。显式指定 `--split small` 可用原来的 48 组 |
| 几何监督 | 同时监督粗级深度、细级深度和目标高度，损失权重分别为 0.0005、0.001 和 0.0002 |
| 输入和输出 | `native`，宽 768、高 384 |
| Batch Size | 4，每轮更新 1,077 次，末批保留 2 组 |
| 体素融合 | 自身、六邻域和 2×2×2 粗体素三组特征，通道为 96 → 128 → 64 → 32 |
| 高斯参数预测 | 80 通道输入，经 128 通道共享投影后分别预测几何 7 维、不透明度 1 维和颜色残差 3 维 |
| 学习率与随机种子 | `1e-4`、`14` |
| 训练轮数 | 100，可按实验预算修改 |
| 输出目录 | `runs/whu_joint_mvt_voxel`，新训练需使用尚不存在的目录 |

### 3.2 启动训练

在第 1、2 节配置好的同一终端中执行这一条命令。

```bash
python train_910b.py \
  --device npu \
  --branch feedback \
  --resolution native \
  --batch-size 4 \
  --num-workers 1 \
  --epochs 100 \
  --out runs/whu_joint_mvt_voxel
```

如需先做冒烟测试，在同一条命令中加上 `--smoke`，并将输出目录换成 `runs/whu_joint_mvt_voxel_smoke`。这样会用相同的联合训练配置更新两次，并检查验证、纠偏和校准流程。冒烟测试目录仅用于检查。Batch Size 4 在 910B3 上的实际峰值显存还需实测。

### 3.3 确认训练状态

- 启动日志应显示 `WHU large: 4306 groups`、`RGB=768x384` 和 `batch=4`。正式训练每轮显示 `1077 updates/epoch`。
- 新训练会显示 `Depth supervision: masks=True, coarse=0.5, fine=1`。这里显示粗级与细级的相对权重。掩码灰度至少为 128 且深度有限、为正的像素参与几何监督。RGB 监督覆盖全图。
- 新训练应显示 `Shared ResNet + 6-layer Multi-view Transformer + coarse/fine geometric matching + BEV Feedback` 和 `Dual-scale voxel refinement: 96 -> 128 -> 64 -> 32`。
- 新训练会显示 `Depth candidates: coarse=128, fine=64 (32 global + 32 local), posterior=128`。细级每个像素实际投影 64 档，代价插值回 128 档后与粗级先验和 BEV Feedback 融合。旧检查点续训继续使用原来的深度配置。
- 新训练会显示 `Split Gaussian head`。前端共 2,795,769 个可训练参数，其中 `mvs` 有 2,700,482 个，`feedback` 有 864 个，`gaussian` 有 60,100 个。每轮首批的 `Gradient norms` 会列出这些参数组。
- NPU 路径在设备上执行相机求解、五维三线性采样、体素融合、高斯参数预测和渲染。读图与训练后的纠偏数据处理仍使用 CPU。新版算法已通过本地 CPU 数值对照，尚未在 910B3 上实测。
- `runs/whu_joint_mvt_voxel/metrics.jsonl` 记录训练样本数、更新次数、验证 PSNR 和设备峰值内存。`train_geometry` 按批次实际样本数加权汇总两级深度损失、深度与高度的平均绝对误差及有效比例。容器共享内存不足时，可将 `--num-workers` 改成 `0`，批量仍保持 4。

### 3.4 保存结果与中断恢复

续训读取原目录 `config.json` 中的清单和监督配置。没有掩码和粗级损失设置的旧训练仍使用原来的 EXR 监督与细级深度损失。使用新监督方式时，请从新目录开始训练。

`front.pt` 保存验证 PSNR 最优的联合模型，`last.pt` 保存最近完整轮次的模型和优化器状态。训练入口会自动完成纠偏头拟合和校准，结果写入同一目录的 `heads/`。训练结束后，运行终端打印的预测命令即可生成 `runs/whu_joint_mvt_voxel/prediction/guard.png`。

若正式训练中断，目录中已有 `last.pt` 且尚无 `heads/` 目录，将启动命令中的 `--out runs/whu_joint_mvt_voxel` 替换为 `--resume runs/whu_joint_mvt_voxel`。保留原有的种子、清单、分辨率和批量。`--epochs` 表示目标总轮数。续训会恢复检查点中的深度候选和预测头配置。首次训练 128 / 64 档模型请按第 3.2 节使用新目录。
