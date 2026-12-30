# SkyDiffusion · WHU-OMVS 三视角斜视转下视

给定同一区域的 **3 张斜视图**、源相机和目标相机的标定参数，模型生成 **1 张 768×384 的下视图**。训练时使用下视图和深度标签做监督，预测时只需源图和相机标定。

[原始 SkyDiffusion](https://opendatalab.github.io/skydiffusion/) 使用扩散模型从街景生成航拍图。本仓库将任务改为从 WHU-OMVS 的多张斜视航拍图合成下视图。模型根据相机标定和多视角深度匹配估计场景几何，再融合曲面取色与高斯渲染结果。支持单张 NVIDIA GPU 或昇腾 910B3 从头训练，无需下载旧权重。

**[910B3 训练指南](ASCEND_910B.md)** · [数据集与目录结构](ASCEND_910B.md#21-数据放在哪里) · [训练清单筛选报告](skydiffusion-main/data_splits/whu_large/report.json)

## 在 RTX 6000 上测 20 轮训练速度

进入仓库根目录，建议使用 CUDA 版 PyTorch 2.x。纠偏和预测读取检查点时会用到 `weights_only=True`，PyTorch 1.12 不支持这个参数。无需安装 CANN 或 `torch-npu`。如果缺少其他依赖，可用 `python -m pip install -r skydiffusion-main/requirements-910b.txt` 补齐。先检查显卡、矩阵反向传播和 OpenEXR 支持，这一步无需数据集。

```bash
python skydiffusion-main/tools/check_910b.py --device cuda --backend-only
```

Git 不包含 WHU 原始数据。默认从 `skydiffusion-main/datasets/WHU_OMVS` 读取。如果数据在别处，先将 `WHU_ROOT` 设为包含 `train/train` 和 `test/test` 的绝对路径。新训练还需要与深度图对应的 PNG 掩码。显式指定 `--device cuda` 会覆盖旧 `.env` 里的 `SKY_DEVICE=npu`。

```bash
# 用原图尺寸试跑两批，检查显存。试跑结果保存在独立目录。
python train_910b.py --device cuda --batch-size 2 --smoke --front-only

# 正式测速，默认使用 feedback、4,306 组训练样本和 768×384 原图。
python train_910b.py --device cuda --batch-size 2 --epochs 20 --front-only
```

这里从每批 2 组开始，显存不足可改为 1。两条命令保持相同批量。每轮日志显示训练、验证和含保存检查点的整轮耗时，还会打印训练吞吐量和 CUDA 峰值显存。第 2 轮起，`mean after warm-up` 显示本次启动去掉首轮后的平均整轮耗时。对应的逐轮记录保存在输出目录的 `metrics.jsonl`。

`--front-only` 保留验证和检查点，跳过最后的纠偏头拟合。后续可用正式测速目录里的 `last.pt` 续训，按下方示例把总轮数补到 100 并拟合纠偏头。将路径替换为日志中打印的实际目录，`--smoke` 目录不能续训。

```bash
python train_910b.py --device cuda --resume runs/feedback_实际时间戳 --epochs 100
```

## 相比初版 910B3 迁移包，改了什么

下表对比 V6.4 + BEV Feedback 的两版联合训练流程。当前列采用训练指南中的 `large` 配置，图像尺寸均按宽 × 高表示。

| 项目 | 初版迁移包 | 当前版本 |
| --- | --- | --- |
| 源图特征 | 两级局部 CNN | 局部 CNN + 共享残差网络 + 6 层多视角 Transformer |
| 跨视角匹配 | 两级几何投影匹配 | 先用注意力交换特征，再做原有两级几何投影匹配 |
| 每个像素实际投影的深度候选 | 粗、细各 48 档，全范围搜索 | 粗级 128 档全局，细级 32 档全局加 32 档局部 |
| 体素特征 | 单尺度六邻域聚合 | 六邻域聚合 + 2×2×2 粗体素池化 + 残差融合 |
| 高斯参数预测 | 单个两层 MLP | 80 通道输入，几何、不透明度和颜色三个分支 |
| 昇腾计算路径 | 相机求解、五维采样和体素高斯模块转到 CPU 执行 | 三部分使用当前 NPU 上的张量运算 |
| 前端可训练参数 | 50,969 | 2,795,769 |
| 每轮训练样本 | 固定 48 组 | 4,306 组，包含原有 48 组 |
| 几何监督 | 细级深度和目标高度按有限正深度筛选 | 粗、细两级深度与目标高度均使用 WHU 有效区域掩码 |
| 数据加载 | 首次读取时解码，逐组缓存在 CPU 内存中 | `DataLoader` 按批读取，支持多进程和预取 |
| 每次参数更新 | 固定 1 组 | 默认 4 组，最后一批保留剩余 2 组 |
| 每轮参数更新 | 48 次 | 1,077 次 |
| 源图、目标图与最终输出 | 192×96 | 原始分辨率 768×384，每张图的像素数为原来的 16 倍 |
| 粗粒度 / 细粒度匹配 | 48×24 / 96×48 | 192×96 / 384×192 |
| 断点恢复 | 恢复模型、优化器和轮次 | 额外核对数据清单、分辨率和批量，避免续训时混用配置 |

### Transformer 和几何匹配如何配合

**Transformer 负责交换特征，相机标定仍然决定每个深度候选投影到邻图的哪个位置。** 粗、细两级分别建立代价体（Cost Volume），记录同一像素在不同深度下的跨视角特征差异和有效视角数。

1. [共享残差编码器](skydiffusion-main/bev/residual_encoder.py)对三张源图使用同一组权重，输出 1/2、1/4、1/8 三个尺度的特征，通道数分别为 64、96、128。结构参考 [DepthSplat 的 CNN 编码器](https://github.com/cvg/depthsplat/blob/main/src/model/encoder/unimatch/backbone.py)，各阶段使用两个残差块，归一化采用 GroupNorm。
2. [多视角 Transformer](skydiffusion-main/bev/mv_transformer.py) 在 96×48 特征图上运行。每层先做 8×8 窗口自注意力，再从同组其他相机读取信息。每个视角的键和值最多保留 8×8 个空间位置，查询保留全部位置。默认 6 层、4 个注意力头。
3. 跨视角特征逐级上采样，与残差网络的浅层特征融合。两个输出分别压到 8 通道，以可学习的权重加到原有局部特征上。[粗粒度](skydiffusion-main/bev/source_depth.py)和[细粒度](skydiffusion-main/bev/source_depth_multiscale.py)匹配使用增强后的特征，代价体通道数保持不变。
4. 粗粒度深度分布作为细粒度匹配的先验。[BEV Feedback](skydiffusion-main/bev/bev_feedback.py) 从目标视角查询深度和纹理，把证据送回细粒度网络。

新增网络从随机初始化开始训练。主干、注意力、两级几何匹配与 BEV Feedback 使用同一次反向传播。新旧模型的画质差异需要用相同验证集和训练预算评估。

### 两个尺度怎样搜索深度

| 匹配阶段 | 空间网格 | 每个像素的深度搜索 |
| --- | --- | --- |
| 粗级 | 192×96 | 沿源相机 Z 轴在 180 至 360 之间等距采样 128 档，保留完整的深度概率分布 |
| 细级 | 384×192 | 在同一深度轴上选 32 档覆盖全范围，包含两端。再从未选中的深度里，取离该像素粗级概率峰最近的 32 档 |

[逐像素候选选择](skydiffusion-main/bev/depth_candidates.py)保证每条射线实际投影 64 个不同的深度。粗级概率先在图像平面上双线性上采样，再逐像素取峰值。局部密集区的深度间距从旧版的约 3.83 缩小到约 1.42。粗级峰值落在屋顶时，细级仍能利用全局候选检查地面。远离峰值处的直接采样比旧版稀疏，窄小的次峰可能被漏掉。

各像素的局部候选位置不同。做 3D 卷积前，模型将匹配代价沿深度线性插值回统一的 128 档，视角计数取最近采样值，再融合粗级先验和 BEV Feedback。输出的 128 档深度概率中，有 64 档具备细级直接投影证据。深度监督、表面投影和高斯渲染共用这条等距轴。独立的 Curve 分支仍使用 48 档。

[DepthSplat](https://github.com/cvg/depthsplat/blob/main/src/model/encoder/unimatch/mv_unimatch.py#L408-L453) 和 [VolSplat](https://github.com/ziplab/VolSplat/blob/main/src/model/encoder/unimatch/mv_unimatch.py#L380-L424) 的双尺度配置以 128 档逆深度做全局匹配，再在粗级估计附近用 32 档局部细搜。粗级可靠时，这样能用更少的投影集中分辨局部深度。这里保留细级全局搜索，代价是更多投影和更大的深度概率张量。

按同一空间网格计算，每个参考视角的两级候选点从 4,423,680 增至 7,077,888，增加 60%。这个数字不包含分块重叠、卷积和反向重算，也不能直接换算成峰值显存或耗时。

### 粗、细两级如何一起训练

每个训练视角都需要与深度图同名的 PNG 掩码。例如 `area1/depths/4/013_001.exr` 对应 `area1/masks/4/013_001.png`。三张源图和一张目标图均需提供。掩码灰度至少为 128 且深度有限、为正时，标签才参与几何监督。RGB 损失覆盖全图。验证和预测无需掩码。

[数据加载器](skydiffusion-main/bev/source_depth_data.py)从同一份原始深度图分别取样到 192×96 和 384×192。粗级使用进入细级匹配之前的深度分布，细级使用最终分布，两级都计算软标签交叉熵和深度绝对误差。目标高度仍在 768×384 网格上监督，并保留渲染覆盖筛选。

[联合损失](skydiffusion-main/train_v64.py)中，细级深度权重为 `0.001`，粗级初始权重为 `0.0005`。每批只计算一次粗级预测、执行一次反向传播。训练日志的 `train_geometry` 记录两级深度损失、平均绝对误差和有效比例，以及目标高度误差与有效比例。旧断点续训沿用创建时的清单和监督配置。

### 双尺度体素特征如何融合

[体素高斯模块](skydiffusion-main/bev/guided_voxel_gaussian.py)为每个已占用的细体素收集三组 32 通道特征，分别来自体素自身、六个相邻位置中已有体素的均值，以及所在 2×2×2 粗体素内的均值。粗体素按世界坐标划分，每个已占用的细体素只计一次，避免采样点密集的位置占据过大权重。

三组特征拼接为 96 通道，经 **96 → 128 → 64 → 32** 的网络预测残差，再加回原始细体素特征。

### 高斯预测头如何使用 80 通道特征

每个占用体素预测一个高斯。预测头直接复用[细粒度匹配](skydiffusion-main/bev/source_depth_multiscale.py)使用的特征，沿用 RGB 的相机投影、有效视角掩码和融合权重，无需再次运行编码器和 Transformer。

| 预测头输入 | 通道数 | 计算方式 |
| --- | ---: | --- |
| 双尺度细化特征和六邻域特征 | 32 + 32 | 保留已有体素上下文 |
| 细粒度图像特征 | 8 | 采样融合了多视角信息的局部纹理 |
| 匹配置信度和深度偏差 | 1 + 1 | 取深度概率峰值，并将源相机下的期望深度减去投影深度，除以搜索范围 |
| 体素内位置与方差 | 3 + 3 | 以体素边长为单位，计算采样点相对体素中心的三轴均值和方差 |

[三分支预测头](skydiffusion-main/bev/guided_voxel_gaussian.py)将 80 通道投影到 128 通道，再送入三个各有 64 个隐藏单元的分支。几何分支输出中心偏移、三轴尺度和绕竖直轴的旋转角度，共 7 维。不透明度分支输出 1 维，颜色分支预测 3 维 RGB 残差。拼接顺序与原来的 11 维渲染接口一致，七位置纠偏算法保持不变。

预测头从 2,443 个参数增至 **35,851** 个，体素高斯模块共 **60,100** 个参数。三个分支的末层均初始化为零，初始渲染沿用采样颜色和默认形状。末层开始更新后，梯度才能沿新分支传回共享投影层。

### 哪些计算迁到了 NPU

选择 NPU 后，前端直接在输入张量所在设备上计算，不再将整批深度分布、采样网格和高斯模块参数复制到 CPU。CPU 和 CUDA 保留原有计算路径，模型参数量和检查点结构不变。

- [相机投影和五维采样](skydiffusion-main/bev/runtime.py)使用 3×3 矩阵运算和分块的八角点三线性插值，保留深度概率与采样坐标的梯度。
- [体素索引](skydiffusion-main/bev/voxel_index.py)按世界坐标逐轴排序，找出占用体素、六邻域和父体素。高斯模块在同一设备上提取多视角特征、融合体素并预测参数。
- [高斯渲染](skydiffusion-main/bev/gaussian_composite.py)按像素和深度排序，在每个像素内独立计算 FP32 透射率，避免长序列累加损失精度。

读图和训练后的纠偏数据处理仍使用 CPU。当前已在本地 CPU 上对照新旧算法的前向结果和梯度，910B3 实机兼容性、显存占用及速度尚未验证。

### 大数据集如何加载

训练进程先读取[样本清单](skydiffusion-main/data_splits/whu_large/train_manifest.json)，每轮按随机种子和轮次打乱顺序。[数据加载器](skydiffusion-main/bev/training_data.py)在 CPU 上读取图片、相机参数和深度图，组成批次后，训练进程只把当前批次的输入和监督数据送到训练设备。CUDA 训练使用锁页内存和非阻塞传输。**整套数据集留在磁盘上。**

4,306 组训练样本来自 Area1、4、5、6，与 16 组纠偏校准样本没有共享帧。每轮用 Area2 的 20 组样本验证，按纠偏前的平均 PSNR 选出最佳前端模型。

### 原图纹理如何保留

旧版在输入模型前就把源图缩到 192×96。现在，细粒度编码器先在 768×384 的源图上提取纹理，再降采样到匹配网格。匹配仍采用粗细两种尺度，最终渲染和 RGB 损失计算都直接在 768×384 上完成。

为控制高分辨率训练的显存占用，[多视角匹配](skydiffusion-main/bev/source_depth.py)按带重叠的行块计算，[表面投影](skydiffusion-main/bev/cost_surface.py)按深度分块，反向传播时重新计算部分中间结果。实际画质仍需在相同验证样本上比较。

### 纠偏和旧模型兼容

从头训练使用[模型配置](skydiffusion-main/configs/v64_scratch.json)。在 `depth` 下，`depth_bins` 控制粗级和最终概率的档数，`fine_depth_bins` 是细级投影总数，`local_depth_bins` 是其中的局部候选数。新配置默认启用 `split` 三分支预测头。

预测和续训按检查点保存的结构加载。缺少 `fine_depth_bins` 时两级继续使用同一组全局候选。缺少 `prediction_head` 时保留旧单头，缺少 `refinement_channels` 时保留单尺度六邻域聚合。

前端训练结束后，入口会自动调用[纠偏脚本](retrain_heads.py)。当前配置按区域均衡抽取 128 组训练样本拟合纠偏头，再用独立的 16 组样本校准。纠偏头的参数另计。

## 在 910B3 上开始训练

> **无需提前下载 ResNet 权重，也无需创建权重目录。** 下方的 `--branch feedback` 命令使用仓库自带的[残差编码器](skydiffusion-main/bev/residual_encoder.py)和[多视角 Transformer](skydiffusion-main/bev/mv_transformer.py)。从头训练时，两者在本地随机初始化。准备好环境和 WHU-OMVS 数据集后即可离线启动训练。

1. **准备环境**。已有环境按[训练指南](ASCEND_910B.md)第 1.1、1.3 节操作，首次部署按第 1.2、1.3 节操作。仓库提供 [`.env.example`](.env.example)，本地 `.env` 不提交到 Git。
2. **放置数据**。默认目录为 `skydiffusion-main/datasets/WHU_OMVS/`。已有数据时，将 `WHU_ROOT` 指向包含 `train/` 和 `test/` 的目录，按指南第 2 节完成检查。
3. **启动联合训练**。在含有 [`train_910b.py`](train_910b.py) 的仓库根目录执行下方命令。新训练默认使用 `large` 的 4,306 组样本。需要原有 48 组小清单时可显式指定 `--split small`。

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

新训练需使用尚不存在的输出目录。`front.pt` 保存验证最优的前端，`last.pt` 用于续训，`metrics.jsonl` 记录每轮指标，`heads/` 保存纠偏结果。训练完成后，终端会打印调用[预测脚本](predict_v64.py)的命令。

> 仓库中的 [`results/`](results/) 包含纠偏和预测依赖的 Python 模块与样本清单，请保留该目录。原始数据、权重和本地训练输出已由 [`.gitignore`](.gitignore) 排除。
