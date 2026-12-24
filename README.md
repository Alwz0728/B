# 微小结构医学图像分割 · 成员 B

本仓库保存四种自动分割模型在四个任务上的交付文件和答辩材料。完整下载请使用 Git LFS，网页上的 Download ZIP 可能只包含大文件的指针。

**系统集成请先读 [B-handoff 接入说明](B-handoff/README.md)，课程答辩请看 [B-course-final](B-course-final/)。** 当前 FAZ 使用三通道版本 054–057。仓库提供推理组件和实验结果，Web 应用由团队项目集成。

## 测试集 Dice

| 模型 | `model_id` | CHASE_DB1 | Duke DME | Ultrasound | OCTA-500 3M FAZ | 四任务平均 |
|---|---|---:|---:|---:|---:|---:|
| U-Net | `unet` | 0.7741 | 0.3945 | **0.5410** | 0.9771 | 0.6717 |
| nnU-Net 2D | `nnunet` | **0.8124** | 0.6105 | 0.4885 | **0.9800** | **0.7228** |
| U-Net++ | `unetplusplus` | 0.7906 | 0.4077 | 0.4623 | 0.9748 | 0.6589 |
| SegFormer-B2 | `segformer_b2` | 0.7881 | **0.6418** | 0.3847 | 0.9672 | 0.6954 |

每项按病例计算宏平均 Dice，最后一列为四项未舍入分数的等权平均。粗体表示列内最高值。完整的 Dice、IoU、Precision、Recall 与 HD95（像素）见 [测试结果清单](B-handoff/versions.csv)。

| 分割目标 | `task_id` | 测试图像数 | 测试病例数 |
|---|---|---:|---:|
| CHASE_DB1 视网膜血管 | `chase_db1` | 8 | 4 |
| Duke DME 积液 | `duke_dme` | 22 | 2 |
| Ultrasound 臂丛神经 | `ultrasound` | 813 | 7 |
| OCTA-500 3M 中心凹无血管区 | `octa500_3m_faz` | 50 | 50 |

## 下载与校验

在已安装 Git 和 Git LFS 的环境中执行以下命令。权重和训练归档合计约 1.64 GB，请预留本地工作副本和 Git 缓存的空间。

```shell
git lfs install
git clone https://github.com/Alwz0728/B.git
cd B
git lfs pull
python -B B-handoff/verify.py
```

已有本地副本时，在工作区干净的情况下运行 `git pull --ff-only` 和 `git lfs pull`，再运行上面的校验命令。部署时请同步更新配置、推理代码和权重目录，并重启服务以刷新缓存。

仓库设为私有后，克隆和下载需要获得访问权限。校验脚本要求 Python 3.11 或更高版本。更多运行说明见 [B-handoff/README.md](B-handoff/README.md)。

## 文件入口

- [系统集成包](B-handoff/) 包含四个模型的推理代码、16 份配置和权重、测试结果、数据划分和训练源码归档。
- [实验与权重对照表](B-handoff/versions.csv) 中的相对路径以 B-handoff 为起点。
- [最终选型报告](B-course-final/selection.html) 下载后用浏览器打开。[模型改进答辩提纲](B-course-final/答辩提纲-模型改进.md) 可直接阅读。
- [验证范围](B-handoff/docs/VALIDATION.md) 记录设备、抽查方法与结果。

| 目录 | 内容 |
|---|---|
| [b_models](B-handoff/b_models/) 与 [models](B-handoff/models/) | 独立推理代码、三通道读取函数和 Web 注册器适配器 |
| [checkpoints](B-handoff/checkpoints/) 与 [configs](B-handoff/configs/) | 16 份最佳权重及对应配置。按模型和任务配对使用 |
| [splits](B-handoff/splits/) | 各任务的训练、验证、测试划分与校验清单 |
| [results](B-handoff/results/) | 每个模型和任务的汇总指标、逐图 CSV、预测掩膜压缩包和实验记录 |
| [training](B-handoff/training/) | 训练源码归档与复现说明。日常推理无需解压 |
| [B-course-final](B-course-final/) | 离线报告、版本清单、答辩提纲和报告生成脚本 |

## 当前实验编号

| 模型 | CHASE_DB1 | Duke DME | Ultrasound | OCTA-500 3M FAZ |
|---|---|---|---|---|
| U-Net | 001 | 002 | 003 | 054 |
| nnU-Net 2D | 015 | 016 | 017 | 055 |
| U-Net++ | 019 | 020 | 032 | 056 |
| SegFormer-B2 | 041 | 042 | 045 | 057 |

编号省略 B-EXP- 前缀。四项任务共 16 组配置和 3,572 份测试预测。B-course-final 的版本清单与 B-handoff 一致，配置、权重和结果路径以 B-handoff 为起点。

## OCTA-500 3M FAZ 接入

任务 ID 为 `octa500_3m_faz`，推荐使用 `nnunet`（055）。按论文编号划分为 140 例训练、10 例验证和 50 例测试。输入依次为同一病例的 `OCTA(OPL_BM)`、`OCTA(ILM_OPL)` 和 `OCTA(FULL)` 三张灰度投影。使用 [三通道读取函数](B-handoff/b_models/faz.py) 可直接读取团队还原目录。请勿复用旧版单通道输入或旧权重。

四个模型的阈值均为 0.5，测试病例编号为 10451–10500。每组的 `predictions.zip` 包含 50 张模型预测掩膜。完整调用示例见 [集成说明](B-handoff/README.md)。

### 从仓库根目录运行单例推理

按 [环境说明](B-handoff/README.md) 安装 PyTorch 和依赖，并将团队还原好的 `OCTA_3M` 目录放在下方路径，或将 `--faz-root` 换成实际目录。该目录应直接包含 `ProjectionMaps`。推理不需要真值掩膜。

```shell
python -B B-handoff/infer.py --model nnunet --task octa500_3m_faz --device cpu --faz-root datasets/OCTA-500/OCTA_3M --case-id 10451 --output faz_10451.png
```

输出为 304 × 304 的 0/255 PNG，输出文件名须尚未使用。Web 端调用 `predict` 得到原尺寸 0/1 掩膜。保留三通道顺序，读取后无需再次旋转或归一化。

[原 PPU 复测](B-handoff/docs/VALIDATION.md) 中，四个 FAZ 模型各复跑 50 例，200 份预测与归档逐像素一致。其他设备可能存在浮点差异，Web 端联调需在集成环境完成。

## 使用范围

此材料用于课程实验。使用第三方代码、权重和数据衍生结果时请遵守原始授权及用途限制。仓库不含原始患者图像或真值掩膜。
