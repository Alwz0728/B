# 微小结构医学图像分割 · 成员 B

本仓库保存四种自动分割模型在四个任务上的交付文件和答辩材料。完整下载请使用 Git LFS，网页上的 Download ZIP 可能只包含大文件的指针。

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

此材料用于课程实验。使用第三方代码、权重和数据衍生结果时请遵守原始授权及用途限制。仓库不含原始患者图像或真值掩膜。
