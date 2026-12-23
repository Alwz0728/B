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

仓库设为私有后，克隆和下载需要获得访问权限。校验脚本要求 Python 3.11 或更高版本。更多运行说明见 [B-handoff/README.md](B-handoff/README.md)。

## 文件入口

- [系统集成包](B-handoff/) 包含四个模型的推理代码、16 份配置和权重、测试结果、数据划分和训练源码归档。
- [实验与权重对照表](B-handoff/versions.csv) 中的相对路径以 B-handoff 为起点。
- [最终选型报告](B-course-final/selection.html) 下载后用浏览器打开。[模型改进答辩提纲](B-course-final/答辩提纲-模型改进.md) 可直接阅读。
- [验证范围](B-handoff/docs/VALIDATION.md) 记录设备、抽查方法与结果。

| 模型 | CHASE_DB1 | Duke DME | Ultrasound | OCTA-500 3M FAZ |
|---|---|---|---|---|
| U-Net | 001 | 002 | 003 | 048 |
| nnU-Net 2D | 015 | 016 | 017 | 050 |
| U-Net++ | 019 | 020 | 032 | 051 |
| SegFormer-B2 | 041 | 042 | 045 | 053 |

编号省略 B-EXP- 前缀。两份目录按交付时的原始内容保留。B-course-final 的历史生成脚本和部分参考链接依赖原工作区的额外备份，查看成品报告和执行模型推理无需这些备份。

此材料用于课程实验。使用第三方代码、权重和数据衍生结果时请遵守原始授权及用途限制。仓库不含原始患者图像或真值掩膜。
