# 训练代码归档

source.zip 供追溯原始实现，推理入口在上一级目录。归档保留原始 project 与 references 的相对关系，包含训练脚本、适配器、公共指标、共享训练逻辑、参考实现、配置依赖及 MiT-B2 初始权重。原始多模型训练脚本复用了 models/swin_unet 中的滑窗与训练函数，因此保留了这两份历史代码。未纳入该模型的权重、部署配置或测试版本。独立推理使用 b_models/tiling.py。

| 实验 | 归档内主要位置 |
|---|---|
| 001、002、003 | project/models/unet/ 和 references/unet/src/ |
| 015、016、017 | project/experiments/B_nnUNet2d_015_018/ |
| 019、020 | project/experiments/B_UNetPlusPlus_019_022/ |
| 032 | B_UNetPlusPlus_US_HNM_030_033/ 的 train_joint.py、negative_loss.py、evaluate_joint.py，配合深监督适配器 |
| 041、042 | B_SegFormerB2_041_044/ 及其 mit-b2/ |
| 045 | B_SegFormerB2_US_HNM_045/ |
| 054、055、056、057 | B_OCTA500_3M_FAZ_054_057/，入口依次为 train.py、train_nn.py、train.py、retrain.py |
| 历史 048、050、051 | B_OCTA500_3M_FAZ_048_052/ |
| 历史 053 | B_SegFormerB2_3M_FAZ_053/retrain.py 及 FAZ 共享目录 |

上述 B_ 开头的目录均在 project/experiments/。研究脚本有早期配置和对照记录依赖，归档保留了必要的引用材料。旧目录编号仅供追溯。生产调用只读取根目录 configs/ 和 checkpoints/。

nnU-Net 源码归档为 B_nnUNet2d_015_018/nnUNet-master.zip，实验记录的上游提交为 4a0a0b54731f74a0b67fe85bef111ea09d47f7b2。若包索引中没有对应的 nnunetv2 2.9.0，可在独立环境先用 python -m pip install 指向解压出来的该源码 ZIP，再安装根目录 requirements.txt。训练实例使用厂商的 PyTorch 2.9.0 与源码加载，源码 pyproject.toml 的通用安装约束排除 torch 2.9.*，请勿用通用安装流程重写原 PPU 环境。普通机器建议先选匹配硬件的其他兼容 torch 与 torchvision 版本。

U-Net++ 的原始代码在 B_UNetPlusPlus_019_022/UNetPlusPlus-master.zip，部署版将所需模块放在 b_models/nested，改为包内相对导入，原许可随附。SegFormer-B2 使用 NVIDIA nvidia/mit-b2，版本 3bb39e8739149c3777d0325349b2a6c32c6413db。U-Net 使用组内提供的 PyTorch 源码，其摘要由配置中的 backbone_sha256 标识。论文和代码引用请结合原研究材料核对。

训练归档不含数据集、预处理缓存和训练环境，不支持直接断点续训。需要复现实验时将归档解压到全新工作目录，另行准备已授权原数据和训练依赖，并核对路径、设备与训练输出目录。归档未做完整重训练验收。

新 FAZ 使用官方编号。训练脚本从 data/splits.csv 和无损三通道 images、二值 masks 读取数据。bootstrap.py 校验像素、划分及调色板编码。数据目录需自行按团队还原流程准备。复现记录在 results 下，原始配置仅供查阅，推理使用 configs。
