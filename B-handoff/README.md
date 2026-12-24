# 成员 B → 成员 C ｜ 微小结构分割系统交接

本目录包含 4 种模型 × 4 项任务。四个模型均为自动分割，推理不需要标注、提示框、原训练目录或预训练下载。建议先在本目录独立运行，再将适配器接入 Web。原项目尚未改动。

- [版本与权重清单](versions.csv) 给出 16 组实验的模型 ID、任务 ID、最佳轮次、阈值、权重 SHA-256、配置、测试摘要和逐图结果路径。路径均相对于本目录。
- [测试报告](selection.html) 可离线打开，含五指标、病例数及超声误报与漏检分析。全组方案建议与本次实际交付范围分开看，A、C 的方法由各自负责。
- [验证记录](docs/VALIDATION.md) 说明实测环境和跨设备差异。[训练代码说明](training/README.md) 介绍训练源码归档及其依赖。

## C 接入 FAZ

请把新版解压到独立目录，更新模型目录配置并重启服务以清除旧模型缓存。保留任务 ID `octa500_3m_faz`，默认推荐 `nnunet`。旧版 048、050、051、053 与新权重、配置和版本校验表不能混用。若使用自定义权重目录，请同步四个新权重文件。

从团队还原目录 `OCTA_3M/ProjectionMaps` 读取同一编号的三张 304×304 灰度 BMP。使用下方 `load_faz_image` 得到 HWC uint8，通道 0、1、2 依次是 `OCTA(OPL_BM)`、`OCTA(ILM_OPL)`、`OCTA(FULL)`。已是标准方向，不再旋转、交换红蓝通道、复制灰度或缩放。真值 GT_FAZ 仅用于评价。可用 FULL 投影作界面底图。历史评测结果请按实验编号区分。

```shell
python -B infer.py --model nnunet --task octa500_3m_faz --device cuda:0 --faz-root datasets/OCTA-500/OCTA_3M --case-id 10451 --output faz_10451.png
python -B test_faz.py --root datasets/OCTA-500/OCTA_3M --model nnunet --device cuda:0
```

第一条只需要三张投影图，第二条使用 50 个测试编号复核输出。也可以用 `--image` 读取按上述顺序预先堆叠的三通道无损 PNG。全量文件清单与官方编号对应表在 `splits/octa500_3m_faz/`。

## 1　选用版本

编号省略 B-EXP- 前缀。每项任务有独立的权重。优先尝试 nnU-Net 2D，先验证最简调用时可选 U-Net。

| model_id | chase_db1 | duke_dme | ultrasound | octa500_3m_faz |
|---|---|---|---|---|
| nnunet | 015 | 016 | 017 | 055 |
| segformer_b2 | 041 | 042 | 045 | 057 |
| unet | 001 | 002 | 003 | 054 |
| unetplusplus | 019 | 020 | 032 | 056 |

- CHASE_DB1 做视网膜血管分割，Duke DME 做积液分割，Ultrasound 做臂丛神经分割。OCTA-500 只使用 3M FAZ，前景为中心凹无血管区，使用论文划分 140/10/50，训练 10301–10440、验证 10441–10450、测试 10451–10500。
- 032 使用 030 的第 45 轮权重，像素阈值 0.60，整张图的前景总面积小于 2048 像素时置空。保留训练时的分类分支，推理不启用分类判空。
- 045 使用改进版 SegFormer-B2，阈值 0.50，不启用面积过滤和分类判空。057 为 FAZ 三通道版本，选第 55 轮。仅验证集搜索的 047 和中断的 052 均未列入交付模型。
- nnU-Net 使用固定划分的 2D 方案，滑窗步长比例 0.5，关闭镜像增强。各任务的 plans 和 dataset_json 已内嵌在配置里。其他模型使用 224 × 224 滑窗、步长 160，按 Hann 权重融合。请勿在 Web 层再次归一化、缩放或阈值化。

## 2　独立运行

以下命令均在交付根目录执行。建议独立的 Python 3.12 环境，先准备与本机 CPU 或 CUDA 匹配的 PyTorch 和 torchvision。请保留专用 PPU 的厂商环境，不要在原训练环境直接升级依赖。

```shell
python -B verify.py
python -m pip install -r requirements.txt
python -B verify.py --metrics
python -B smoke.py --device cpu --model unet
python -B smoke.py --device cuda:0
```

第一条只需要 Python 3.11+ 标准库。第二条是普通机器完整推理环境的依赖建议，未在全新环境完整安装验证。仅运行 U-Net 与 U-Net++ 的推理时安装 torch、NumPy、SciPy、Pillow 即可。SegFormer-B2 还需要 transformers。nnU-Net 需要 nnunetv2 及其依赖，原版源码随训练归档提供，详见 [训练说明](training/README.md)。无加速卡可把设备改为 cpu。

`smoke.py` 默认使用合成图检查模型接口。加入 `--data-root <处理后的数据根目录>` 后，会按 splits 中的相对路径读取各任务第一张阳性测试图，与归档预测逐像素比较。目录结构为 `<数据根目录>/<task_id>/images/...`。可用 `--model` 限定模型。真实样本需从组内已授权的本地数据取得。

单张图片命令中替换输入、输出路径。其他任务输入支持 8 位灰度、RGB、RGBA，输出为原尺寸 0/255 PNG。输出文件必须使用新名字。

```shell
python -B infer.py --model unet --task ultrasound --device cpu --image input.png --output mask.png
```

## 3　Python 调用

将交付根目录加入 Python 模块搜索路径后，直接导入独立的 `b_models` 包。它通过自身位置定位配置和权重，不依赖启动目录。

```python
import numpy as np
from b_models import load_model
from b_models.faz import load_faz_image

model = load_model(model_id="nnunet", task_id="octa500_3m_faz", device="cuda:0")
image = load_faz_image("datasets/OCTA-500/OCTA_3M", 10451)
mask = model.predict(image, prompt=None)
assert mask.dtype == np.uint8 and mask.shape == image.shape[:2]
```

其他任务输入为原图 RGB、H×W×3、uint8、0～255。OpenCV 图像先从 BGR 转为 RGB。返回值是原尺寸 H×W、uint8、取值 0 或 1 的前景掩膜。保存或显示时再乘 255，调用公共指标时直接传 0/1。四种网络仅接受空提示。

## 4　接入现有 Web

1. 首选先让 B 目录独立存在。把其绝对路径加入后端的模块搜索路径末尾，使用上面的 `b_models.load_model` 路由 B 的四个模型，避免遮蔽现有 `models` 和 `shared` 包。可用 `b_models.VERSIONS` 检查可用组合。按模型、任务、设备缓存已加载实例，控制显存占用。
2. 如果按现有 `shared.registry` 结构合并，将 `b_models/`、`configs/`、`checkpoints/` 及四个 `models/<model_id>/adapter.py` 放在系统根目录的对应位置。保留系统的 `models/__init__.py`。U-Net 已有同名适配器与配置，先在集成分支比对，合并后必须能处理 FAZ。不要覆盖 A、C 的文件。适配器均实现 `load_model(*, task_id, device, checkpoint_path=None, config_path=None)`。
3. 在公共 `shared/contracts.py` 的任务列表加入 `octa500_3m_faz`，模型列表纳入上表四个 ID，保留 A、C 的模型。同步更新 `shared/registry.py` 的必需权重检查、`web/app.py` 的 TASKS 与 NAMES。界面只开放已具备配置和依赖的组合，特别是 FAZ。旧模型可从展示列表隐藏。公共数据协议与冻结清单的变更由组内统一确认。
4. 在 `/registry` 检查四任务各四个组合，再验证图像载入、原图叠加、可选 GT 评价、掩膜导出、模型切换和断网运行。测试 Web 时关闭 Mock。系统接入、依赖部署和界面功能验收仍需在 C 的环境完成。
5. 默认使用交付目录的 `checkpoints/`。若设置 `MEDSEG_CHECKPOINT_ROOT`，值应为直接包含四个模型子目录的绝对路径。加载时检查配置与权重 SHA-256。不要手改阈值或混用同一网络的其他任务权重。

## 5　目录和数据边界

| 路径 | 用途 |
|---|---|
| b_models/ | 独立推理实现、MiT-B2 结构与预处理配置、公共指标和病例聚合 |
| models/ | 对接原注册器的四个薄适配器 |
| configs/、checkpoints/ | 新目录的 16 份可运行配置及配套权重 |
| results/模型/任务/ | summary.json、per_sample.csv、predictions.zip、原始配置和实验元数据 |
| splits/任务/ | 划分、数据集说明和原数据校验值，供比对版本 |
| training/ | 原始训练与评测代码归档，日常推理无需解压 |
| docs/ | 公共接口和指标原文、实测记录。旧接口文档里的 ID 清单为历史值，新组合以上表为准 |

`results` 中的 `original_config.json` 和历史日志保留原训练路径，仅用于追溯。实际部署使用 `configs`。测试指标按病例宏平均，HD95 只在双方非空时有值。双空图 Dice 为 1。逐图结果和划分含样本编号，预测掩膜及权重只限组内授权环境，不要提交到公开 GitHub。未包含患者原始图像、真值掩膜、SSH 密钥或虚拟环境。
