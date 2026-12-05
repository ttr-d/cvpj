# 第 0 阶段记录（2026-12-04）

## 目录约定
- 原始仓库 `final/AesFA/`：**不改动**（仍是官方 main 分支，未提交的 ckpt/、data/、vgg_normalised.pth 是已有文件）。
- 已有的 `final/textaware/`（训练代码）：**不改动**，第 3 阶段再用。
- 本次实验工作目录：`final/textfix/`（代码 `src/`，风格图 `styles/`）。
- 数据集：`final/datasets/`（每个数据集一个子目录）。

## 找到的文件
| 项 | 位置 | 说明 |
|---|---|---|
| AesFA 权重 | `AesFA/ckpt/main.pth`（38.8MB） | 已用 CPU 验证能加载并推理非正方形输入 |
| VGG | `AesFA/vgg_normalised.pth`（80MB） | 已存在，未重新下载（仅训练用） |
| 视频 | `video/Street_View_Outdoor/*.mp4` | 见下表 |
| Total-Text 图片 | `AesFA/data/Images/{Train,Test}`（1255/300） | 已有 |

| 视频 | 帧数 | fps | 分辨率 |
|---|---|---|---|
| Video_119_1_9 | 749 | 25 | 1280×720 |
| Video_129_2_9 | 149 | 15 | 1920×1080 |
| Video_130_3_0 | 149 | 15 | 1920×1080 |
| Video_139_3_9 | 179 | 15 | 1920×1080 |
| Video_142_4_2 | 266 | 15 | 1920×1080 |
| Video_146_4_6 | 233 | 15 | 1920×1080 |

## 环境（conda myenv）
- Python 3.13.7；torch **2.14.0+cpu**（`torch.cuda.get_arch_list()` 为空，不支持 GPU）；torchvision 0.29.0；opencv-python-headless 5.0；numpy 2.5.3。
- GPU：RTX 5060 Laptop 8GB，驱动 617.42（CUDA 13.4）。
- 系统里没有 ffmpeg。没有 OCR 库。

## AesFA 兼容性修改（都在 `textfix/src/aesfa_compat.py`，不改原文件）
1. `blocks.py` 的 `from path import Path`：注册一个指向 `pathlib.Path` 的替身模块（只在训练的 checkpoint 查找里用到）。
2. `torch.load` 显式 `map_location='cpu', weights_only=True`（torch≥2.6 默认行为改变；main.pth 只有 state_dict）。

## 下载
- 风格图 6 张：`textfix/styles/`，来源见 `styles/SOURCES.md`。
- Total-Text 标注（GitHub 页面给出的 Google Drive 链接，无需注册；条款：仅限非商业学术研究、不得再分发）：
  `datasets/totaltext_gt_pixel`（像素级）、`datasets/totaltext_gt_poly`（新版训练集多边形）、`datasets/totaltext_gt_txt_legacy`（旧版 txt，含测试集）。
- COCO val2017（5000 张，815MB）：`datasets/coco_val2017/val2017`。
- TextSeg：需要发邮件申请（textseg.dataset@gmail.com，注明学校），仅限学术。**未下载**。
- ICDAR2015：整图+标注只有官方 RRC（规定需注册）；HF 上带整图的 `dlxjj/ICDAR2015` 没有许可证说明。**未下载**。
