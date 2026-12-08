# FSeg-LLaVA 本机复现指南

适用于 Windows PowerShell。仓库位于 `C:\ZZworkspace\graduation-project\FSeg-LLaVA`。

## 1. 创建 Conda 环境

```powershell
Set-Location -LiteralPath 'C:\ZZworkspace\graduation-project\FSeg-LLaVA'
conda create -n fseg-llava python=3.10 pip -y
conda run -n fseg-llava python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
conda run -n fseg-llava python -m pip install -c requirements.txt -e .
conda run -n fseg-llava python -m pip check
conda run -n fseg-llava python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); print(torch.cuda.mem_get_info())"
conda run -n fseg-llava python -m bitsandbytes
```

CUDA 12.4 运行时由 PyTorch wheel 提供。仓库将 Transformers 保持在 4.37.2，配合 Accelerate 0.29.3、PEFT 0.10.0 和 bitsandbytes 0.45.5。PyTorch 安装源和版本可查 [PyTorch 官方历史版本](https://docs.pytorch.org/get-started/previous-versions/)。

本机已通过 `pip check`，PyTorch 识别到 RTX 4060 Laptop GPU。原始 LLaVA tokenizer 使用 `legacy=false`，已在依赖中加入 protobuf。

本机保留了按官方 SHA256 校验的 Windows CUDA wheel 和本次补装的 PyPI wheel。重装时可从这两个目录复用安装包。

```powershell
$CudaWheels = @(Get-ChildItem -LiteralPath runs/smoke/wheels -Filter '*.whl' -File | Select-Object -ExpandProperty FullName)
conda run -n fseg-llava python -m pip install --find-links runs/smoke/package-wheels @CudaWheels -c requirements.txt -e .
```

## 2. 下载权重和示例

LLaVA 和 CLIP 的原始权重合计约 15.2 GB，SAM ViT-B 和 ViT-H 分别约 375 MB 和 2.56 GB。本机已准备这两档 SAM 权重。4-bit 在加载时量化，磁盘仍须存放原始权重。以下固定了 Hugging Face 权重版本。

```powershell
conda run -n fseg-llava python -m pip install "huggingface-hub==0.34.6" hf_xet

conda run -n fseg-llava hf download liuhaotian/llava-v1.5-7b `
  --revision 4481d270cc22fd5c4d1bb5df129622006ccd9234 `
  --include 'config.json' 'generation_config.json' 'pytorch_model*' 'special_tokens_map.json' 'tokenizer*' `
  --local-dir models/llava-v1.5-7b

conda run -n fseg-llava hf download openai/clip-vit-large-patch14-336 `
  --revision ce19dc912ca5cd21c8a653c79e251e808ccabcd1 `
  --include 'config.json' 'preprocessor_config.json' 'pytorch_model.bin' `
  --local-dir models/clip-vit-large-patch14-336

New-Item -ItemType Directory -Force models/sam,runs/smoke/images | Out-Null
curl.exe -fL -C - -o models/sam/sam_vit_b_01ec64.pth.part https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
if ($LASTEXITCODE -ne 0) { throw 'SAM 下载未完成，重试上一条命令。' }
Move-Item models/sam/sam_vit_b_01ec64.pth.part models/sam/sam_vit_b_01ec64.pth
# 需要论文使用的 ViT-H 时下载
curl.exe -fL -C - -o models/sam/sam_vit_h_4b8939.pth.part https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
if ($LASTEXITCODE -ne 0) { throw 'ViT-H 下载未完成，重试上一条命令。' }
Move-Item models/sam/sam_vit_h_4b8939.pth.part models/sam/sam_vit_h_4b8939.pth
curl.exe -fL -o runs/smoke/images/truck.jpg https://raw.githubusercontent.com/facebookresearch/segment-anything/main/notebooks/images/truck.jpg
if ($LASTEXITCODE -ne 0) { throw '示例图片下载失败。' }
Set-Content -Encoding ascii runs/smoke/classes.txt -Value @('truck', 'person', 'bus', 'bicycle')
```

权重来源为 [LLaVA v1.5 7B](https://huggingface.co/liuhaotian/llava-v1.5-7b)、[OpenAI CLIP ViT-L/14 336](https://huggingface.co/openai/clip-vit-large-patch14-336) 和 [Meta Segment Anything](https://github.com/facebookresearch/segment-anything#model-checkpoints)。

## 3. 单图贯通与显存探测

先测 LLaVA v1.5 7B NF4、336×336 直接缩放、SAM ViT-B CPU 和类别批大小 1。NF4 档的 CLIP 视觉塔以 FP16 在 GPU 上运行，SAM 保持 FP32。保留 128 的生成长度上限，让类别确认和描述都能完成。示例包含一个明显的前景类别，验收时同时检查文件、原图尺寸和 SAM 输出的非零类别像素。

```powershell
$SmokeArgs = @(
    '--model-path', 'models/llava-v1.5-7b',
    '--vision-tower', 'models/clip-vit-large-patch14-336',
    '--load-4bit',
    '--image-root', 'runs/smoke/images',
    '--class-file', 'runs/smoke/classes.txt',
    '--dataset-format', 'plain',
    '--image-aspect-ratio', 'resize',
    '--max-new-tokens', '128',
    '--limit', '1',
    '--sam-checkpoint', 'models/sam/sam_vit_b_01ec64.pth',
    '--sam-model-type', 'vit_b'
)
conda run -n fseg-llava --no-capture-output python infer.py @SmokeArgs --sam-device cpu --batch-size 1 `
  --output-dir runs/smoke/b_cpu_bg --output-dir-nobg runs/smoke/b_cpu
conda run -n fseg-llava python -c "from PIL import Image; import numpy as np; img = Image.open('runs/smoke/images/truck.jpg'); mask = Image.open('runs/smoke/b_cpu_bg/truck.png'); x = np.asarray(mask); labels, counts = np.unique(x, return_counts=True); print(mask.size, dict(zip(labels.tolist(), counts.tolist()))); assert mask.size == img.size and (x == 1).any()"
```

本机实测输出为 1800×1200，卡车标签占 733,106 像素。单图推理耗时 10.60 秒，含权重加载耗时 29.80 秒。PyTorch 峰值分配显存 5,354 MiB，峰值保留显存 5,658 MiB。叠加图在 `runs/smoke/truck_overlay.jpg`，墙面和路缘出现了少量误分，可用于检查背景抑制。

比较档位时给各次运行使用不同输出目录。每档记录运行前空闲显存、推理峰值显存、每图耗时、是否触发 CUDA OOM 自动拆批、是否写出有效前景掩码。批大小测到自动拆批时，按成功的实际子批大小记结果。

```powershell
# 另开 PowerShell 记录整卡占用，完成实验后按 Ctrl+C
nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv -lms 500
```

本次 VOC 探测使用验证集前 5 张图和全部 20 个前景类，样本在 `runs/voc-pilot/`。每图耗时从权重加载完成后开始计，CPU 测试设 8 个 PyTorch 线程。结果可在同一样本上复查。 [VOC 2012 验证样本来源](https://huggingface.co/datasets/shijli/voc2012)

| SAM 档位 | 类别批大小 | 结果 | PyTorch 峰值已分配 / 保留显存 | 平均每图 |
| --- | ---: | --- | ---: | ---: |
| ViT-B CPU | 1 | 卡车单图掩码通过 | 5,354 / 5,658 MiB | 10.60 秒 |
| ViT-B CUDA | 2 | VOC 5/5，mIoU 61.34% | 7,158 / 7,486 MiB | 21.24 秒 |
| ViT-H CPU | 1 | VOC 1/1，首图掩码与批 2 逐像素一致 | 5,371 / 5,724 MiB | 39.33 秒 |
| ViT-H CPU | 2 | VOC 5/5，mIoU 75.49% | 6,427 / 6,884 MiB | 40.15 秒 |
| ViT-H CPU | 4 | 首图未完成，显存剩约 27 MiB 且首批长时间占满 GPU，主动停止 | 整卡已用约 7,931 MiB | 未完成 |

最高通过五图验证的配置是 **LLaVA v1.5 7B NF4、SAM ViT-H CPU、336×336 输入和类别批 2**。该档启动前可用显存为 7,099 MiB，进程峰值工作集为 6,706 MiB。日常 VOC 实验建议先用 ViT-H CPU 批 1。首图两档掩码逐像素一致，批 1 少保留 1,140 MiB 显存，同一图耗时 39.33 秒与 41.45 秒。空闲显存约 7 GiB 时可尝试批 2。ViT-B CPU 批 1 适合快速检查代码和可视化。

五图 mIoU 用于检查评分流程。论文基准比较应使用完整验证集，并记录量化方式、SAM 骨干和类别提示。可以复跑本机最高通过档。

```powershell
& .\runs\smoke\run_voc.ps1 -Sam vit_h -SamDevice cpu -BatchSize 2 -Limit 5
```

## 4. PASCAL VOC 2012 实验入口

使用官方验证集的 `JPEGImages`、`SegmentationClass` 和 `ImageSets/Segmentation/val.txt`。类别文件从第一行起依次映射为 1–20，背景为 0，标注中的无效像素为 255。下面用 ViT-H CPU 批 1 建立日常实验基线。

```powershell
New-Item -ItemType Directory -Force datasets | Out-Null
$Archive = 'datasets/VOCtrainval_11-May-2012.tar'
curl.exe -fL -C - -o $Archive https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
if ($LASTEXITCODE -ne 0) { throw 'VOC 数据包下载未完成。' }
if ((Get-FileHash $Archive -Algorithm MD5).Hash -ne '6cd6e144f989b92b3379bac3b3de84fd') {
    throw 'VOC 数据包校验失败。'
}
tar.exe -xf $Archive -C datasets
```

```powershell
$Voc = 'datasets/VOCdevkit/VOC2012'
New-Item -ItemType Directory -Force runs/voc | Out-Null
@(
    'aeroplane, airplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'dining table', 'dog', 'horse', 'motorbike, motorcycle', 'person',
    'potted plant', 'sheep', 'sofa, couch', 'train', 'tv monitor, television'
) | Set-Content -Encoding ascii runs/voc/classes.txt

$VocArgs = @(
    '--model-path', 'models/llava-v1.5-7b',
    '--vision-tower', 'models/clip-vit-large-patch14-336',
    '--load-4bit',
    '--image-root', "$Voc/JPEGImages",
    '--image-list', "$Voc/ImageSets/Segmentation/val.txt",
    '--class-file', 'runs/voc/classes.txt',
    '--dataset-format', 'voc',
    '--image-aspect-ratio', 'resize',
    '--sam-checkpoint', 'models/sam/sam_vit_h_4b8939.pth',
    '--sam-model-type', 'vit_h',
    '--sam-device', 'cpu',
    '--batch-size', '1',
    '--output-dir', 'runs/voc/pilot_bg',
    '--output-dir-nobg', 'runs/voc/pilot'
)
conda run -n fseg-llava --no-capture-output python infer.py @VocArgs --limit 20 --skip-existing
conda run -n fseg-llava python tools/evaluate_miou.py `
  --pred-dir runs/voc/pilot_bg --gt-dir "$Voc/SegmentationClass" `
  --image-list "$Voc/ImageSets/Segmentation/val.txt" --num-classes 21 --ignore-index 255 --limit 20
```

先用 20 张算单图耗时和检查标签映射。固定参数后在独立输出目录去掉 `--limit`，运行完整验证集。分片可用 `--start`、`--limit`，同一配置可加 `--skip-existing` 续跑。汇报 mIoU 前检查 `evaluated` 和 `missing`。COCO-Object 实验须先取得与论文一致的 80 个前景类和背景标注协议，统一类别 ID、重叠区域及忽略标签，才能用评估脚本比较结果。

## 5. 毕设可行性

| 项目 | 本机检测或推导 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8,188 MiB 专用显存，驱动 566.07。实测空闲约 5.1–6.9 GiB，随桌面占用变化 |
| CPU 与系统内存 | Intel Core i9-13980HX，32 逻辑线程，系统可见内存约 15.6 GiB。检查时约 3.4 GiB 可用 |
| C 盘 | 开始配置时约 101 GiB 可用。足以放一套 7B 权重、SAM、VOC 与实验输出。保留空间给下载缓存、环境和页面文件 |
| 7B FP16 | 仅参数约 12.5–13 GiB，另有视觉编码器、KV 缓存和中间特征。单卡全驻留超出 8 GB |
| 7B 8-bit | 仅语言参数就约 6–6.5 GiB。加上视觉塔、未量化层和生成缓存后，显存余量小于 4-bit 档 |
| 13B NF4 | 仅按每参数 4 bit 估算已约 6 GiB，还需量化元数据、未量化层、视觉塔和推理缓冲。本机整卡并行驻留余量过小 |
| 7B NF4 | 最适合先验证的主干。固定 336 输入与小类别批，SAM 可独立放到 CPU。显存要以真实生成和 SAM 分割的峰值为准 |

**适合完成以无训练分割为主的本科毕设。** 7B NF4 已完成本机端到端推理。论文使用 SAM ViT-H，1.5-7B 在 VOC21 和 COCO-Object 上分别报告 68.0% 和 42.0% mIoU。表 1 中 1.6-13B 在这两项上的结果分别为 64.1% 和 39.1%。先以 1.5-7B 为主干比较特征层、前景筛选和 SAM 提示。 [CVPR 2026 官方论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_The_Power_of_Prior_Training-Free_Open-Vocabulary_Semantic_Segmentation_with_LLaVA_CVPR_2026_paper.pdf#page=6)

按五图实测线性外推，VOC 1,449 张的单轮耗时约为 8.5 小时（ViT-B CUDA 批 2）到 16.2 小时（ViT-H CPU 批 2）。实际速度会随正类数量、解码长度和桌面占用变动。短消融先固定一个子集，再用完整验证集确认选定方案。

1. **建立低显存基线。** 在 VOC 小样本验证类别问答、激活图和 SAM 掩码，再跑完整 VOC 验证集。换用 NF4 或不同 SAM 骨干后，重新测本机 mIoU，记录和论文设置的差异。
2. **做模型层和提示消融。** 固定图像清单、模型权重、量化和 SAM 骨干。比较第 5–9、7–11、7–13 层等候选区间，以及点、框、点加框三种配置。当前层范围在 `llava/inference/postprocess.py` 的 `_extract_class_logits`，提示生成在 `run_sam_postprocess`。同一比较内保持阈值和评价协议一致。
3. **把方法改进集中在语义一致性筛选。** 以原始点加框为基线，验证前景原型与图像块的一致性是否能筛除背景误激活。仓库将其他类的候选点标为 `-1`，SAM 将其编码为占位点。可以把语义一致性筛出的背景点标为 SAM 的负点 `0`，单独做提示消融。用独立样本确定阈值，再检查小目标、背景干扰和多实例图像的失败案例。
4. **按实测时间扩展到 COCO-Object。** 用小跑测得的每图耗时乘以图数和消融组数排预算。COCO 类别问答负担约为 VOC 的四倍，可以先做子集。将整套验证集留给固定参数后的基线和最终改进方案。若要加上 7B 全精度对照，可用 24 GB 或更大显存的 GPU 单独测量。
