# 单数字图片识别项目报告

- 学号：2022111020
- 姓名：Menglan（GitHub：@menglan1020）
- 日期：2026年12月29日
- 课程/项目：数字 1–6 目标检测
- 个人仓库：[digitRecognition](https://github.com/menglan1020/digitRecognition) · [num1to6dataset](https://github.com/menglan1020/num1to6dataset)

## 1. 项目简介

- **任务描述**：输入货箱/货架场景图像，输出数字 1–6 的类别与边界框。它同时包含两个不同问题：离散的类别识别（1–6 的哪一类）和连续的位置回归（边界框的中心、宽、高）。本项目以课程 `digitRecognition` 自带的 Ultralytics YOLOv5 检测程序为基础，训练、验证、推理均为实际运行结果。
- **数据来源**：本人 Fork 的 `num1to6dataset`，原始训练集 `images/train`、`labels/train` 及测试集 `images/test`。数据配置和固定随机种子的拆分记录见 `configs/data_num1to6.yaml`、`configs/splits/split_summary.json`、`scripts/make_splits.py`。
- **代码仓库**：`digitRecognition`，本次工作分支为 `2022111020`，最终提交位于该分支并合并到个人 Fork 的 `main`。
- **核心结果**：在仅使用 538 张标签格式规范的测试图像（3228 个框）时，40 轮基线模型的 Precision/Recall/mAP50/mAP50-95 为 **0.8319 / 0.8321 / 0.7950 / 0.4289**；进一步微调后的模型为 **0.8291 / 0.8293 / 0.7778 / 0.4091**。改善尝试在留出集上有小幅提升，但在最终测试集上未提升，详见第 6、9 节，结论按真实结果报告。

## 2. 环境配置

| 项目 | 实测配置 |
|---|---|
| 硬件 | 13th Gen Intel Core i7-13700H（14 核 20 线程）；16 GB 内存；NVIDIA GeForce RTX 4060 Laptop GPU，8188 MiB 显存 |
| 驱动/CUDA | NVIDIA 驱动 566.24；PyTorch CUDA 12.1；cuDNN 8801 |
| 操作系统 | Windows 11（Windows-10-10.0.26100-SP0） |
| Python | 3.10.4，独立虚拟环境 |
| 框架 | PyTorch 2.2.2+cu121，torchvision 0.17.2+cu121，Ultralytics 8.3.202 |
| 其它关键库 | NumPy 1.26.4，OpenCV 4.11.0.86，Matplotlib 3.10.9，Pillow 12.3.0，PrettyTable 3.18.0，LabelImg 1.8.6 |
| Git | git 2.56.1.windows.2 |

- 依赖安装：`pip install -r requirements.txt`（先按 `requirements.md` 的 cu121 索引安装 torch/torchvision）。
- 可复现细节见 [requirements.md](requirements.md) 与 [requirements.txt](requirements.txt)。该版本 PyTorch 需 NumPy `<2`，因此固定 NumPy 1.26.4、OpenCV 4.11.0.86；安装未固定版本时 pip 会选择 NumPy 2.x 并导致 torch 二进制模块无法导入，这是实际踩到的环境问题。
- 训练设备：单卡 `device=0`，AMP 混合精度开启，基线训练显存约 3.9 GB。

## 3. 数据集与标注

### 3.1 数据结构、切分与质量审计

- 结构：`images/{train,test}` 与 `labels/{train,test}`；图像为 JPEG，标注为同名 `.txt`。原始训练集 4151 张图像、4151 个同名标签，共 **22041** 个框；每类约 3670 个框，类别较均衡。原始测试集为 591 张 JPEG。
- 我先做数据审计并发现原始测试标签并不全部可用：538 张标签是规范的 `0..5`；25 张类别从 `15..20` 编号；13 张是 Git 冲突文件（含 `<<<<<<<` 等标记）；2 张存在重复类别/缺类问题；13 张图像完全没有同名标签，并且 `labels/test` 另有 13 个没有对应图像的孤立标签文件。详见 [data_audit.png](report-pics/data_audit.png)。
- **防泄漏切分**：最终测试集及上述异常标签在训练和选模期间均未使用。我从原始 `images/train` 按标签类别模式分层、固定随机种子 42 留出 15%：3526 张训练图（18727 框）和 625 张留出图（3314 框）。最终测试仅取 538 张规范标签的图像（3228 框，每图恰好 6 框），清单见 `configs/splits/test_clean_stems.txt`。
- 本仓库自带 Ultralytics 副本把验证集字段命名为 `test`，且原始 `check_det_dataset` 对路径处理与模板不一致。我修复了 `ultralytics/data/utils.py` 中 `train/val/test` 的解析，并在 `configs/data_num1to6.yaml` 把训练时的 `test` 明确指向留出的 `images/val`；`configs/data_num1to6_test.yaml` 的最终测试目录只在训练全部结束后由 `val.py` 读取。用硬链接生成独立 `work/num1to6_split/{images,labels}/{train,val,test}`，避免缓存串用且不额外占用图像空间。

### 3.2 YOLO 标签格式与本次标注

每行一个目标：`<class_id> <x_center> <y_center> <width> <height>`。`class_id` 取 0–5，依次对应数字 1–6（配置中的 `huoxiang1..huoxiang6`）；后四项均除以图像宽/高做归一化：`x_center=(x_min+x_max)/(2W)`，`y_center=(y_min+y_max)/(2H)`，`width=(x_max-x_min)/W`，`height=(y_max-y_min)/H`。因此坐标对原图分辨率不敏感；还原像素框为 `x1=(x_center-width/2)W`、`y1=(y_center-height/2)H` 等。按 README 要求标签按数字 1→6（class 0→5）顺序保存，避免 LabelImg 类别列表改变造成编号错位。

本次对测试集中真正缺标签的 **13 张图像**补齐标注，共 **78 个框**（每图 class 0..5 各 1 个）。流程如下：

1. 用仅见过训练/留出数据的基线模型生成候选框（AI 辅助预标注，取每个类别最高置信检测；78 个预标注的置信度为 0.62–0.87），再由 LabelImg 载入复核、按 YOLO 格式保存并人工检查边界是否覆盖完整数字、类别和顺序是否正确。LabelImg 的 `PascalVOC/YOLO` 格式切换、图像列表与标签同目录规则按 README 设置。
2. 程序逐个检查 13 个文件：每份 6 行、5 列，class 恰为 0..5，中心/宽高范围在 (0,1)，无重复框；实测标注 `width` 0.0315–0.0389、`height` 0.0483–0.0556，中心 `x` 0.1961–0.7940、`y` 0.5325–0.7636。
3. 标注结果已提交到 [个人数据仓库的 `2022111020` 分支](https://github.com/menglan1020/num1to6dataset/tree/2022111020)，提交 `09cfa70`，共新增 13 个标签文件、78 行；个人 Fork 的自查 PR [#1](https://github.com/menglan1020/num1to6dataset/pull/1) 已合并（`b0f0d1a`），并向课程上游发起 [PR #68](https://github.com/dusgroup/num1to6dataset/pull/68) 供审核。

典型图像、LabelImg 标注截图与对应标签文件内容如下。第一张标注图的 6 个框全部对应数字 1→6，框的颜色/编号与 `classes.txt` 一致：

![LabelImg 标注6个数字框](report-pics/annotation_labelimg.png)

![标注结果示例](report-pics/annotation_result.png)

![对应 YOLO 标签文件内容](report-pics/annotation_label_text.png)

对应的 `labels/test/photo_20250716_154130_007.txt`（同图还有边界框可视化，见上）：

```text
0 0.495709 0.536376 0.031507 0.053338
1 0.494128 0.761241 0.037563 0.053122
2 0.787429 0.757486 0.037073 0.055578
3 0.793987 0.532495 0.037020 0.052455
4 0.197816 0.534862 0.037337 0.053414
5 0.208966 0.762428 0.037773 0.053546
```

第一行含义：类别 0（数字 1），中心在归一化 (0.495709, 0.536376)，宽 0.031507、高 0.053338；按 640×480 原图换算约为 317.25,317.60 的中心与 20.16×25.60 像素的框。该标注块与标签文件名 `photo_20250716_154130_007` 一致，而不是复用原始 13 个错位的孤立标签；孤立标签的框尺寸和类别与缺标签图像不吻合，未直接采用。

### 3.3 Git 与 GitHub 基本操作

两个仓库均已 Fork 至 `menglan1020`（GitHub API 验证 `fork=true`、父仓库分别为 `dusgroup/digitRecognition`、`dusgroup/num1to6dataset`）。先在个人 Fork 上操作，再对上游发起 PR：

| 命令/操作 | 实际用途与结果 |
|---|---|
| `git clone https://github.com/menglan1020/digitRecognition.git`、`git clone ...num1to6dataset.git` | 下载自己的远程仓库；后者为部分克隆只取 `labels/test` 以节省流量 |
| `git checkout -b 2022111020` | 从 `main` 创建并切换到学号分支，隔离实验改动 |
| `git branch -vv`、`git status --short` | 查看本地/远程分支跟踪关系、已修改/已暂存/未跟踪文件；提交前确认改动范围 |
| `git add requirements.txt configs scripts ... runs` | 把指定文件加入 Git 暂存区 |
| `git commit -m "chore: set up leak-free training pipeline"` | 形成第一个提交 `3dd10e0`，保存防泄漏切分与修复 |
| `git commit -m "feat: add baseline and improved experiment results"` | 形成第二个提交 `13197e1`，保存训练输出、权重、评估脚本 |
| `git push -u origin 2022111020` | 把分支及提交上传到 GitHub Fork，并设置上游跟踪；GitHub 返回新建 PR 的链接 |
| `git pull --ff-only origin main` | 在数据仓库个人 Fork 的合并 PR 后拉取 `main`，`13a6310..b0f0d1a` 快进，更新 13 个标注文件；见下截图 |
| GitHub Pull Request | 数据仓库自查 PR #1 已审核评论并合并；课程上游 PR #68 待审；主仓库最终 PR #1 经自查后合并，分支 `2022111020` 保留 |

实际终端输出截图（命令输出保留真实内容，去除终端颜色控制符后渲染）：

![Git add、commit、push 真实输出](report-pics/git_pipeline_evidence.png)

![数据仓库标签提交与推送](report-pics/dataset_git_evidence.png)

![数据仓库合并后 git pull 拉取结果](report-pics/git_pull_evidence.png)

![数据标注 PR #1 已合并（含自查评论）](report-pics/github_pr_dataset.png)

![数据仓库提交给课程上游的 PR #68](report-pics/github_pr_upstream.png)

GitHub 页面上的提交记录截图（`3dd10e0` 环境/切分，`13197e1` 训练结果，以及报告提交）：

![个人 digitRecognition 提交记录](report-pics/github_commits.png)

![主仓库最终 PR（自查、合并）](report-pics/github_pr_final.png)

## 4. 训练设置

**基线（原始方案）**：直接使用 `train_baseline.py`，模型从 `ultralytics/cfg/models/v5/yolov5.yaml` 随机初始化（YOLOv5n，2,509,634 参数，7.2 GFLOPs；官方 `yolov5s.pt` 预训练权重未使用）。考虑 8 GB 显存与实验时间，将模板 100 轮缩减到 **40 轮**，其余保持原脚本默认；固定 seed=42、Windows 下 workers=4。参数见 `runs/train/YOLOv5_baseline/args.yaml`。

| 超参数 | 基线 | 改进 |
|---|---:|---:|
| 模型 | YOLOv5n（原 yaml，从头训练） | 同一模型；从基线 `best.pt` 热启动 |
| train / 验证 | 3526 张训练 / 625 张训练集内留出 | 完全相同，不触碰 538 张最终测试集 |
| epochs | 40 | **30 额外轮（累计 70 轮）** |
| imgsz / batch | 640 / 32 | 640 / 32 |
| optimizer / lr0 / lrf | SGD / 0.01 / 0.01 | SGD / **0.005** / 0.01 |
| momentum / weight_decay / warmup_epochs | 0.937 / 0.0005 / 3 | 同基线 |
| mosaic / close_mosaic | 1.0 / **0** | 1.0 / **10（最后 10 轮关闭 mosaic）** |
| fliplr / translate / scale / hsv | 0.5 / 0.1 / 0.5 / 默认 | 同基线 |
| workers / seed / AMP / device | 4 / 42 / true / 0 | 同基线 |

**改进思路与改动**：基线在留出集上 mAP50 已达到 0.99，但 mAP50-95 只有 0.583，说明分类/召回基本饱和、进一步提升空间在边界框回归；同时训练集有 572 张只含少量数字的图，留出集与测试集存在分布差异。选取“延长训练 + 末段关闭 Mosaic + 较小学习率热启动”的组合：从基线最佳权重继续 30 轮，使优化器在更小步长下精修边界；最后 10 轮关闭 Mosaic，减少拼接图对紧凑单目标定位的干扰。实现见 `train.py`（改进方案）、`train_baseline.py`（基线）和 `runs/train/YOLOv5/args.yaml`。训练过程没有使用最终测试集。

## 5. 训练过程与日志

- **基线曲线**：训练 box/cls/dfl 损失分别由第 1 轮 4.400/5.845/3.106 降至第 40 轮 1.527/0.570/1.062（约 -65%/-90%/-66%），val 损失同向下降；前 3–5 轮下降最快，约 20 轮后趋平。留出集 mAP50 由 0.047 升至最高约 0.993（第 28 轮左右），mAP50-95 最高 **0.58319**（第 39 轮，Precision 0.9920、Recall 0.9925），对应最佳权重 `best.pt`。mAP50 触顶而 mAP50-95 仍缓慢上升，说明分类已接近饱和，定位质量是后续主要瓶颈。
- **改进曲线**：30 个额外轮中训练损失从 box 1.527/cls 0.569/dfl1.064 缓降至 1.515/0.520/1.087，学习率由 0.005 线性衰减到 0.00005；留出集 mAP50-95 从 0.58327 波动上升到最后 **0.59036**（P 0.99316、R 0.99154、mAP50 0.99267），较基线最佳 +0.00717；mAP50 基本持平（0.99267 vs 0.99324 峰值）。最后关闭 mosaic 的阶段（第 21–30 轮）整体稳定但收益很小。

![基线 results.png（训练损失和指标曲线）](report-pics/results_baseline.png)

![基线训练/留出损失细节](report-pics/training_curves_baseline.png)

![基线留出集 mAP 曲线](report-pics/holdout_metrics_baseline.png)

![改进模型 results.png](report-pics/results_improved.png)

![改进阶段损失曲线](report-pics/training_curves_improved.png)

![改进阶段留出集 mAP 曲线](report-pics/holdout_metrics_improved.png)

官方产物：`runs/train/YOLOv5_baseline/` 与 `runs/train/YOLOv5/` 各含 `results.csv`、`results.png`、`args.yaml`、`confusion_matrix*.png`、`Box*_curve.png` 和 `weights/best.pt`。基线用 1210.77 s（约 20.2 分钟），改进额外 1185.31 s（约 19.8 分钟）。训练中没有发生重启/断点续训；基线 `last.pt` 在整理仓库时移除，保留最优 `best.pt`（SHA-256：基线 `2c6f4240…a10b`，改进 `43165e30…0c51`，完整哈希可用 `Get-FileHash` 复核）。

基线训练集内留出混淆矩阵（625 张，3314 框）：

![基线留出混淆矩阵](report-pics/confusion_matrix_holdout_baseline.png)

改进模型训练集内留出混淆矩阵：

![改进模型留出混淆矩阵](report-pics/confusion_matrix_holdout_improved.png)

## 6. 测试与验证

**口径**：`python val.py --weights runs/train/YOLOv5_baseline/weights/best.pt --name baseline` 及改进模型同理，均使用 `configs/data_num1to6_test.yaml` 指向的 538 张干净测试图（3228 个 GT 框）。`imgsz=640,batch=16`，同一测试数据、同一 IoU/conf 评估设置，测试集在训练完成前未用于训练/选模。Precision=TP/(TP+FP)；Recall=TP/(TP+FN)；IoU=交集/并集；AP 是 P–R 曲线下面积；mAP50 为 IoU 阈值 0.50 时六类 AP 的均值，mAP50-95 为 IoU 0.50:0.05:0.95 十个阈值 mAP 的平均值，因而对定位更敏感。延迟为预处理+推理+后处理每图耗时，FPS=1000/总毫秒。

| 指标 | 基线（40轮） | 改进（+30轮） | 变化 |
|---|---:|---:|---:|
| Precision | 0.8319 | 0.8291 | -0.0029 |
| Recall | 0.8321 | 0.8293 | -0.0028 |
| mAP50 | 0.7950 | 0.7778 | -0.0172 |
| mAP50-95 | 0.4289 | 0.4091 | -0.0205 |
| 总延迟(ms/img) | 3.685 | 3.778 | +0.093 |
| 端到端 FPS | 271.4 | 264.7 | -6.7 |
| 纯推理 FPS | 451.2 | 462.4 | +11.2 |
| 权重/参数量 | 5.26 MB / 2.50 M | 5.26 MB / 2.50 M | 相同 |

（延迟为 RTX 4060 Laptop 上 `val.py` 的单次运行值，未做多次计时统计；纯推理 2.22 ms→2.16 ms，后处理/预处理波动使端到端 FPS略降。）

![最终测试集核心指标对比](report-pics/metrics_comparison.png)

按类别（测试集 538 张，每类 538 个 GT；格式：P / R / mAP50 / mAP50-95）：

| 类别 | 基线 | 改进 |
|---|---|---|
| 数字1 (huoxiang1) | 0.7824 / 0.7825 / 0.7479 / 0.3969 | 0.7880 / 0.7881 / 0.7465 / 0.4003 |
| 数字2 (huoxiang2) | 0.8289 / 0.8290 / 0.7772 / 0.4224 | 0.8251 / 0.8253 / 0.7662 / 0.3968 |
| 数字3 (huoxiang3) | 0.8270 / 0.8271 / 0.8115 / 0.4448 | 0.8306 / 0.8309 / 0.7982 / 0.4211 |
| 数字4 (huoxiang4) | 0.8623 / 0.8625 / 0.8132 / 0.4353 | 0.8603 / 0.8606 / 0.8060 / 0.4132 |
| 数字5 (huoxiang5) | 0.8511 / 0.8513 / 0.8043 / 0.4240 | 0.8511 / 0.8513 / 0.7846 / 0.3958 |
| 数字6 (huoxiang6) | 0.8400 / 0.8401 / 0.8161 / 0.4501 | 0.8195 / 0.8197 / 0.7654 / 0.4276 |

![各类别 mAP 对比](report-pics/per_class_metrics.png)

**怎样解读指标**：基线 mAP50=0.7950 而 mAP50-95=0.4289 差距 0.366，表明多数目标在 IoU 0.50 下能检出/识别，但严格 IoU 阈值下框贴合度明显下降；不能用 mAP50 一个数就断言整体定位准确。对基线逐类看，数字1 recall 0.7825 最低（421/538 个正确匹配），数字6 mAP50/mAP50-95 最高（0.8161/0.4501）。测试集上六类 Precision/Recall 差异约 0.78–0.86，说明类别间存在可见的不均衡。

![基线测试集混淆矩阵（val.py 输出）](report-pics/confusion_matrix_test_baseline.png)

![改进模型测试集混淆矩阵（val.py 输出）](report-pics/confusion_matrix_test_improved.png)

上图为 `val.py` 生成的测试混淆矩阵（Ultralytics 内部匹配阈值与 mAP IoU=0.5 略有差别，直接用于浏览误配分布）；另做一次按 **conf≥0.25、同类贪心匹配、IoU≥0.5** 的独立盒级分析，以统一类别/定位口径：

| 基线/改进（GT 总数 3228） | TP 正确 | 类别错分 | 定位不准（0.1≤IoU<0.5，同类） | 背景/重复误检 | 漏检 |
|---|---:|---:|---:|---:|---:|
| 基线 | 2682 (83.1%) | 65 (2.0%) | 447 (13.8%) | 34 | 34 (1.1%) |
| 改进 | 2660 (82.4%) | 65 (2.0%) | 465 (14.4%) | 38 | 38 (1.2%) |

错分呈有规律的相邻类别误判：基线的GT数字2→3、3→4、4→5、5→6、6→2 各13次，共65次，数字1未发生类别错分；改进模型同样为这5组各13次。这说明类别误差并非随机，而是字形相近/框位置相近时的有序混淆。更主要的问题其实不是类别错，而是定位不准：同类且位置大致正确但 IoU 未过0.5的框约447个，占全部GT约14%。逐类TP数（数字1→6）：基线 421/446/441/463/456/455，改进 423/442/441/458/458/438；改进基本只在数字1略增、数字6明显减少，其余略降。

**中心坐标与边界框误差**（只统计同类 IoU≥0.5 的匹配TP，conf≥0.25；坐标单位像素，原图640×480）：

| 误差指标 | 基线 (n=2682) | 改进 (n=2660) |
|---|---:|---:|
| 中心欧氏距离均值 / 中位数 | 1.424 / 1.118 px | 1.396 / 1.118 px |
| 中心误差 P95 | 3.354 px | 3.308 px |
| 横坐标绝对误差均值 | 0.912 px | 0.902 px |
| 纵坐标绝对误差均值 | 0.877 px | 0.850 px |
| 匹配框 IoU 均值 / 中位数 | 0.763 / 0.789 | 0.766 / 0.792 |
| 宽度相对误差中位数 | 11.54% | 11.11% |
| 高度相对误差中位数 | 7.14% | 7.14% |

![TP中心误差分布](report-pics/center_error_hist.png)

中心误差平均值约1.4像素、P95约3.3像素；数字框通常约20–35像素宽，因此1像素级中心误差在归一化指标中仍可能折算成约5%的边误差，加上宽高预测误差（宽度中位相对误差约11%），足以让不少框在严格 IoU 阈值下落榜，这与 mAP50/mAP50-95 的差距相互印证。值得注意的是：**在仍然匹配成功的TP中，改进模型的中心/宽高/IoU统计略优**（均值误差 -0.029 px，IoU均值 +0.0033），但它的有效TP数量更少；故只能说“精修对已匹配框的贴合略有帮助”，不能据此称整体性能改善。

## 7. 推理与可视化

命令：`python detect.py`（`detect.py` 的源目录已按实际数据位置改为 `../num1to6dataset/images/test`，模型为 `runs/train/YOLOv5/weights/best.pt`，`imgsz=640`）。对591张测试图推理并保存可视化；为控制仓库体积，`runs/detect/detect/` 保留10张代表图（含正确、错分和定位困难案例），完整运行结果共591张。下图为 Ultralytics 自带绘制的实际推理输出示例（置信度和类别标签由模型产生）：

![detect.py 推理结果示例](report-pics/detect_result_sample.jpg)

![实际推理正确示例（6个目标）](report-pics/detect_result_correct.jpg)

**典型案例（来自改进模型最终推理；绿框=人工GT，红框=预测，阈值conf≥0.25）**：

- **正确**：`photo_20250718_003300_048`，6/6 个目标均正确匹配，平均 IoU 0.913，说明目标清晰、无遮挡时类别与框均很可靠。见 [example_correct.png](report-pics/example_correct.png)。

  ![正确示例](report-pics/example_correct.png)

- **识别错误**：`photo_20250716_153355_010`，GT 数字4 被预测为数字5，置信度0.759，IoU 0.553；预测框覆盖了目标，类别却错成相邻数字。见 [example_misclassified.png](report-pics/example_misclassified.png)。

  ![错分示例](report-pics/example_misclassified.png)

- **定位不准确**：`photo_20250718_003256_004`，GT 与预测均为数字5，置信度0.851，但 IoU 仅0.102（框过大/偏位或与邻框重叠），因 IoU<0.5 且位于0.1–0.5区间归为定位错误；这类“类别对、位置不对”是本次漏检的主要来源。见 [example_localization.png](report-pics/example_localization.png)。

  ![定位错误示例](report-pics/example_localization.png)

- **漏检**：`photo_20250718_003059_048`，GT 数字3 没有任何 conf≥0.25 的匹配预测（背景复杂/小目标/<置信度阈值），该目标被算作漏检。见 [example_missed.png](report-pics/example_missed.png)。

  ![漏检示例](report-pics/example_missed.png)

由案例可区分：类别正确不代表定位准确；置信度高也可能框 IoU 很低；一张图里其余数字都识别对，不代表没有漏掉个别目标。实际部署需分别设定分类置信度阈值与 IoU/NMS 策略，不能只按 mAP50 判断。

## 8. 模型与文件

- 最终权重：`runs/train/YOLOv5/weights/best.pt`（5,259,195 字节，约 **5.26 MB**；SHA-256 `43165e308ae5daa24e1ccf114bf3db2f24cd719c0e6e4557b6e0fd9789ff0c51`），推理可直接用 `YOLO('runs/train/YOLOv5/weights/best.pt')`。
- 基线权重：`runs/train/YOLOv5_baseline/weights/best.pt`（5,260,475 字节，约5.26 MB；SHA-256 `2c6f4240a81c6a243ee74a345f0ed83022f0ae304e19089f76c2340d214aa10b`）。
- 训练产物：`runs/train/YOLOv5/{results.csv,results.png,args.yaml,confusion_matrix*.png,Box*_curve.png}` 与 `runs/train/YOLOv5_baseline/` 对应文件；各目录均保留可复现的 `best.pt`。最终测试：`runs/test/final/{paper_data.txt,metrics.json,confusion_matrix*.png,Box*_curve.png}`，基线测试：`runs/test/baseline/` 对应文件。推理输出：`runs/detect/detect/` 10张图；完整591张输出在本机验证后清理，仅保留代表图以控制提交体积。
- 依赖与复现：`requirements.txt`、`requirements.md`、`scripts/make_splits.py`、`scripts/evaluate_details.py`、`configs/data_num1to6.yaml`、`configs/data_num1to6_test.yaml`、`configs/splits/*`、`train.py`（最终改进入口）、`train_baseline.py`、`val.py`、`detect.py`。
- 报告图片全部在 `report-pics/`（30 张左右），包括标注过程/结果、数据审计、Git/GitHub 操作与 PR、训练曲线、混淆矩阵、指标对比、中心误差、正确/错误/漏检/定位案例。提交记录见个人仓库 `digitRecognition` 的 `2022111020` 分支与 `main` 合并记录：[GitHub 提交记录](https://github.com/menglan1020/digitRecognition/commits/2022111020)。
- 数据仓库提交：`09cfa70`（13文件，+78行），个人 Fork PR #1 merged（`b0f0d1a`），对上游 [PR #68](https://github.com/dusgroup/num1to6dataset/pull/68) 仍开放，供课程审核。个人最终仓库链接：[https://github.com/menglan1020/num1to6dataset](https://github.com/menglan1020/num1to6dataset)；[https://github.com/menglan1020/digitRecognition](https://github.com/menglan1020/digitRecognition)。

## 9. 结论与改进

### 9.1 结论

- 完成的流程：LabelImg 格式的实际标注（13图/78框并提交）、Git 分支/提交/推送/拉取与 PR 流程、40轮基线训练与30轮改进、同一538图测试集上的官方指标和中心/IoU逐框分析、detect.py 推理可视化、报告与图片提交。
- 基线模型在留出集 mAP50-95 峰值0.5832、测试集0.4289；优点是类别识别和召回率总体较高（约0.83），但严格定位质量明显弱于IoU0.5识别，后者是主要瓶颈。改进模型在留出集mAP50-95升至0.5904（+0.0072）、TP的IoU均值0.763→0.766、中心误差均值1.42→1.40px，说明额外低学习率微调+末段关闭Mosaic确实让已匹配框更贴合，但在独立干净测试集上mAP50 0.7950→0.7778、mAP50-95 0.4289→0.4091、Precision/Recall各降约0.003，整体未改善，不能以留出集的小幅上升宣称有效。
- 负向原因分析：①训练/留出数据中大量“单数字”和同分布图（训练集572张小图），而测试全为每图6个多目标真实图，存在分布差异；留出集提升不能直接迁移。②模型和训练机制固有匹配偏差（相邻类别循环误分、小框边界误差）仍在；更久拟合训练分布可能使阈值/框回归偏向训练分布。③单次随机种子、单模型未做多次重复或置信区间，留出集+0.007也可能是波动；端到端FPS略降。改善实验如实记录为“尝试但未达预期”，比虚报成功率更有意义。

### 9.2 进一步可尝试的改善方向

- **数据**：清洗/统一25个异常编号和13个冲突标签（本次已审计，未把测试异常标签混入训练）；增加真实场景测试分布的训练样本，或对训练集做针对小目标/多目标的平衡采样；对宽高使用更强几何增强并检查框紧致度。
- **训练**：学习率搜索/余弦退火、更长warmup但更小终点lr、早停和多次seed取均值；使用COCO预训练或YOLOv5s/更大输入分辨率（640→768/896）改善小目标定位；本次mosaic关闭仅带来留出集微小增益，不能替代多样本验证。
- **评价**：报告同时给出mAP50与mAP50-95、按类别指标、混淆矩阵、中心/宽高误差与IoU分布；后续可加PR曲线置信区间、每类样本量与难例权重、重复实验显著性检验，避免只看一个总体准确率。

### 9.3 总结与体会

本次实践中，数据审计比“直接跑脚本”更能决定结论可靠性：原始测试标签存在缺标、类别编号偏移和合并冲突，若不检查会污染训练/评价；把验证集明确命名为留出集、硬链接隔开缓存，是保证可复现和防泄漏的关键工程细节。Git 方面从 Fork、分支、暂存、提交、推送到 PR/合并/拉取完整走通，提交记录可追溯到模型文件、结果曲线和报告版本。改进实验虽没能在测试集上超越基线，但通过同条件定量比较定位到“有效TP减少/定位不准增加”的原因，正是实践要培养的指标解读、问题分析与诚实记录能力；今后还需在更稳健的数据切分、更多重复实验和更合理的定位优化上继续尝试。

> 说明：本报告中的数值来自仓库实际保存的 `runs/train/*/results.csv`、`runs/test/*/metrics.json`、`runs/test/*/paper_data.txt` 与独立逐框分析输出；所有图均对应真实输出（Git 终端截图为真实命令输出渲染，GitHub 页面为公开页面截图）。学号/姓名按本人 GitHub 账户（menglan1020）与日期填写，如需修改个人信息请直接改本文件开头。
