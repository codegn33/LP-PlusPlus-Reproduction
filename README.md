# LP++ 少样本图像分类复现

复现 Huang 等人的 [LP++: A Surprisingly Strong Linear Probe for Few-Shot CLIP（CVPR 2024）](https://arxiv.org/abs/2404.02285) 附录表 6 中三个数据集的 RN50 实验。冻结 CLIP，比较 Standard LP 和 LP++，并以零样本 CLIP 为参照。这里没有重新预训练 CLIP。

## 一条命令核对结果

下载并解压本仓库，在根目录用 Python 3.12 运行，无需安装第三方库、下载图片或使用 GPU：

```console
python verify.py
```

程序从 `correctness.json` 逐任务读取预测对错位，与 `reference_tasks.csv` 的正确数、分母及配对缓存标识交叉核对；再计算配对增益、纠错数、新增错误数和区间，与 `reference_summary.csv` 对照。`reference_ablation.csv` 提供 30 组预测干预计数。预期末两行：

```text
PASS: 300 tasks, 782,600 correctness bits, 150/150 wins, 30 interventions
LP 61.68% | LP++ 78.13% | gain +16.46 pp | LP++ MAE 0.26 pp
```

对错记录由 `export_flags.py` 将预测类别与固定测试标签逐项比较生成，每个任务用十六进制存储，第 i 个样本对应小端整数的第 i 位（最低位为第 0 位）。这条命令核查统计一致性，不执行模型推理，也不从已压缩的对错位还原类别。重新推理见下文。

## 实验结果

每个单元格为 10 个种子的平均 Top-1（%）。最后一列为每个单元格的测试预测次数，重复评测同一批图片。

|数据集|方法|1-shot|2-shot|4-shot|8-shot|16-shot|分母|
|---|---|---:|---:|---:|---:|---:|---:|
|Caltech101|Standard LP|68.29|77.78|84.47|88.33|91.07|24,650|
|Caltech101|LP++|88.50|89.25|90.77|91.68|92.67|24,650|
|DTD|Standard LP|30.32|41.07|50.95|58.89|64.67|16,920|
|DTD|LP++|47.67|53.15|57.62|62.30|66.37|16,920|
|Oxford Pets|Standard LP|29.23|42.28|55.40|67.21|75.17|36,690|
|Oxford Pets|LP++|84.22|84.67|87.04|87.54|88.53|36,690|

总体对 15 个设置等权，差值在舍入前计算。LP++ 与原文均值的平均绝对差为 0.26 个百分点，最大偏差出现在 Oxford Pets 2-shot（84.67% 对 85.74%）。该数据集零样本为 3145/3669，1、2-shot 均未超过零样本。不能由对 Standard LP 的优势推出适配总是有益。

## 从原图开始复现

实测环境：Windows 11、Python 3.12.14、RTX 4060 Laptop 8 GB、16 GB 内存。使用 Git、curl 及支持 CUDA 12.8 的驱动。以下 PowerShell 命令在仓库根目录运行，预留至少 10 GB 空间。图中文字使用微软雅黑。

```powershell
python -m venv .runtime
.\.runtime\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python fetch.py
python check_data.py
python audit.py
python features.py
python train.py PP
python train.py LP
python analyze.py
python ablation.py
python plots.py
python recheck.py
```

`fetch.py` 获取[作者代码](https://github.com/FereshteShakeri/FewShot-CLIP-Strong-Baseline/tree/f81054f995b060f8348d20e7306e15889b70c786)、RN50、图像和[固定划分](https://github.com/jusiro/CLIP-Conformal/tree/1a29cedd65a780696e40e2e099dd23d116d9ca39/local_data/datasets/splits)。按 SHA-256 核验下载文件，划分校验时统一为 LF。网络受限时可按脚本中指定的地址和文件名手动放置，再次运行。请遵守各来源的使用条件。

|数据源|类别|训练池 / 验证池 / 测试集|下载文件位置|
|---|---:|---|---|
|[Caltech101](https://data.caltech.edu/records/mzrjq-6wc02)|100|4128 / 1649 / 2465|`downloads/cal.zip`|
|[DTD](https://www.robots.ox.ac.uk/~vgg/data/dtd/)|47|2820 / 1128 / 1692|`downloads/dtd.tar.gz`|
|[Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/)|37|2944 / 736 / 3669|`downloads/pets.tar.gz`|

## 实现与复用边界

- `features.py` 用 6 个线程读取图片，按批重放采样与增强，缓存三个测试集及 150 对训练、验证特征。种子 1–10；每类各取 K 张训练和验证样本，不足时有放回抽样。编码批量 256，测试 100。
- `train.py` 将缓存交给作者的两个训练函数，记录逐图预测、参数和验证曲线。LP++ 全批更新 300 步，动量 0.9，验证并列取最后一步。记录器依赖固定版本的日志和局部变量，升级上游时应重新验证。`train.py PP 1` 可仅运行第一个任务。已存在的缓存和任务会跳过，改变配置请用新目录。
- `analyze.py` 从 `results/` 中的 300 个 JSON、缓存和测试标签重建任务表、汇总表和类别统计；配对区间为十次差值的均值 ± 2.262157 × 样本标准差 / √10，仅描述固定测试集上的抽样波动。
- `ablation.py` 在选定步数比较完整分数和去掉文本项后的分数；`plots.py` 生成图表；`recheck.py` 对 Caltech101 1-shot、种子 1 重新编码原图，检查特征和正确数。硬件和依赖差异可能引起数值变化。不要用 `python -O` 关闭实验断言。
- 如需为另一轮完整实验导出对错位，在新副本运行 `python export_flags.py`，再将 `results/` 中的 tasks、summary、ablation 三表另存为根目录对应的 `reference_*.csv`。原始参考文件请保留在另一份副本中。

本仓库的复现实验脚本采用 MIT 许可。算法来自原论文，作者训练函数通过外部仓库调用；上游代码、模型权重、数据集及划分不随本仓库再分发，也不受本仓库许可覆盖。
