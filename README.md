# ICU 时序数据分析与住院结局预测

本课程项目使用 [PhysioNet 2012](https://physionet.org/content/challenge-2012/1.0.0/) 的 12,000 次成人 ICU 住院记录，比较入院后前 6、12、24 和 48 小时的数据对预测院内死亡和住院时长的价值。另有一组探索性实验，根据首日的生理指标对患者进行聚类。

ICU 里的各项检查没有统一的采样间隔。即使两名患者最近一次的检验结果相同，一人可能刚做过多次复查，另一人的结果则来自几小时前。因此，预测模型除了使用测量值，还保留了测量次数、距上次测量的时间和缺失标记。

[研究报告](RESEARCH_REPORT.md)汇总了数据处理、模型比较和误差分析。所有结果均来自内部验证，尚未在其他医院或时间段的数据上验证。

## 实验

| 实验 | 主要比较 |
| --- | --- |
| [01 · 住院时长与院内死亡](Experiments/01_length_of_stay_by_mortality/) | 按出院结局分组，比较 SAPS-I、SOFA 评分与住院时长的关系 |
| [02 · 院内死亡预测](Experiments/02_mortality_prediction_baseline/) | 不同观察时长下的逻辑回归、梯度提升和临床评分基线 |
| [03 · 数据质量与模型稳定性](Experiments/03_mortality_data_quality/) | 缺失值处理、异常值清洗和标签定义对区分度与校准的影响 |
| [04 · 总住院时长](Experiments/04_length_of_stay_regression/) | 岭回归和梯度提升在四个观察时间窗下的预测误差 |
| [05 · 患者分型](Experiments/05_patient_phenotype_clustering/) | 基于首日生理指标的聚类结果在重复抽样下的稳定性 |
| [06 · 剩余住院时长](Experiments/06_remaining_length_of_stay/) | 按个体预测误差和按总床日偏差选择模型的差异 |

实验 06 从入院满 48 小时开始计算剩余住院时间。按个体平均绝对误差选出的梯度提升模型，在测试集上的平均绝对误差为 6.68 天，但低估了 25.6% 的总床日。按总床日偏差选出的校正岭回归模型将低估幅度缩小至 0.71%，个体平均绝对误差则增至 7.22 天。不过，在住院至少 25 天的患者中，后一个模型仍低估了约 59% 的总床日。

## 数据

原始记录和结局文件未包含在仓库中。运行前请按[字段说明](release/README.md)整理数据，并遵守数据集的使用条款。

```text
release/
  README.md
  outcomes.csv
  icu_records/
    <RecordID>.csv
```

[数据探索](EDA/REPORT.md)记录了变量覆盖率、缺失情况和异常值分布。[相关性分析](EDA/CORRELATION_REPORT.md)比较了临床评分、住院时间和院内死亡之间的关系。

## 运行

建议使用 Python 3.11 或更高版本。以下命令均在仓库根目录执行。

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

安装依赖并运行探索性分析，结果保存在 `EDA/output/Distribution/`。

```bash
python -m pip install -r requirements.txt
python EDA/eda.py
```

以下命令复现实验 06 的个体误差与总床日比较。

```bash
python Experiments/06_remaining_length_of_stay/run_experiment.py
```

<details>
<summary>相关性分析和六组实验的运行顺序</summary>

```bash
python EDA/correlation_analysis.py
python Experiments/01_length_of_stay_by_mortality/run_experiment.py
python Experiments/02_mortality_prediction_baseline/run_experiment.py
python Experiments/03_mortality_data_quality/run_experiment.py
python Experiments/03_mortality_data_quality/analyze_selected_models.py
python Experiments/03_mortality_data_quality/analyze_operating_points.py
python Experiments/03_mortality_data_quality/plot_results.py
python Experiments/03_mortality_data_quality/run_course_extension.py
python Experiments/03_mortality_data_quality/analyze_paired_comparison.py
python Experiments/03_mortality_data_quality/analyze_challenge_score.py
python Experiments/04_length_of_stay_regression/run_experiment.py
python Experiments/05_patient_phenotype_clustering/run_experiment.py
python Experiments/06_remaining_length_of_stay/run_experiment.py
python Experiments/06_remaining_length_of_stay/run_course_extension.py
python Experiments/06_remaining_length_of_stay/analyze_plain_average_baseline.py
```

</details>

重新运行脚本会更新分析结果，保留 `release/` 下的原始文件。

课程讲义和作业要求放在 `CourseMaterials/`，汇报安排见[演示提纲](PRESENTATION_PLAN.md)。
