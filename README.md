# Forecasting hospital stays from ICU records

**A model can predict individual stays relatively well and still underestimate demand for beds.** This study uses the first 48 hours of ICU records to compare those two objectives.

[Experiment and subgroup results](Experiments/06_remaining_length_of_stay/) · [Full study in Chinese](RESEARCH_REPORT.md) · [Input format](release/README.md)

## One cohort, two objectives

Of 12,000 [PhysioNet 2012](https://physionet.org/content/challenge-2012/1.0.0/) admissions, 11,828 had a valid hospital stay of at least two days. The target was time remaining in hospital after those first two days. Model selection used the validation set. These results are from the same 1,775 held-out admissions.

| Selection criterion | Selected model | Mean absolute error per admission | Total bed-day bias |
| --- | --- | ---: | ---: |
| Smallest individual error | Gradient boosting | **6.68 days** | −25.60% |
| Smallest absolute error in the total | Ridge with Duan’s smearing correction | 7.22 days | **−0.71%** |

Both models predict log-transformed durations. The ridge estimate uses out-of-fold residuals to correct the conversion back to days. The two rows differ in both model and conversion, so the comparison cannot isolate the effect of the correction alone.

The small overall bias hides a large error. Among the 223 admissions lasting at least 25 days, the corrected model still underestimated remaining bed-days by about **59%**. This retrospective course project has no external validation.

## Reproduce the comparison

Prepare the [input files](release/README.md) locally. From the repository root, use Python 3.11 or later in a virtual environment.

```sh
python -m pip install -r requirements.txt
python Experiments/06_remaining_length_of_stay/run_experiment.py
```

<details>
<summary>研究范围与其他实验 · Mortality, robustness and patient subgroups</summary>

| 实验 | 主要比较 |
| --- | --- |
| [01 · 住院时长与院内死亡](Experiments/01_length_of_stay_by_mortality/) | 按出院结局分组，比较 SAPS-I、SOFA 评分与住院时长的关系 |
| [02 · 院内死亡预测](Experiments/02_mortality_prediction_baseline/) | 不同观察时长下的逻辑回归、梯度提升和临床评分基线 |
| [03 · 数据质量与模型稳定性](Experiments/03_mortality_data_quality/) | 缺失值处理、异常值清洗和标签定义对区分度与校准的影响 |
| [04 · 总住院时长](Experiments/04_length_of_stay_regression/) | 岭回归和梯度提升在四个观察时间窗下的预测误差 |
| [05 · 患者分型](Experiments/05_patient_phenotype_clustering/) | 基于首日生理指标的聚类结果在重复抽样下的稳定性 |
| [06 · 剩余住院时长](Experiments/06_remaining_length_of_stay/) | 按个体预测误差和按总床日偏差选择模型的差异 |

[数据探索](EDA/REPORT.md)记录了各项检查的覆盖率和缺失情况。[相关性分析](EDA/CORRELATION_REPORT.md)比较了临床评分、住院时间和院内死亡之间的关系。

</details>

<details>
<summary>完整运行顺序 · All experiment commands</summary>

```sh
python EDA/eda.py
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

Re-running the scripts updates the analysis outputs. Keep the input files in `release/`.

</details>
