# ICU 入院后的前 48 小时

病人进 ICU 两天了，还要在医院住多久？如果把每个人预计还要住的天数加起来，能不能估出这批病人总共还需要多少床日？

我在[实验 06](Experiments/06_remaining_length_of_stay/) 里试了几种模型。按每位患者的平均绝对误差来选，梯度提升在验证集上表现最好。到了测试集上，平均每人差 6.68 天，所有人的预测值加起来却比实际总床日少了 **25.6%**。

如果改按总床日的误差来选，经过校正的岭回归更合适。它在测试集上只低估了 0.71%，但平均每人的误差增到了 7.22 天。再把住院至少 25 天的患者单独拿出来看，这组人的总床日仍然被低估了约 59%。

这组实验用的是 PhysioNet 2012 的 ICU 记录。我还比较了入院后第 6、12、24、48 小时做院内死亡预测的结果，还用第一天的生理指标做了患者聚类。各项实验的结果和局限都写在[研究报告](RESEARCH_REPORT.md)里。

分析代码和结果放在 `EDA/` 和 `Experiments/` 里。`CourseMaterials/` 单独存放课程讲义和作业要求，文中的结果都来自本仓库的实验。

## 数据

原始数据来自 [PhysioNet/Computing in Cardiology Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/)。数据包含 12,000 次成人 ICU 住院记录，每次记录最多包含 42 类静态信息和时序测量。

原始患者记录和结局文件不进入 Git 仓库。运行分析前，请按以下结构准备数据：

```text
release/
  README.md
  outcomes.csv
  icu_records/
    <RecordID>.csv
```

字段、单位和缺失值约定见 [`release/README.md`](release/README.md)。请同时遵守原始数据集的许可和使用要求。

## 已有分析

- [`RESEARCH_REPORT.md`](RESEARCH_REPORT.md)：从全量 EDA、缺失与异常处理到多时间窗死亡预测训练、指标解释、局限性和后续实验方案的完整研究报告。
- [`PRESENTATION_PLAN.md`](PRESENTATION_PLAN.md)：结合课程评分要求和当前实验结果整理的汇报主题、八页页序、时间取舍与答辩问题。
- [`EDA/REPORT.md`](EDA/REPORT.md)：数据完整性、缺失情况、变量覆盖率、分布和院内死亡组间比较。
- [`EDA/CORRELATION_REPORT.md`](EDA/CORRELATION_REPORT.md)：SAPS-I、SOFA、死亡时间、住院时间和院内死亡的 Pearson/Spearman 相关性。
- `EDA/output/Distribution/`：EDA 汇总表和图像。
- `EDA/output/correlation/`：相关性矩阵、六组散点图和数值结果。
- [`Experiments/01_length_of_stay_by_mortality/`](Experiments/01_length_of_stay_by_mortality/)：第一步实验，按是否院内死亡拆分，比较 SAPS-I、SOFA 与住院时间的关系。
- [`Experiments/02_mortality_prediction_baseline/`](Experiments/02_mortality_prediction_baseline/)：使用前 6、12、24、48 小时原始记录建立院内死亡预测基线，并与静态信息和 SAPS-I/SOFA 参照模型比较。
- [`Experiments/03_mortality_data_quality/`](Experiments/03_mortality_data_quality/)：在固定死亡标签和住院记录划分下，系统比较缺失填补、异常值清洗、标签敏感性、校准和亚组稳定性，并补充训练集内调参、学习曲线、置换重要度、PDP、目标灵敏度工作点、再校准与留一 ICU 压力测试。
- [`Experiments/04_length_of_stay_regression/`](Experiments/04_length_of_stay_regression/)：使用前 6、12、24、48 小时记录预测完整住院时长，比较岭回归和梯度提升，并保留固定测试集与 bootstrap 置信区间。
- [`Experiments/05_patient_phenotype_clustering/`](Experiments/05_patient_phenotype_clustering/)：使用前 24 小时生理状态进行 PCA 与 K-means 分型，并用留出集轮廓系数、子样本 ARI、碎石/肘部图和层次聚类敏感性检查分离度与稳定性。
- [`Experiments/06_remaining_length_of_stay/`](Experiments/06_remaining_length_of_stay/)：预测 48 小时后的剩余住院时间，分别选择个体 MAE 模型和经 smearing 校正的队列总床日模型，并补充 OLS 诊断、训练集内调参、学习曲线和置换重要度。

分析结果仅用于数据研究，不构成临床判断或医疗建议。

## 运行

只想看结果的话，可以直接读上面的报告。要自己跑一遍，先按[数据说明](release/README.md)整理好 `release/` 下的 CSV 文件。下面的命令都在仓库根目录执行，建议用 Python 3.11 或更高版本。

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

接下来安装依赖，跑一次探索性分析，检查数据能否正常读入。汇总表和图会写到 `EDA/output/Distribution/`。

```bash
python -m pip install -r requirements.txt
python EDA/eda.py
```

要复现开头的床日比较，运行下面这条命令。模型训练和后续分析的完整顺序列在下方。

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

脚本会重新生成分析结果，`release/` 下的原始文件保持不变。
