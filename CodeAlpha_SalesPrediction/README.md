# Sales Prediction Using Python (CodeAlpha Data Science Internship - Task 4)

A machine-learning project that predicts sales from advertising spend, compares four
regression models, analyses the impact of each advertising platform and ships an
interactive Streamlit app.

## 1. Dataset (real data, nothing fabricated)

**Advertising dataset** (`dataset/Advertising.csv`, 200 rows) from the book
*An Introduction to Statistical Learning* (James, Witten, Hastie, Tibshirani). The copy
used here was downloaded from
<https://github.com/justmarkham/scikit-learn-videos/tree/master/data>.

| Column | Meaning |
|---|---|
| TV | Advertising budget on TV in one market (thousand USD) |
| Radio | Advertising budget on Radio in one market (thousand USD) |
| Newspaper | Advertising budget on Newspaper in one market (thousand USD) |
| Sales | Product sales in that market (thousand units) |

### Limitations of this dataset (please read)
- **No target customer segment column.** Segment performance cannot be analysed and the
  app does not offer a segment selector.
- **No separate "platform" column.** The platforms are the three spend columns
  (TV, Radio, Newspaper), so "choosing a platform" means choosing how much to spend on it.
- **No date column**, so this is a regression problem, not a time series.
- Observational data: results show association, not proven cause and effect.
- **Suggested alternative for segment analysis:** a marketing dataset (or a company's own
  campaign + CRM export) that contains columns such as `customer_segment`, `platform`,
  `spend` and `sales`. `src/preprocessing.py` already has a categorical encoder; you would
  mainly update the column names in `src/config.py`.

## 2. Project structure

```
sales_prediction/
|-- dataset/Advertising.csv
|-- models/            # trained model, metrics, insights (created by run_pipeline.py)
|-- images/            # EDA and evaluation charts (created by run_pipeline.py)
|-- src/
|   |-- config.py          paths and constants
|   |-- data_loader.py     load data + dataset description
|   |-- preprocessing.py   cleaning, encoding, feature selection, split
|   |-- eda.py             charts (Matplotlib / Seaborn)
|   |-- train.py           4 models, tuning, evaluation
|   |-- impact.py          advertising impact analysis
|   |-- insights.py        business insights built from computed numbers
|   `-- predict.py         helpers used by the app
|-- run_pipeline.py    # runs everything end to end
|-- app.py             # Streamlit app
|-- requirements.txt
`-- README.md
```

## 3. How to run (Windows)

Open **Command Prompt** or **PowerShell** in the project folder (Python 3.10+):

```bat
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py
streamlit run app.py
```

The zip already contains a trained model and charts, so `streamlit run app.py` works
immediately. Run `python run_pipeline.py` again to regenerate everything.

## 4. What each stage does (simple language)

1. **Load** - read the CSV with Pandas, drop the unnamed index column, check columns.
2. **Clean** - check missing values (none), duplicates (none), negative values (none).
   Two Newspaper outliers were flagged but kept because they are real markets.
3. **Encode** - the dataset has no text columns, so nothing is encoded (the function is
   ready for datasets that do).
4. **Feature selection** - correlation, F-test and mutual information against Sales.
   All three platforms are kept because each is a business-relevant platform; the
   analysis shows Newspaper adds almost nothing (see section 6).
5. **EDA** - 6 charts in `images/` (sales distribution, spend distributions, spend vs
   sales, correlation heatmap, sales by spend level, pairplot).
6. **Models** - Linear Regression, Decision Tree, Random Forest, Gradient Boosting.
   Each is tuned with 5-fold cross-validation on the **training** data (80%).
7. **Evaluation** - each model is scored once on the held-out **test** data (20%, 40 rows)
   with R2, MAE, MSE and RMSE. The best model is chosen by cross-validated RMSE, so the
   test set stays an honest final check.
8. **Impact analysis** - regression coefficients with bootstrap intervals, permutation
   importance, +10% scenarios, response curves, a TV x Radio interaction check and a
   budget re-allocation simulation.
9. **Insights** - plain-English sentences generated from those numbers.

## 5. Results (from `python run_pipeline.py`, random_state=42)

| Model | CV RMSE | Train R2 | Test R2 | Test MAE | Test MSE | Test RMSE |
|---|---|---|---|---|---|---|
| **Gradient Boosting** | 0.8589 | 0.9987 | 0.9833 | 0.6084 | 0.5269 | 0.7259 |
| Random Forest | 0.8877 | 0.9964 | 0.9813 | 0.6203 | 0.5909 | 0.7687 |
| Decision Tree | 1.4352 | 0.9899 | 0.9097 | 1.2198 | 2.8517 | 1.6887 |
| Linear Regression | 1.6758 | 0.8957 | 0.8994 | 1.4608 | 3.1741 | 1.7816 |

(Sales are in thousand units, so an RMSE of 0.73 means a typical error of about 730 units.)

**Reading the results**
- **Gradient Boosting** is the best model: lowest cross-validated RMSE and best on every
  test metric. Random Forest is a close second.
- Tree-based ensembles clearly beat Linear Regression. The likely reason is the
  **interaction between TV and Radio**: adding a TV x Radio term lifts a linear model's
  cross-validated R2 from 0.883 to 0.963.
- Train R2 is near 1.0 for the tree models, so they fit the training data very closely.
  The test scores remain high, but with only 200 rows (40 test rows) treat the numbers as
  approximate and not as a guarantee on new markets.

## 6. Advertising impact (from the data)

| Platform | Linear-model effect per +1k USD (95% bootstrap interval) | Permutation importance (test R2 drop) |
|---|---|---|
| TV | +0.046 (+0.042 to +0.049) | 1.399 |
| Radio | +0.189 (+0.168 to +0.209) | 0.537 |
| Newspaper | -0.001 (-0.012 to +0.012), includes zero | 0.001 |

- TV matters most for overall predictions; Radio gives the largest effect per extra dollar.
- **Newspaper shows no reliable effect** once TV and Radio are accounted for, even though
  its raw correlation with Sales is 0.23 (it is correlated with Radio at 0.35).
- Full details, scenarios and the allocation simulation are in the app and in
  `models/insights.json`. The allocation simulation is a model-based what-if, not proof.

## 7. Streamlit app

Five pages: **Predict Sales** (enter budgets, get a prediction, what-if charts),
**Model Performance**, **Data Explorer**, **Advertising Impact**, **Business Insights**.
The app warns when you enter budgets outside the range of the training data.

## 8. Technology stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Streamlit, Joblib.

## 9. Honest notes

- No data, metrics or insights were invented; all numbers come from running the code.
- Results depend on the scikit-learn version and random seed and may differ slightly.
