# 🚗 CodeAlpha_CarPricePrediction

Used car ki **selling price** predict karne wala end-to-end Machine Learning project (CodeAlpha Data Science Internship), saath mein Streamlit web app.

> **Note:** Placeholders `<...>` ko `python train_model.py` aur notebook ke **actual outputs** se bhariye. Koi number invent mat kijiye.

## Project Overview
Car ki features (brand, year, kms driven, fuel, transmission, ownership, mileage, engine, power, seats) se uski selling price predict ki jaati hai. 4 regression models train karke compare kiye gaye aur best model ko Joblib se save karke Streamlit app mein use kiya gaya.

## Problem Statement
Used car ki sahi price tay karna mushkil hota hai. Is project ka goal ek aisa model banana hai jo historical listings se seekhkar price ka estimate de.

## Objectives
- Data clean karna aur EDA se price ko affect karne wale factors samajhna
- 4 regression models compare karna (Linear Regression, Decision Tree, Random Forest, Gradient Boosting)
- MAE, MSE, RMSE aur R² se evaluate karna
- Data leakage se bachte hue poori preprocessing pipeline ke saath model save karna
- Ek web app banana jo actual trained pipeline use kare

## Dataset Description
- **Dataset:** CarDekho used cars, `Car details v3.csv` (Kaggle: "Vehicle dataset from CARDEKHO")
- **Source / License:** `<Kaggle Data Card dekhkar likhiye>`
- **Rows / columns (raw):** `<check_data.py output se>`
- **Target:** `selling_price` (INR)

| Column | Meaning |
|---|---|
| name | Car ka naam (brand + model + variant) |
| year | Manufacturing year |
| selling_price | Target (INR) |
| km_driven | Kilometers driven |
| fuel | Petrol / Diesel / CNG / LPG |
| seller_type | Individual / Dealer / Trustmark Dealer |
| transmission | Manual / Automatic |
| owner | Ownership history |
| mileage, engine, max_power | Text se numbers mein convert kiye gaye |
| seats | Seats ki sankhya |

## Technologies Used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit

## Project Structure
```
CodeAlpha_CarPricePrediction/
├── dataset/car_data.csv
├── notebooks/car_price_analysis.ipynb
├── models/car_price_model.pkl     (python train_model.py se banta hai)
├── images/visualizations/
├── car_utils.py                   shared cleaning + pipeline code
├── train_model.py
├── predict_example.py
├── app.py
├── requirements.txt
└── README.md
```

## Data Preprocessing
1. Column names/text clean, `mileage`/`engine`/`max_power` se numbers nikale
2. Duplicate rows hataye (split se pehle)
3. "Test Drive Car" owner rows hatayi
4. Invalid/missing key values wali rows hatayi
5. Extreme outliers hataye (`selling_price`, `km_driven` > Q3 + 3×IQR)
6. Features: `brand` (name se), `car_age` = reference year − year
7. Pipeline (sirf training data par fit): median/most-frequent imputation, StandardScaler, OneHotEncoder
8. Target ka log liya (skewed prices), prediction par wapas rupees mein

Cleaning report: `<train_model.py output se bharein>`

## Exploratory Data Analysis
Brand, year, km driven, fuel, transmission, ownership, mileage, engine aur max power ka price ke saath relation, correlation heatmap. Charts: `images/visualizations/`.

## Machine Learning Algorithms
| Model | Kyun |
|---|---|
| Linear Regression | Simple baseline |
| Decision Tree | Non-linear relations, interpretable |
| Random Forest | Kai trees ka average, overfitting kam |
| Gradient Boosting | Trees ko sequentially improve karta hai, aksar tabular data par strong |

Split: 80/20, `random_state=42`. Best model: test set par sabse kam RMSE.

## Model Evaluation Results
`train_model.py` ka comparison table yahan paste kijiye (test set, prices INR mein):

| Model | MAE | RMSE | R² | CV R² |
|---|---|---|---|---|
| `<...>` | | | | |

Best model: `<...>`

![Model Comparison](images/visualizations/model_comparison.png)
![Actual vs Predicted](images/visualizations/actual_vs_predicted.png)

## Screenshots
```
![App](images/visualizations/app_screenshot.png)
```
(App chalakar screenshot save kijiye.)

## How to Run
```bash
git clone https://github.com/<YOUR_USERNAME>/CodeAlpha_CarPricePrediction.git
cd CodeAlpha_CarPricePrediction
python -m venv venv
venv\Scripts\activate           # Windows
# source venv/bin/activate      # Mac/Linux
pip install -r requirements.txt
```
1. `car_data.csv` ko `dataset/` mein rakhiye
2. `python check_data.py`
3. `python train_model.py` (model + charts banata hai)
4. `streamlit run app.py`

Model load karna:
```python
import joblib
model = joblib.load("models/car_price_model.pkl")   # poori pipeline (preprocessing + model)
```

## Limitations
- Data ek platform ka hai aur prices time ke saath badalti hain
- Car ki condition, accidents, location jaise features data mein nahi hain
- `mileage` mein kmpl aur km/kg units mix ho sakte hain
- Prediction ek estimate hai, final market price nahi

## Conclusion
`<Notebook/train_model.py ke results ke hisaab se 3-4 lines>`

## Author
`<Your Name>` | CodeAlpha Data Science Intern
