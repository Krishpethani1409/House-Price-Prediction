# House Price Prediction System

A Streamlit web app that estimates house prices (in lakhs) using Linear Regression.

## Features
- Inputs: location, area (sq ft), bedrooms, bathrooms, age
- Predicts the price with one button
- Shows R² score, mean absolute error and an area vs price chart

## Files
| File | Purpose |
|---|---|
| `app.py` | Application and model |
| `house_data.csv` | Sample dataset (1,000 rows) |
| `requirements.txt` | Python libraries |
| `Project_Report.pdf` | Overview and screenshots |

## How to Run
```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Note
The dataset is generated sample data, not real market prices.
