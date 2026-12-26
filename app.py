import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Page setup
st.set_page_config(page_title="House Price Prediction", page_icon="🏠", layout="centered")
st.title("House Price Prediction")
st.info("Note: This app uses sample data (house_data.csv) for demonstration purposes.")


@st.cache_data
def load_data():
    # Load dataset from CSV
    return pd.read_csv("house_data.csv")


@st.cache_resource
def train_model(df):
    # Separate features and target
    X = df[["location", "area_sqft", "bedrooms", "bathrooms", "age_years"]]
    y = df["price_lakhs"]

    # 80/20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # One-hot encode location and pass numeric columns through
    preprocessor = ColumnTransformer(
        transformers=[("loc", OneHotEncoder(handle_unknown="ignore"), ["location"])],
        remainder="passthrough",
    )

    # Build and train Linear Regression pipeline
    model = Pipeline(
        steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())]
    )
    model.fit(X_train, y_train)

    # Evaluate on test data
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    return model, r2, mae


df = load_data()
model, r2, mae = train_model(df)

# Show model performance metrics
st.subheader("Model Performance (Test Set)")
col1, col2 = st.columns(2)
col1.metric("R² Score", f"{r2:.4f}")
col2.metric("Mean Absolute Error", f"₹{mae:.2f} Lakhs")

# Input form for all five features
st.subheader("Predict House Price")
locations = sorted(df["location"].unique())

with st.form("prediction_form"):
    location = st.selectbox("Location", locations)
    area_sqft = st.number_input(
        "Area (sq ft)",
        min_value=int(df["area_sqft"].min()),
        max_value=int(df["area_sqft"].max()),
        value=int(df["area_sqft"].median()),
    )
    bedrooms = st.number_input(
        "Bedrooms",
        min_value=int(df["bedrooms"].min()),
        max_value=int(df["bedrooms"].max()),
        value=int(df["bedrooms"].median()),
    )
    bathrooms = st.number_input(
        "Bathrooms",
        min_value=int(df["bathrooms"].min()),
        max_value=int(df["bathrooms"].max()),
        value=int(df["bathrooms"].median()),
    )
    age_years = st.number_input(
        "Age (years)",
        min_value=int(df["age_years"].min()),
        max_value=int(df["age_years"].max()),
        value=int(df["age_years"].median()),
    )
    submitted = st.form_submit_button("Predict Price")

if submitted:
    # Create single-row DataFrame and predict
    input_df = pd.DataFrame(
        [
            {
                "location": location,
                "area_sqft": area_sqft,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "age_years": age_years,
            }
        ]
    )
    prediction = model.predict(input_df)[0]
    st.success(f"Estimated Price: ₹{prediction:.2f} Lakhs")

# Area vs Price chart
st.subheader("Area vs Price")
st.scatter_chart(df, x="area_sqft", y="price_lakhs")
