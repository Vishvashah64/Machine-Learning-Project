import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

st.set_page_config(page_title="Retail Sales Forecasting", layout="wide")
st.title("Seasonal Retail Sales Forecasting")
st.write("Upload monthly retail sales data to analyse trends and forecast future demand.")

uploaded_file = st.file_uploader("Upload retail sales CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file, sep=None, engine="python")
        df.columns = df.columns.str.strip().str.upper()
        required = {"YEAR", "MONTH", "RETAIL SALES"}
        if not required.issubset(df.columns):
            st.error("CSV must contain YEAR, MONTH and RETAIL SALES columns.")
            st.stop()

        df["YEAR"] = pd.to_numeric(df["YEAR"], errors="coerce")
        df["MONTH"] = pd.to_numeric(df["MONTH"], errors="coerce")
        df["RETAIL SALES"] = pd.to_numeric(df["RETAIL SALES"], errors="coerce")
        df = df.dropna(subset=["YEAR", "MONTH", "RETAIL SALES"])
        df = df[df["MONTH"].between(1, 12)]

        if df.empty:
            st.error("No valid sales records found.")
            st.stop()

        df["DATE"] = pd.to_datetime(
            dict(year=df["YEAR"].astype(int), month=df["MONTH"].astype(int), day=1)
        )
        monthly = (df.groupby("DATE")["RETAIL SALES"].sum()
                     .sort_index().asfreq("MS").fillna(0))

        c1, c2, c3 = st.columns(3)
        c1.metric("Records", f"{len(df):,}")
        c2.metric("Total Retail Sales", f"{df['RETAIL SALES'].sum():,.2f}")
        c3.metric("Months Available", len(monthly))

        st.subheader("Monthly Retail Sales Trend")
        st.line_chart(monthly)

        if "ITEM TYPE" in df.columns:
            st.subheader("Sales by Product Category")
            category = df.groupby("ITEM TYPE")["RETAIL SALES"].sum().sort_values(ascending=False)
            st.bar_chart(category)

        st.subheader("Seasonal Analysis")
        seasonal = monthly.groupby(monthly.index.month).mean()
        seasonal.index = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][:len(seasonal)]
        st.bar_chart(seasonal)

        st.subheader("Forecasting Models")
        horizon = st.slider("Forecast months", 1, 12, 6)

        data = pd.DataFrame({"sales": monthly})
        for lag in [1, 2, 3, 6, 12]:
            data[f"lag_{lag}"] = data["sales"].shift(lag)
        data["rolling_3"] = data["sales"].shift(1).rolling(3).mean()
        data["rolling_6"] = data["sales"].shift(1).rolling(6).mean()
        data["month"] = data.index.month
        data = data.dropna()

        if len(data) < 18:
            st.warning("At least 18 usable monthly records are recommended. Add more history for reliable yearly seasonality.")
            st.stop()

        X = data.drop(columns="sales")
        y = data["sales"]
        split = int(len(data) * 0.8)
        if split < 12 or len(data) - split < 2:
            st.warning("Not enough records for a reliable train/test split.")
            st.stop()

        X_train, X_test = X.iloc[:split], X.iloc[split:]
        y_train, y_test = y.iloc[:split], y.iloc[split:]

        models = {
            "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(random_state=42)
        }
        predictions = {}
        fitted_models = {}

        for name, model in models.items():
            model.fit(X_train, y_train)
            fitted_models[name] = model
            predictions[name] = model.predict(X_test)

        try:
            sarima = SARIMAX(
                y_train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12),
                enforce_stationarity=False, enforce_invertibility=False
            ).fit(disp=False)
            predictions["SARIMA"] = sarima.forecast(steps=len(y_test)).values
        except Exception as e:
            st.warning(f"SARIMA could not be trained: {e}")
            sarima = None

        try:
            from prophet import Prophet
            prophet_train = pd.DataFrame({"ds": y_train.index, "y": y_train.values})
            prophet_model = Prophet(
                yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False
            )
            prophet_model.fit(prophet_train)
            predictions["Prophet"] = prophet_model.predict(
                pd.DataFrame({"ds": y_test.index})
            )["yhat"].values
        except ImportError:
            prophet_model = None
            st.info("Prophet is optional. Install it with: pip install prophet")
        except Exception as e:
            prophet_model = None
            st.warning(f"Prophet could not be trained: {e}")

        scores = []
        for name, pred in predictions.items():
            scores.append({
                "Model": name,
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, pred))
            })

        scores = pd.DataFrame(scores).sort_values("RMSE").reset_index(drop=True)
        st.subheader("Model Evaluation")
        st.dataframe(scores, use_container_width=True)
        best_name = scores.iloc[0]["Model"]
        st.success(f"Best model based on RMSE: {best_name}")

        comparison = pd.DataFrame(
            {"Actual": y_test, "Predicted": predictions[best_name]},
            index=y_test.index
        )
        st.subheader("Actual vs Predicted Sales")
        st.line_chart(comparison)

        st.subheader(f"Next {horizon} Months Forecast")
        future_dates = pd.date_range(
            monthly.index[-1] + pd.offsets.MonthBegin(1),
            periods=horizon, freq="MS"
        )

        if best_name == "SARIMA" and sarima is not None:
            future_values = sarima.forecast(steps=horizon).values
        elif best_name == "Prophet" and prophet_model is not None:
            future_values = prophet_model.predict(
                pd.DataFrame({"ds": future_dates})
            )["yhat"].values
        else:
            model = fitted_models[best_name]
            history = list(monthly.values)
            future_values = []
            for date in future_dates:
                row = {
                    "lag_1": history[-1],
                    "lag_2": history[-2],
                    "lag_3": history[-3],
                    "lag_6": history[-6],
                    "lag_12": history[-12],
                    "rolling_3": np.mean(history[-3:]),
                    "rolling_6": np.mean(history[-6:]),
                    "month": date.month
                }
                value = model.predict(pd.DataFrame([row], columns=X.columns))[0]
                future_values.append(value)
                history.append(value)

        forecast = pd.DataFrame({
            "DATE": future_dates,
            "FORECAST RETAIL SALES": future_values
        })
        st.dataframe(forecast, use_container_width=True)
        st.line_chart(forecast.set_index("DATE")["FORECAST RETAIL SALES"])

        st.download_button(
            "Download Forecast CSV",
            forecast.to_csv(index=False).encode("utf-8"),
            file_name="retail_sales_forecast.csv",
            mime="text/csv"
        )

    except Exception as e:
        st.error(f"Could not process this file: {e}")
else:
    st.info("Upload your retail sales CSV to start.")
