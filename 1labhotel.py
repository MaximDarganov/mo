import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["total_guests"] = df["adults"].fillna(0) + df["children"].fillna(0) + df["babies"].fillna(0)
    drop_cols = [c for c in ["reservation_status", "reservation_status_date"] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in X.columns if X[c].dtype == "object"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    preprocess = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )
    return preprocess


def train_and_evaluate(X: pd.DataFrame, y: pd.Series, preprocess: ColumnTransformer):
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1, max_depth=None),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
    }
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    results = {}
    preds = {}
    for name, model in models.items():
        pipe = Pipeline([("prep", preprocess), ("model", model)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred, squared=False)
        r2 = r2_score(y_test, y_pred)
        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "model": pipe}
        preds[name] = y_pred
    return X_train, X_test, y_train, y_test, results, preds


def plot_relationships(df: pd.DataFrame):
    plt.figure(figsize=(9, 4.5))
    sns.scatterplot(data=df.sample(min(len(df), 5000), random_state=42), x="lead_time", y="total_guests", alpha=0.4)
    plt.title("Lead time vs total guests")
    plt.tight_layout()
    plt.show()
    if "hotel" in df.columns:
        plt.figure(figsize=(7, 4))
        sns.boxplot(data=df, x="hotel", y="total_guests")
        plt.title("Total guests by hotel type")
        plt.tight_layout()
        plt.show()
    if "arrival_date_month" in df.columns:
        order = list(pd.Categorical(df["arrival_date_month"], ordered=True).categories) if pd.api.types.is_categorical_dtype(df["arrival_date_month"]) else None
        plt.figure(figsize=(10, 4))
        sns.barplot(data=df, x="arrival_date_month", y="total_guests", order=order, estimator=np.mean)
        plt.title("Avg total guests by month")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    num_cols = df.select_dtypes(exclude="object").columns
    corr = df[num_cols].corr()
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=False, cmap="coolwarm", square=False)
    plt.title("Correlation matrix")
    plt.tight_layout()
    plt.show()


def plot_predictions(y_test: pd.Series, y_pred: np.ndarray, label: str):
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.5)
    min_val, max_val = y_test.min(), y_test.max()
    plt.plot([min_val, max_val], [min_val, max_val], color="red")
    plt.xlabel("Actual total_guests")
    plt.ylabel("Predicted total_guests")
    plt.title(f"Predicted vs Actual ({label})")
    plt.tight_layout()
    plt.show()


def report_coefficients(pipe: Pipeline, preprocess: ColumnTransformer, num_cols):
    ohe = preprocess.named_transformers_["cat"]
    cat_features = ohe.get_feature_names_out(preprocess.transformers_[0][2])
    feature_names = np.concatenate([cat_features, num_cols])
    coefs = pd.Series(pipe.named_steps["model"].coef_, index=feature_names).sort_values(key=np.abs, ascending=False)
    print("Top positive/negative factors (LinearRegression):")
    print(coefs.head(20))


def main():
    df = load_data("Hotel bookings.csv")
    target = "total_guests"
    X = df.drop(columns=[target])
    y = df[target]
    preprocess = build_preprocessor(X)
    X_train, X_test, y_train, y_test, results, preds = train_and_evaluate(X, y, preprocess)
    metrics_df = pd.DataFrame({k: {"MAE": v["MAE"], "RMSE": v["RMSE"], "R2": v["R2"]} for k, v in results.items()}).T
    print("Metrics:")
    print(metrics_df)
    best_name = metrics_df["R2"].idxmax()
    best_model = results[best_name]["model"]
    y_best = preds[best_name]
    plot_relationships(df)
    plot_predictions(y_test, y_best, best_name)
    if "LinearRegression" in results:
        lin_pipe = results["LinearRegression"]["model"]
        num_cols = [c for c in X.columns if X[c].dtype != "object"]
        report_coefficients(lin_pipe, preprocess, num_cols)


if __name__ == "__main__":
    main()

