"""

 STUDENT PERFORMANCE PREDICTION SYSTEM
 A Machine Learning project using Python (scikit-learn)


"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 0. SETTINGS

DATA_PATH = "StudentsPerformance.csv"
RANDOM_STATE = 42
TARGET_COLUMN = "math score"     # change to "reading score" or "writing score" if you like

sns.set_theme(style="whitegrid")


# 1. LOAD DATA

def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'.\n"
            "Download 'StudentsPerformance.csv' from Kaggle "
            "(https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) "
            "and place it in this folder."
        )
    df = pd.read_csv(path)
    print("Data loaded successfully. Shape:", df.shape)
    return df


# 2. EXPLORATORY DATA ANALYSIS (EDA)

def explore_data(df):
    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Info ---")
    print(df.info())

    print("\n--- Missing values ---")
    print(df.isnull().sum())

    print("\n--- Statistical summary ---")
    print(df.describe())

    # Score distributions
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, col in zip(axes, ["math score", "reading score", "writing score"]):
        sns.histplot(df[col], kde=True, ax=ax, color="steelblue")
        ax.set_title(f"Distribution of {col}")
    plt.tight_layout()
    plt.savefig("score_distributions.png")
    plt.close()

    # Effect of test preparation course on math score
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="test preparation course", y="math score")
    plt.title("Math Score vs Test Preparation Course")
    plt.tight_layout()
    plt.savefig("prep_course_vs_math.png")
    plt.close()

    # Correlation heatmap (numeric columns only)
    plt.figure(figsize=(5, 4))
    sns.heatmap(df[["math score", "reading score", "writing score"]].corr(),
                annot=True, cmap="coolwarm")
    plt.title("Correlation between scores")
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png")
    plt.close()

    print("\nEDA plots saved: score_distributions.png, "
          "prep_course_vs_math.png, correlation_heatmap.png")


# 3. PREPROCESSING

def preprocess_data(df, target_column=TARGET_COLUMN):
    df = df.copy()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()

    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, encoders, X.columns.tolist()


# 4. TRAIN & COMPARE MULTIPLE MODELS

def train_models(X_train, y_train):
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
        "Support Vector Regressor": SVR(kernel="rbf"),
    }

    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model
        print(f"Trained: {name}")

    return trained



# 5. EVALUATE MODELS

def evaluate_models(trained_models, X_test, y_test):
    results = []
    for name, model in trained_models.items():
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)
        results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2 Score": r2})

    results_df = pd.DataFrame(results).sort_values(by="R2 Score", ascending=False)
    print("\n--- Model Comparison ---")
    print(results_df.to_string(index=False))
    results_df.to_csv("model_comparison_results.csv", index=False)

    # Bar chart comparing R2 scores
    plt.figure(figsize=(7, 4))
    sns.barplot(data=results_df, x="Model", y="R2 Score", color="seagreen")
    plt.xticks(rotation=20)
    plt.title("Model Comparison - R2 Score (higher is better)")
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    plt.close()

    best_model_name = results_df.iloc[0]["Model"]
    print(f"\nBest performing model: {best_model_name}")
    return best_model_name, results_df



# 6. MAIN PIPELINE

def main():
    df = load_data()
    explore_data(df)

    X_train, X_test, y_train, y_test, scaler, encoders, feature_names = preprocess_data(df)

    trained_models = train_models(X_train, y_train)
    best_model_name, results_df = evaluate_models(trained_models, X_test, y_test)

    best_model = trained_models[best_model_name]

    # Feature importance (only for tree-based models)
    if best_model_name in ["Decision Tree", "Random Forest"]:
        importances = pd.Series(best_model.feature_importances_, index=feature_names)
        importances = importances.sort_values(ascending=False)
        plt.figure(figsize=(7, 4))
        sns.barplot(x=importances.values, y=importances.index, color="steelblue")
        plt.title(f"Feature Importance - {best_model_name}")
        plt.tight_layout()
        plt.savefig("feature_importance.png")
        plt.close()
        print("\nFeature importance saved: feature_importance.png")

    # Save the best model + preprocessing objects for reuse
    joblib.dump(best_model, "best_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(encoders, "encoders.pkl")
    print("\nSaved: best_model.pkl, scaler.pkl, encoders.pkl")

    print("\n✅ Project pipeline completed successfully.")


if __name__ == "__main__":
    main()
