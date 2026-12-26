"""Task 02: Data Cleaning and EDA (SYNTHETIC, Titanic-inspired data)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE = Path(__file__).resolve().parent
DATA = BASE / "dataset" / "passengers.csv"
OUT = BASE / "outputs"


def generate_data(rows=600, duplicates=20):
    """Create synthetic passengers with missing values and duplicates."""
    rng = np.random.default_rng(42)
    gender = rng.choice(["male", "female"], rows, p=[0.62, 0.38])
    ticket = rng.choice([1, 2, 3], rows, p=[0.24, 0.22, 0.54])
    age = rng.normal(30, 13, rows).clip(1, 80).round()
    base_fare = pd.Series(ticket).map({1: 80, 2: 25, 3: 10}).to_numpy()
    fare = (base_fare * rng.uniform(0.7, 1.5, rows)).round(2)
    embarked = rng.choice(["S", "C", "Q"], rows, p=[0.7, 0.2, 0.1])

    # Survival chance is deliberately higher for women, children and 1st class
    chance = 0.20 + 0.45 * (gender == "female") + 0.20 * (ticket == 1) \
        + 0.08 * (ticket == 2) + 0.15 * (age < 12)
    survived = (rng.random(rows) < chance).astype(int)

    df = pd.DataFrame({"Passenger_ID": range(1, rows + 1), "Age": age,
                       "Gender": gender, "Ticket_Class": ticket, "Fare": fare,
                       "Embarked": embarked, "Survived": survived})

    # Add missing values on purpose
    for column, count in [("Age", 60), ("Fare", 12), ("Embarked", 8)]:
        df.loc[rng.choice(rows, count, replace=False), column] = np.nan

    # Add exact copies of some rows
    copies = df.sample(duplicates, random_state=1)
    pd.concat([df, copies], ignore_index=True).to_csv(DATA, index=False)


def load_data():
    DATA.parent.mkdir(exist_ok=True)
    if not DATA.exists():
        generate_data()
    df = pd.read_csv(DATA)
    needed = {"Passenger_ID", "Age", "Gender", "Ticket_Class", "Fare", "Embarked", "Survived"}
    if needed - set(df.columns):
        raise ValueError(f"Dataset is missing columns: {needed - set(df.columns)}")
    return df


def clean_data(df):
    print("Missing values before cleaning:\n", df.isna().sum().to_string(), sep="")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    df = df.drop_duplicates().copy()

    # Median is less affected by extreme values than the mean
    df["Age"] = df["Age"].fillna(df.groupby("Ticket_Class")["Age"].transform("median"))
    df["Fare"] = df["Fare"].fillna(df.groupby("Ticket_Class")["Fare"].transform("median"))
    # For categories, use the most common value
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    print(f"\nRows after cleaning: {len(df)}, missing values left: {df.isna().sum().sum()}")
    df.to_csv(OUT / "cleaned_passengers.csv", index=False)
    return df


def analyze(df):
    df.describe().round(2).to_csv(OUT / "descriptive_statistics.csv")
    df["Age_Group"] = pd.cut(df["Age"], bins=[0, 12, 18, 40, 60, 100],
                             labels=["0-12", "13-18", "19-40", "41-60", "61+"])
    for column in ["Gender", "Ticket_Class", "Age_Group"]:
        table = df.groupby(column, observed=True)["Survived"].agg(["count", "mean"]).round(3)
        table.columns = ["Passengers", "Survival_Rate"]
        print(f"\nSurvival by {column}:\n{table.to_string()}")
        table.to_csv(OUT / f"survival_by_{column.lower()}.csv")

        plt.figure(figsize=(7, 5))
        sns.barplot(x=table.index.astype(str), y=table["Survival_Rate"])
        plt.ylim(0, 1)
        finish_chart(f"survival_by_{column.lower()}.png", f"Survival Rate by {column}")


def finish_chart(filename, title):
    plt.title(f"{title} (synthetic data)")
    plt.tight_layout()
    plt.savefig(OUT / filename, dpi=150)
    plt.close()


def more_charts(df):
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Age", hue="Survived", bins=20, multiple="stack")
    finish_chart("age_by_survival.png", "Age and Survival")

    # Correlation needs numbers, so turn Gender into 0/1. ID is not a real feature.
    numeric = df.assign(Is_Female=(df["Gender"] == "female").astype(int))
    numeric = numeric[["Age", "Ticket_Class", "Fare", "Is_Female", "Survived"]]
    plt.figure(figsize=(7, 6))
    sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", vmin=-1, vmax=1)
    finish_chart("correlation_heatmap.png", "Correlation Heatmap")


def main():
    try:
        OUT.mkdir(exist_ok=True)
        sns.set_theme(style="whitegrid")
        df = clean_data(load_data())
        more_charts(df)
        analyze(df)
        print(f"\nDone. Results saved in {OUT}")
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()
