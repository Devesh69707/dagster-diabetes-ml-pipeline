from dagster import op, job
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression


@op
def load_data():
    data = load_diabetes(as_frame=True)
    return data.frame


@op
def eda(df):
    sns.histplot(df["target"], bins=30)
    plt.title("Diabetes Progression Distribution")
    plt.savefig("eda_plot.png")
    plt.close()
    return df


@op
def split_data(df):
    X = df.drop("target", axis=1)
    y = df["target"]
    return train_test_split(X, y, test_size=0.3, random_state=42)


@op
def decision_tree(data):
    X_train, X_test, y_train, y_test = data
    model = DecisionTreeRegressor()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print("Decision Tree RMSE:", mean_squared_error(y_test, preds) ** 0.5)


@op
def random_forest(data):
    X_train, X_test, y_train, y_test = data
    model = RandomForestRegressor()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print("Random Forest RMSE:", mean_squared_error(y_test, preds) ** 0.5)


@op
def gradient_boosting(data):
    X_train, X_test, y_train, y_test = data
    model = GradientBoostingRegressor()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print("Gradient Boosting RMSE:", mean_squared_error(y_test, preds) ** 0.5)


@op
def linear_regression(data):
    X_train, X_test, y_train, y_test = data
    model = LinearRegression()
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print("Linear Regression RMSE:", mean_squared_error(y_test, preds) ** 0.5)


@job
def diabetes_ml_pipeline():
    df = load_data()
    df = eda(df)
    split = split_data(df)
    decision_tree(split)
    random_forest(split)
    gradient_boosting(split)
    linear_regression(split)
