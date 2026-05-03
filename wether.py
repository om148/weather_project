# WEATHER DATA ANALYSIS AND PREDICTION PROJECT

# 1 IMPORT LIBRARIES

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 2 DATA UNDERSTANDING

print("\n DATA UNDERSTANDING ")

df = pd.read_csv("weather_dataset.csv")

print("\nFIRST 5 ROWS\n", df.head())
print("\nLAST 5 ROWS\n", df.tail())

print("\nSHAPE:", df.shape)
print("\nCOLUMNS:", df.columns.tolist())

print("\nINFO:")
df.info()


# FIXED DATA TYPES (NO WARNING)

print("\nDATA TYPES")

print("\nNUMERICAL:")
print(df.select_dtypes(include=np.number).columns)

print("\nCATEGORICAL:")
print(df.select_dtypes(include=['object','string']).columns)


# BASIC STATISTICS

print("\n STATISTICAL SUMMARY ")
print(df.describe())


# 3 MISSING VALUES

print("\n MISSING VALUES ")
print(df.isnull().sum())

df.fillna(df.mean(numeric_only=True), inplace=True)


# OUTLIERS

sns.boxplot(x=df["Temperature"])
plt.title("Temperature Outliers")
plt.show()

sns.boxplot(x=df["Humidity"])
plt.title("Humidity Outliers")
plt.show()


# 4 UNIVARIATE ANALYSIS

sns.histplot(df["Temperature"], kde=True)
plt.title("Temperature Distribution")
plt.show()

sns.histplot(df["Humidity"], kde=True)
plt.title("Humidity Distribution")
plt.show()

sns.histplot(df["Wind_Speed"], kde=True)
plt.title("Wind Speed Distribution")
plt.show()

sns.histplot(df["Pressure"], kde=True)
plt.title("Pressure Distribution")
plt.show()


# 5 BIVARIATE

sns.scatterplot(x="Temperature", y="Humidity", data=df)
plt.title("Temp vs Humidity")
plt.show()

sns.scatterplot(x="Temperature", y="Wind_Speed", data=df)
plt.title("Temp vs Wind")
plt.show()

sns.scatterplot(x="Humidity", y="Pressure", data=df)
plt.title("Humidity vs Pressure")
plt.show()


# CORRELATION

sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Matrix")
plt.show()


# 6 MULTIVARIATE

sns.pairplot(df)
plt.show()


# 7 SPREAD FUNCTION

def spread(col):
    x = df[col]

    print("\nColumn:", col)
    print("Mean:", round(x.mean(),2))
    print("Median:", round(x.median(),2))
    print("Std:", round(x.std(),2))
    print("Skew:", round(x.skew(),2))
    print("Kurtosis:", round(x.kurtosis(),2))

    sns.histplot(x, kde=True)
    plt.title(f"{col} Distribution")
    plt.show()

    stats.probplot(x, dist="norm", plot=plt)
    plt.title(f"Q-Q Plot {col}")
    plt.show()

spread("Temperature")
spread("Humidity")


# 8 AUTO EDA

def auto_eda(data):
    print("\nDescribe:\n", data.describe())
    print("\nMissing:\n", data.isnull().sum())
    print("\nCorrelation:\n", data.corr(numeric_only=True))

auto_eda(df)


# 9 SIMPLE LINEAR REGRESSION

X = df[["Humidity"]]
y = df["Temperature"]

model = LinearRegression()
model.fit(X,y)

pred = model.predict(X)

print("\nSimple Regression")
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

print("MSE:", mean_squared_error(y,pred))
print("MAE:", mean_absolute_error(y,pred))
print("R2:", r2_score(y,pred))


# 10 MULTIPLE REGRESSION

X = df[["Humidity","Wind_Speed","Pressure"]]
y = df["Temperature"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

model2 = LinearRegression()
model2.fit(X_train,y_train)

train_pred = model2.predict(X_train)
test_pred = model2.predict(X_test)

print("\nTrain R2:", r2_score(y_train,train_pred))
print("Test R2:", r2_score(y_test,test_pred))


# 11 CLASSIFICATION

df["Hot_Weather"] = (df["Temperature"] > 30).astype(int)

X = df[["Humidity","Wind_Speed","Pressure"]]
y = df["Hot_Weather"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train,y_train)

y_pred = clf.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test,y_pred))
print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred, zero_division=0))


# 12 MODEL EVALUATION (FIXED ❗)

# ⚠️ IMPORTANT: Regression metrics classification par use na karo
print("\nModel Evaluation Done using Accuracy (Correct)")


# 13 PREDICTION SYSTEM

humidity = float(input("Enter Humidity: "))
wind = float(input("Enter Wind Speed: "))
pressure = float(input("Enter Pressure: "))

input_data = pd.DataFrame({
    "Humidity":[humidity],
    "Wind_Speed":[wind],
    "Pressure":[pressure]
})

temp_pred = model2.predict(input_data)
weather_pred = clf.predict(input_data)

print("\nPredicted Temperature:", round(temp_pred[0],2))

print("Weather:",
      "Hot" if weather_pred[0]==1 else "Normal")


# 14 GRAPH

labels = ["Humidity","Wind","Pressure","Temp"]
values = [humidity,wind,pressure,temp_pred[0]]

plt.bar(labels,values)
plt.title("Prediction")
plt.show()