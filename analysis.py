import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

df = pd.read_csv("train.csv")

print("Shape:", df.shape)
print(df.dtypes)
print(df.isnull().sum())

# ---- Fill missing values (simple, transparent imputation) ----
df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])
df["Married"] = df["Married"].fillna(df["Married"].mode()[0])
df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0])
df["Self_Employed"] = df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])
df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())
df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mode()[0])
df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])

# ---- Descriptive statistics for scale (numeric) variables ----
numeric_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
desc = df[numeric_cols].describe().T
desc["skew"] = df[numeric_cols].skew()
print("\nDescriptive statistics:\n", desc)
desc.to_csv("descriptive_stats.csv")

# ---- Frequency distribution for categorical variables ----
categorical_cols = ["Gender", "Married", "Dependents", "Education", "Self_Employed",
                     "Credit_History", "Property_Area", "Loan_Status"]
for col in categorical_cols:
    freq = df[col].value_counts()
    pct = df[col].value_counts(normalize=True).round(3) * 100
    print(f"\n{col} frequency:\n", pd.concat([freq, pct], axis=1, keys=["Count", "Percent"]))

# ---- Charts ----
plt.figure(figsize=(6, 4))
df["ApplicantIncome"].plot(kind="hist", bins=30)
plt.title("Distribution of Applicant Income")
plt.xlabel("Applicant Income")
plt.tight_layout()
plt.savefig("chart_income_hist.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
df.boxplot(column="LoanAmount", by="Loan_Status")
plt.title("Loan Amount by Loan Status")
plt.suptitle("")
plt.xlabel("Loan Status")
plt.ylabel("Loan Amount (thousands)")
plt.tight_layout()
plt.savefig("chart_loanamount_box.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
df["Loan_Status"].value_counts().plot(kind="bar")
plt.title("Loan Status Frequency")
plt.xlabel("Loan Status")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("chart_loanstatus_bar.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
pd.crosstab(df["Property_Area"], df["Loan_Status"]).plot(kind="bar", stacked=True)
plt.title("Loan Status by Property Area")
plt.xlabel("Property Area")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("chart_property_loanstatus.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 4))
pd.crosstab(df["Credit_History"], df["Loan_Status"]).plot(kind="bar", stacked=True)
plt.title("Loan Status by Credit History")
plt.xlabel("Credit History (1 = meets guidelines)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("chart_credit_loanstatus.png", dpi=150)
plt.close()

plt.figure(figsize=(6, 5))
corr = df[numeric_cols + ["Credit_History"]].corr()
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
plt.yticks(range(len(corr.columns)), corr.columns)
plt.colorbar()
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("chart_correlation_heatmap.png", dpi=150)
plt.close()

# ---- ML Model: Logistic Regression to predict Loan_Status ----
model_df = df.copy()
le = LabelEncoder()
for col in ["Gender", "Married", "Dependents", "Education", "Self_Employed",
            "Property_Area", "Loan_Status"]:
    model_df[col] = le.fit_transform(model_df[col])

features = ["Gender", "Married", "Dependents", "Education", "Self_Employed",
            "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
            "Loan_Amount_Term", "Credit_History", "Property_Area"]
X = model_df[features]
y = model_df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train_scaled, y_train)
y_pred = logreg.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("\nAccuracy:", acc)
print("Confusion matrix:\n", cm)
print(report)

coef_table = pd.DataFrame({"Feature": features, "Coefficient": logreg.coef_[0]})
coef_table = coef_table.sort_values("Coefficient", ascending=False)
print("\nLogistic Regression coefficients:\n", coef_table)
coef_table.to_csv("model_coefficients.csv", index=False)

plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.xticks([0, 1], ["N", "Y"])
plt.yticks([0, 1], ["N", "Y"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix (Accuracy = {acc:.2f})")
plt.tight_layout()
plt.savefig("chart_confusion_matrix.png", dpi=150)
plt.close()

# Save cleaned dataset for Excel submission
df.to_csv("loan_data_cleaned.csv", index=False)
print("\nDone.")
