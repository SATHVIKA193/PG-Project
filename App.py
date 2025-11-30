# ---------------------------------------------
# Customer Churn Prediction System - Streamlit App
# ---------------------------------------------

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Fix backend errors
matplotlib.use("Agg")

# --------------------------------------------------------
# Streamlit Page Configuration
# --------------------------------------------------------
st.set_page_config(page_title="Churn Prediction System", layout="wide")

# --------------------------------------------------------
# Load Dataset
# --------------------------------------------------------
@st.cache_data
def load_data(path):
    df = pd.read_csv(path)

    # Feature Engineering
    df['Avg_Transaction_Value'] = np.where(df['Tenure'] > 0, df['Balance'] / df['Tenure'], 0)
    df['Activity_Freq_Index'] = np.where(df['Tenure'] > 0, df['NumOfProducts'] / df['Tenure'], 0)
    df['Credit_Util_Rate'] = np.where(df['CreditScore'] > 0, df['Balance'] / (df['CreditScore'] * 100), 0)
    df['Loyalty_Score'] = (
        df['Satisfaction Score'] * 0.4
        + df['Point Earned'] * 0.3
        + df['IsActiveMember'] * 0.3
    )
    df['Time_Since_Last_Complain'] = 12 - df['Complain'] * df['Tenure']

    return df

file_path = "./Customer-Churn-Records.csv"
df = load_data(file_path)

# --------------------------------------------------------
# Encode Categorical Columns
# --------------------------------------------------------
categorical_cols = ['Geography', 'Gender', 'Card Type']
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# --------------------------------------------------------
# Prepare Features & Target
# --------------------------------------------------------
ignore_cols = ['RowNumber', 'CustomerId', 'Surname', 'Exited']
X = df.drop(columns=ignore_cols)
y = df['Exited']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardization
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --------------------------------------------------------
# Machine Learning Models
# --------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(),
    "Support Vector Machine": SVC(probability=True),
    "Random Forest": RandomForestClassifier(),
    "XGBoost": XGBClassifier(eval_metric="mlogloss"),
}

for model in models.values():
    model.fit(X_train, y_train)

# --------------------------------------------------------
# Streamlit UI
# --------------------------------------------------------
st.title("🔮 Customer Churn Prediction System")
st.markdown("### Enhanced version with impactful features improving prediction accuracy.")

# Sidebar Input
st.sidebar.header("📊 Customer Inputs")
user_input = {}

for feature in X.columns:
    if feature == "Tenure":
        user_input[feature] = st.sidebar.selectbox(feature, list(range(1, 11)))

    elif feature in ["HasCrCard", "IsActiveMember"]:
        user_input[feature] = st.sidebar.selectbox(feature, [0, 1])

    elif feature in categorical_cols:
        choice = st.sidebar.selectbox(feature, label_encoders[feature].classes_)
        user_input[feature] = label_encoders[feature].transform([choice])[0]

    else:
        user_input[feature] = st.sidebar.number_input(
            feature, value=float(df[feature].median())
        )


# --------------------------------------------------------
# Prediction Function
# --------------------------------------------------------
def predict_churn(user_row):
    user_df = pd.DataFrame([user_row])
    scaled = scaler.transform(user_df)

    predictions = {}
    for name, model in models.items():
        pred = model.predict(scaled)[0]
        prob = model.predict_proba(scaled)[0, 1]
        predictions[name] = (pred, prob)

    return predictions


# --------------------------------------------------------
# Show Predictions
# --------------------------------------------------------
if st.sidebar.button("Predict"):
    results = predict_churn(user_input)

    st.subheader("📊 Prediction Results")
    for model, (res, prob) in results.items():

        st.markdown(f"### 🧠 {model}")

        if res == 1:
            st.markdown(
                f"""
                <div style='background:#ffe6e6;padding:12px;border-left:6px solid red;'>
                <b style='color:red;'>Risk Alert:</b> Customer is <b>likely to churn</b>.<br>
                <b>Probability:</b> {prob*100:.2f}%
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div style='background:#e6f7ff;padding:12px;border-left:6px solid blue;'>
                <b style='color:green;'>Good News:</b> Customer will <b>likely stay</b>.<br>
                <b>Probability:</b> {prob*100:.2f}%
                </div>
                """,
                unsafe_allow_html=True,
            )

# --------------------------------------------------------
# Static Visualizations
# --------------------------------------------------------
st.subheader("📊 Data Visualizations")

# Pie chart
fig, ax = plt.subplots()
df["Exited"].value_counts().plot.pie(
    autopct="%1.1f%%", colors=["green", "red"], ax=ax
)
ax.set_ylabel("")
st.pyplot(fig)

# Heatmap
st.subheader("📌 Correlation Heatmap")
corr = df.corr()
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
st.pyplot(fig)

# --------------------------------------------------------
# Recommendations
# --------------------------------------------------------
st.subheader("💡 Recommendations")
st.markdown("""
1. Focus on customers with **high balance and multiple products**.
2. Improve engagement to increase **loyalty score**.
3. Resolve complaints quickly to reduce churn probability.
4. Promote responsible **credit utilization**.
""")
