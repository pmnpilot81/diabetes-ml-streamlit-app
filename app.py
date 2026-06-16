import streamlit as st
import pandas as pd
import joblib

from sklearn.datasets import load_diabetes

model = joblib.load("model.pkl")

data = load_diabetes()
X = pd.DataFrame(data.data, columns=data.feature_names)

st.title("🧠 Diabetes Progression ML System (Capstone Project)")
st.write("Interactive ML system for disease progression estimation")

# Inputs
user_input = []

st.subheader("Patient Features")

for col in X.columns:
    val = st.slider(
        col,
        float(X[col].min()),
        float(X[col].max()),
        float(X[col].mean())
    )
    user_input.append(val)

# Predict
if st.button("Run Prediction"):

    prediction = model.predict([user_input])[0]

    st.subheader("Prediction Result")
    st.success(f"Progression Score: {prediction:.2f}")

    # Risk classification
    if prediction < 100:
        st.success("Risk Level: Low 🟢")
    elif prediction < 200:
        st.warning("Risk Level: Medium 🟡")
    else:
        st.error("Risk Level: High 🔴")

    st.info("Output is a regression-based clinical progression estimate.")

    # Feature importance (very important)
    importances = model.feature_importances_

    df_imp = pd.DataFrame({
        "Feature": X.columns,
        "Importance": importances
    }).sort_values("Importance", ascending=True)

    st.subheader("Feature Importance")

    st.bar_chart(df_imp.set_index("Feature"))