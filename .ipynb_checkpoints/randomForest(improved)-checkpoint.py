import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Stress Level Predictor", layout="centered")

@st.cache_resource
def load_and_train_model():

    data = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")
    data = data.dropna()

    data = data.drop(
        columns=["Person ID", "Heart Rate", "Daily Steps", "Sleep Disorder"],
        errors="ignore"
    )

    # Feature engineering
    data["Sleep Score"] = data["Sleep Duration"] * data["Quality of Sleep"]

    features = [
        "Age",
        "Gender",
        "Occupation",
        "Sleep Score",
        "Physical Activity Level",
        "BMI Category",
        "Blood Pressure"
    ]

    X = data[features]
    y = data["Stress Level"].apply(lambda x: 1 if x >= 7 else 0)

    categorical = ["Gender", "Occupation", "BMI Category", "Blood Pressure"]
    numerical = ["Age", "Sleep Score", "Physical Activity Level"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", numerical)
        ]
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42
    )

    pipeline = Pipeline(steps=[
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipeline.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, pipeline.predict(X_test))

    return pipeline, features, accuracy

model, features, accuracy = load_and_train_model()


st.title(" Stress Level Prediction App (Improved Model)")
st.caption(f"📊 Model accuracy: **{accuracy*100:.2f}%**")
st.divider()

age = st.number_input("Age", 10, 100, 25)
gender = st.selectbox("Gender", ["Male", "Female"])
occupation = st.text_input("Occupation")
sleep_duration = st.slider("Sleep Duration (hours)", 0.0, 12.0, 7.0, 0.5)
sleep_quality = st.slider("Quality of Sleep (1–10)", 1, 10, 6)
activity_level = st.slider("Physical Activity Level", 0, 100, 50)
bmi = st.selectbox("BMI Category", ["Normal", "Overweight", "Obese", "Underweight"])
bp = st.selectbox("Blood Pressure", ["Normal", "High", "Low"])

sleep_score = sleep_duration * sleep_quality

if st.button("🔍 Predict Stress Level"):

    input_df = pd.DataFrame([{
        "Age": age,
        "Gender": gender,
        "Occupation": occupation,
        "Sleep Score": sleep_score,
        "Physical Activity Level": activity_level,
        "BMI Category": bmi,
        "Blood Pressure": bp
    }])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.divider()

    if prediction == 1:
        st.error("⚠️ Predicted Stress Level: HIGH")
        st.write(f"Estimated probability: **{probability*100:.1f}%**")
    else:
        st.success("✅ Predicted Stress Level: NORMAL")
        st.write(f"Estimated probability: **{(1-probability)*100:.1f}%**")
