import pandas as pd
import streamlit as st
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from sklearn import tree

st.set_page_config(
    page_title="Stress Level Predictor",
    layout="centered"
)

# =====================
# Chargement + entraînement (CACHÉ)
# =====================
@st.cache_resource
def load_and_train_model():

    data = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")

    # Nettoyage
    data = data.dropna()
    data = data.drop(
        columns=["Person ID", "Heart Rate", "Daily Steps", "Sleep Disorder"],
        errors="ignore"
    )

    # Encodage
    categorical_cols = ["Gender", "Occupation", "BMI Category", "Blood Pressure"]
    encoders = {}

    for col in categorical_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        encoders[col] = le

    # 🔹 Feature combinée
    data["Sleep Score"] = data["Sleep Duration"] * data["Quality of Sleep"]

    # Features finales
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
    y = (data["Stress Level"] >= 7).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=15,
        min_samples_split=30,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    return model, encoders, features, accuracy


# APPEL OBLIGATOIRE
model, encoders, features, accuracy = load_and_train_model()


plt.title("Decision Tree for Stress Level Prediction")
plt.show()

# =========================
# Interface Streamlit
# =========================
st.title("Stress Level Prediction App")
st.write("Predict your stress level based on sleep and lifestyle data")
st.caption(f"📊 Model accuracy: **{accuracy*100:.2f}%**")
st.divider()


# ========= Inputs utilisateur =========

age = st.number_input("Age", 25, 100, 25)

gender = st.selectbox(
    "Gender",
    encoders["Gender"].classes_
)

occupation = st.selectbox(
    "Occupation",
    encoders["Occupation"].classes_
)

sleep_duration = st.slider(
    "Sleep Duration (hours)",
    0.0, 12.0, 7.0, 0.5
)

sleep_quality = st.slider(
    "Quality of Sleep (1–10)",
    1, 10, 6
)

activity_level = st.slider(
    "Physical Activity Level (0–100)",
    0, 100, 50
)

bmi = st.selectbox(
    "BMI Category",
    encoders["BMI Category"].classes_
)

bp = st.selectbox(
    "Blood Pressure",
    encoders["Blood Pressure"].classes_
)

# =========================
# Bouton prédiction
# =========================
if st.button("🔍 Predict Stress Level"):

    sleep_score = sleep_duration * sleep_quality

    input_data = {
        "Age": age,
        "Gender": encoders["Gender"].transform([gender])[0],
        "Occupation": encoders["Occupation"].transform([occupation])[0],
        "Sleep Score": sleep_score,
        "Physical Activity Level": activity_level,
        "BMI Category": encoders["BMI Category"].transform([bmi])[0],
        "Blood Pressure": encoders["Blood Pressure"].transform([bp])[0]
    }


    df_input = pd.DataFrame([input_data])[features]

    prediction = model.predict(df_input)[0]
    probability = model.predict_proba(df_input)[0][1]

    st.divider()

    if prediction == 1:
        st.error("⚠️ Predicted Stress Level: HIGH")
        st.write(f"Estimated probability: **{probability*100:.1f}%**")
        st.write("Recommendation: Improve sleep quality, physical activity, and stress management.")
    else:
        st.success("✅ Predicted Stress Level: NORMAL")
        st.write(f"Estimated probability: **{(1-probability)*100:.1f}%**")
        st.write("Your lifestyle indicators look healthy. Keep it up!")


fig, ax = plt.subplots(figsize=(20, 10))
tree.plot_tree(
    model,
    feature_names=features,
    class_names=["Normal", "High Stress"],
    filled=True,
    rounded=True,
    fontsize=10,
    ax=ax
)
st.pyplot(fig)
# =========================
# Footer
# =========================
st.divider()
st.caption("Decision Tree | Sleep Health & Lifestyle Dataset1")
