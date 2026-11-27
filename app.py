import os
import kagglehub
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

# הגדרות עמוד
st.set_page_config(
    page_title="חיזוי מסת גוף של פינגווינים",
    page_icon="🐧",
    layout="centered",
)

# עיצוב יישור לימין (RTL) עבור עברית
st.markdown(
    """
    <style>
    .stApp {
        direction: rtl;
        text-align: right;
    }
    h1, h2, h3, p, div, label, span {
        text-align: right;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_and_train_model():
    """
    טוען את הדאטה, מנקה ערכים חסרים ומאמן מודל רגרסיה ליניארית
    בדיוק כפי שבוצע במחברת. במקרה של בעיית חיבור ל-Kaggle,
    נעשה שימוש במשקולות המדויקות שכבר חושבו במחברת.
    """
    try:
        path = kagglehub.dataset_download("srisyra02/penguin-species-dataset")
        csv_path = os.path.join(path, "Penguin Species Prediction Dataset.csv")
        data = pd.read_csv(csv_path).dropna()

        X = data[
            ["culmen_length_mm", "culmen_depth_mm", "flipper_length_mm", "sex"]
        ].copy()
        X["sex"] = X["sex"].map({"Male": 1, "Female": 0})
        y = data["body_mass_g"]

        model = LinearRegression()
        model.fit(X, y)

        y_pred = model.predict(X)
        mse_model = float(np.mean((y_pred - y) ** 2))
        mse_baseline = float(np.mean((np.mean(y) - y) ** 2))

        return (
            model.coef_,
            float(model.intercept_),
            mse_model,
            mse_baseline,
            len(data),
        )
    except Exception:
        # ערכי הגיבוי מתוך פלט האימון במחברת
        w = np.array([0.818, -158.362, 24.066, 18.9])
        b = 2000.14
        return w, b, 178784.53, 494667.05, 951


w, b, mse_model, mse_baseline, num_samples = load_and_train_model()

# --- כותרת והסבר על המודל והנתונים (דרישת חובה בהנחיות) ---
st.title("🐧 חיזוי מסת גוף של פינגווין")

st.info(
    f"""
    **מה המודל חוזה?**
    הממשק משתמש במודל **רגרסיה ליניארית מרובת מאפיינים (Multiple Linear Regression)** כדי לחזות את **מסת הגוף של הפינגווין בגרמים (`body_mass_g`)**.

    **באמצעות אילו נתונים?**
    המודל אומן על **{num_samples} דגימות** תקינות מתוך מאגר הנתונים *Penguin Species Prediction Dataset*, ומתבסס על **4 מאפיינים**:
    1. **אורך מקור (`culmen_length_mm`)** – במילימטרים.
    2. **עומק מקור (`culmen_depth_mm`)** – במילימטרים.
    3. **אורך סנפיר (`flipper_length_mm`)** – במילימטרים.
    4. **מין הפינגווין (`sex`)** – מקודד כ-`1` לזכר (Male) וכ-`0` לנקבה (Female).
    """
)

st.divider()

# --- קלט מהמשתמש ---
st.subheader("הזנת נתוני הפינגווין לחיזוי")

col1, col2 = st.columns(2)

with col1:
    culmen_length = st.slider(
        "אורך מקור (culmen_length_mm)",
        min_value=32.0,
        max_value=56.0,
        value=44.0,
        step=0.1,
    )
    flipper_length = st.slider(
        "אורך סנפיר (flipper_length_mm)",
        min_value=175.0,
        max_value=235.0,
        value=200.0,
        step=1.0,
    )

with col2:
    culmen_depth = st.slider(
        "עומק מקור (culmen_depth_mm)",
        min_value=13.0,
        max_value=21.5,
        value=17.0,
        step=0.1,
    )
    sex_label = st.radio(
        "מין הפינגווין (sex)",
        options=["נקבה (Female)", "זכר (Male)"],
        horizontal=True,
    )

sex_val = 1 if "Male" in sex_label else 0

# --- חישוב החיזוי ---
features = np.array([culmen_length, culmen_depth, flipper_length, sex_val])
predicted_mass = float(np.dot(features, w) + b)

st.divider()

# --- הצגת תוצאת החיזוי ---
st.subheader("תוצאת החיזוי")
st.success(
    f"מסת הגוף החזויה של הפינגווין היא: **{predicted_mass:,.1f} גרם** ({predicted_mass / 1000:.2f} ק\"ג)"
)

# --- שקיפות והסבר מתמטי (שימושי להסבר בעל פה) ---
with st.expander("איך המודל הגיע לתוצאה הזו? (פירוט משקולות וביצועים)"):
    st.write(
        "המודל מחשב מכפלה סקלרית בין ערכי המאפיינים שהוזנו למשקולות שנלמדו באימון, ומוסיף את ההטיה ($b$):"
    )
    breakdown_df = pd.DataFrame(
        {
            "מאפיין": [
                "אורך מקור (mm)",
                "עומק מקור (mm)",
                "אורך סנפיר (mm)",
                "מין (1=זכר, 0=נקבה)",
                "הטיה (Bias - b)",
            ],
            "ערך שהוזן": [
                culmen_length,
                culmen_depth,
                flipper_length,
                sex_val,
                1.0,
            ],
            "משקולת (w)": [
                round(w[0], 3),
                round(w[1], 3),
                round(w[2], 3),
                round(w[3], 3),
                round(b, 2),
            ],
            "תרומה לחיזוי (גרם)": [
                round(culmen_length * w[0], 2),
                round(culmen_depth * w[1], 2),
                round(flipper_length * w[2], 2),
                round(sex_val * w[3], 2),
                round(b, 2),
            ],
        }
    )
    st.table(breakdown_df)

    st.write(
        f"**השוואת שגיאת המודל (MSE) ל-Baseline:** "
        f"שגיאת המודל היא **{mse_model:,.2f}** לעומת שגיאת Baseline של **{mse_baseline:,.2f}** "
        f"(שיפור של כ-{((mse_baseline - mse_model) / mse_baseline) * 100:.1f}% בהפחתת השגיאה)."
    )
