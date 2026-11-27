import os
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="פרויקט 3 - חיזוי משקל פינגווינים",
    page_icon="🐧",
    layout="centered",
)

# מקדמי המודל מתוך מחברת הקוד (4 מאפיינים)
W1_CULMEN_LEN = 0.818  # משקל אורך מקור (מ"מ)
W2_CULMEN_DEPTH = -158.362  # משקל עומק מקור (מ"מ)
W3_FLIPPER_LEN = 24.066  # משקל אורך סנפיר (מ"מ)
W4_SEX = 18.900  # משקל מין (זכר=1, נקבה=0)
B = 2000.14  # הטיה (Intercept)

# ערכי Loss (MSE) מתוך המחברת
BASELINE_MSE = 494667.05
MODEL_MSE = 178784.53


def predict_mass(culmen_len, culmen_depth, flipper_len, sex_val):
    return (
        W1_CULMEN_LEN * culmen_len
        + W2_CULMEN_DEPTH * culmen_depth
        + W3_FLIPPER_LEN * flipper_len
        + W4_SEX * sex_val
        + B
    )


# טעינת הדאטה-סט מהמחברת (עם גיבוי אוטומטי והתאמת שמות עמודות)
@st.cache_data
def load_data():
    try:
        import kagglehub

        path = kagglehub.dataset_download("srisyra02/penguin-species-dataset")
        csv_path = os.path.join(path, "Penguin Species Prediction Dataset.csv")
        data = pd.read_csv(csv_path)
    except Exception:
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv"
        data = pd.read_csv(url).rename(
            columns={
                "bill_length_mm": "culmen_length_mm",
                "bill_depth_mm": "culmen_depth_mm",
            }
        )

    data = data.dropna(
        subset=[
            "culmen_length_mm",
            "culmen_depth_mm",
            "flipper_length_mm",
            "sex",
            "body_mass_g",
        ]
    ).copy()
    data = data[data["sex"].str.strip().str.lower().isin(["male", "female"])]
    data["sex_val"] = data["sex"].apply(
        lambda x: 1 if str(x).strip().lower() == "male" else 0
    )
    data["sex_hebrew"] = data["sex"].apply(
        lambda x: "זכר" if str(x).strip().lower() == "male" else "נקבה"
    )
    return data


df = load_data()

# כותרת והסבר כללי על המודל (דרישת ממשק מעודכן)
st.title("🐧 פרויקט 3: חיזוי משקל פינגווין")
st.info(
    "**מה המודל חוזה?** המודל חוזה את **משקל הגוף של הפינגווין בגרמים** (`body_mass_g`).\n\n"
    "**באמצעות אילו נתונים?** המודל מבוסס על רגרסיה ליניארית מרובת מאפיינים שאומנה על **4 מאפיינים**: "
    "אורך מקור (מ\"מ), עומק מקור (מ\"מ), אורך סנפיר (מ\"מ) ומין הפינגווין (זכר/נקבה)."
)

# יצירת לשוניות
tab1, tab2, tab3, tab4 = st.tabs(
    ["🔮 חיזוי", "📊 הסבר ו-Loss", "🎮 משחק", "📁 טבלה"]
)

# 1. לשונית חיזוי
with tab1:
    st.header("חיזוי משקל פינגווין לפי 4 מאפיינים")
    st.write("הזן את נתוני הפינגווין כדי לקבל הערכת משקל מהמודל:")

    col1, col2 = st.columns(2)
    with col1:
        culmen_len = st.number_input(
            'אורך מקור (culmen_length_mm - מ"מ):',
            min_value=20.0,
            max_value=70.0,
            value=41.1,
            step=0.1,
        )
        culmen_depth = st.number_input(
            'עומק מקור (culmen_depth_mm - מ"מ):',
            min_value=10.0,
            max_value=25.0,
            value=18.4,
            step=0.1,
        )
    with col2:
        flipper_len = st.number_input(
            'אורך סנפיר (flipper_length_mm - מ"מ):',
            min_value=150.0,
            max_value=250.0,
            value=195.0,
            step=1.0,
        )
        sex = st.radio("מין (sex):", ["נקבה", "זכר"], horizontal=True)

    sex_val = 1 if sex == "זכר" else 0

    if st.button("חשב משקל חזוי", type="primary"):
        pred = predict_mass(culmen_len, culmen_depth, flipper_len, sex_val)
        st.success(f"המשקל החזוי של הפינגווין: **{pred:.1f} גרם**")

        with st.expander("פירוט החישוב של המודל"):
            st.write(
                f"• תרומת אורך מקור: `{W1_CULMEN_LEN} × {culmen_len}` = **{W1_CULMEN_LEN * culmen_len:.1f}**"
            )
            st.write(
                f"• תרומת עומק מקור: `{W2_CULMEN_DEPTH} × {culmen_depth}` = **{W2_CULMEN_DEPTH * culmen_depth:.1f}**"
            )
            st.write(
                f"• תרומת אורך סנפיר: `{W3_FLIPPER_LEN} × {flip}
