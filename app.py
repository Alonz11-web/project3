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
                f"• תרומת אורך סנפיר: `{W3_FLIPPER_LEN} × {flipper_len}` = **{W3_FLIPPER_LEN * flipper_len:.1f}**"
            )
            st.write(
                f"• תרומת מין ({sex}): `{W4_SEX} × {sex_val}` = **{W4_SEX * sex_val:.1f}**"
            )
            st.write(f"• קבוע הכיול (Intercept): **{B}**")

# 2. לשונית הסבר ו-Loss
with tab2:
    st.header("הסבר המודל והשוואה ל-Baseline")
    st.write(
        "המודל משתמש במשוואת רגרסיה ליניארית לחיזוי `body_mass_g` על סמך 4 משתנים:"
    )
    st.latex(
        r"\hat{y} = w_1 \cdot x_{\text{culmen\_len}} + w_2 \cdot x_{\text{culmen\_depth}} + w_3 \cdot x_{\text{flipper}} + w_4 \cdot x_{\text{sex}} + b"
    )

    st.subheader("משמעות המשקולות (Weights) שנלמדו")
    st.write(
        f"• **w1 אורך מקור ({W1_CULMEN_LEN}):** כל מ\"מ נוסף באורך המקור מוסיף כ-{W1_CULMEN_LEN} גרם למשקל."
    )
    st.write(
        f"• **w2 עומק מקור ({W2_CULMEN_DEPTH}):** כל מ\"מ נוסף בעומק המקור מפחית כ-{abs(W2_CULMEN_DEPTH)} גרם (משקף הבדלים בין זנים – למשל פינגווין Gentoo כבד יותר אך בעל מקור צר יותר)."
    )
    st.write(
        f"• **w3 אורך סנפיר ({W3_FLIPPER_LEN}):** כל מ\"מ נוסף בסנפיר מוסיף כ-{W3_FLIPPER_LEN} גרם למשקל."
    )
    st.write(
        f"• **w4 מין ({W4_SEX}):** פינגווין זכר שוקל בממוצע כ-{W4_SEX} גרם יותר מנקבה (כאשר שאר המדדים זהים)."
    )
    st.write(f"• **b הטיה ({B}):** נקודת החיתוך (Intercept) של המודל.")

    st.subheader("השוואת Loss (MSE) מול מודל Baseline")
    improvement = (1 - MODEL_MSE / BASELINE_MSE) * 100
    st.write(
        f"השימוש ב-4 מאפיינים הוריד את שגיאת ה-MSE ב-**{improvement:.1f}%** ביחס למודל ה-Baseline (חיזוי הממוצע בלבד):"
    )

    loss_df = pd.DataFrame(
        {
            "מודל": [
                "1. Baseline (חיזוי הממוצע)",
                "2. מודל רגרסיה ליניארית (4 מאפיינים)",
            ],
            "Loss (MSE)": [BASELINE_MSE, MODEL_MSE],
        }
    )
    st.dataframe(
        loss_df.style.format({"Loss (MSE)": "{:,.2f}"}),
        hide_index=True,
        use_container_width=True,
    )
    st.bar_chart(loss_df.set_index("מודל"))

# 3. לשונית משחק
with tab3:
    st.header("משחק: נצח את המודל!")
    st.write(
        "נסה לנחש את משקל הפינגווין על סמך 4 המאפיינים שלו והתחרה מול תחזית המודל."
    )

    if "round" not in st.session_state:
        st.session_state.round = 0
        st.session_state.user_score = 0
        st.session_state.model_score = 0

    if st.session_state.round < 5:
        idx = (st.session_state.round * 45) % len(df)
        sample = df.iloc[idx]

        st.subheader(f"סיבוב {st.session_state.round + 1} מתוך 5")
        c1, c2 = st.columns(2)
        c1.write(f"📏 אורך מקור: **{sample['culmen_length_mm']} מ\"מ**")
        c1.write(f"📐 עומק מקור: **{sample['culmen_depth_mm']} מ\"מ**")
        c2.write(f"🏊 אורך סנפיר: **{sample['flipper_length_mm']} מ\"מ**")
        c2.write(f"🐧 מין: **{sample['sex_hebrew']}**")

        guess = st.number_input(
            "מה המשקל האמיתי (גרמים)?",
            value=4000.0,
            step=50.0,
            key=f"g_{st.session_state.round}",
        )

        if st.button("שלח ניחוש"):
            actual = sample["body_mass_g"]
            model_pred = predict_mass(
                sample["culmen_length_mm"],
                sample["culmen_depth_mm"],
                sample["flipper_length_mm"],
                sample["sex_val"],
            )

            u_err = abs(guess - actual)
            m_err = abs(model_pred - actual)

            st.write(f"• **משקל אמיתי:** {actual:.1f} גרם")
            st.write(
                f"• **חיזוי המודל:** {model_pred:.1f} גרם (שגיאה: {m_err:.1f})"
            )
            st.write(f"• **הניחוש שלך:** {guess:.1f} גרם (שגיאה: {u_err:.1f})")

            if u_err < m_err:
                st.success("🎉 ניצחת בסיבוב הזה! (+10 נקודות)")
                st.session_state.user_score += 10
            else:
                st.error("🤖 המודל ניצח בסיבוב הזה! (+10 למודל)")
                st.session_state.model_score += 10

            st.session_state.round += 1
            st.button("לסיבוב הבא ➡️")

    else:
        st.balloons()
        st.subheader("🏁 המשחק הסתיים!")
        st.write(
            f"**תוצאה סופית:** אתה: **{st.session_state.user_score}** | מודל: **{st.session_state.model_score}**"
        )

        if st.button("🔄 שחק שוב"):
            st.session_state.round = 0
            st.session_state.user_score = 0
            st.session_state.model_score = 0
            st.rerun()

# 4. לשונית טבלה
with tab4:
    st.header("📁 טבלת הנתונים המלאה (לאחר ניקוי)")
    m1, m2, m3 = st.columns(3)
    m1.metric("מספר דגימות", len(df))
    m2.metric("מספר מאפיינים (X)", 4)
    m3.metric("משתנה מטרה (y)", "body_mass_g")

    st.dataframe(
        df[
            [
                "species",
                "island",
                "culmen_length_mm",
                "culmen_depth_mm",
                "flipper_length_mm",
                "sex_hebrew",
                "body_mass_g",
            ]
        ]
    )
