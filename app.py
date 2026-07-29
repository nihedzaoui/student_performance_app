import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACT_DIR = os.path.join(BASE_DIR, "model", "artifacts")
DATA_PATH = os.path.join(BASE_DIR, "data", "student_data.csv")

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
)

# ---------- Cached loaders ----------
@st.cache_resource
def load_models():
    reg_model = joblib.load(os.path.join(ARTIFACT_DIR, "reg_model.joblib"))
    clf_model = joblib.load(os.path.join(ARTIFACT_DIR, "clf_model.joblib"))
    features = joblib.load(os.path.join(ARTIFACT_DIR, "features.joblib"))
    metrics = joblib.load(os.path.join(ARTIFACT_DIR, "metrics.joblib"))
    return reg_model, clf_model, features, metrics


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


models_missing = not os.path.exists(os.path.join(ARTIFACT_DIR, "reg_model.joblib"))

if models_missing:
    st.error(
        "Model artifacts not found. Run `python data/generate_data.py` "
        "then `python model/train_model.py` before launching the app."
    )
    st.stop()

reg_model, clf_model, FEATURES, metrics = load_models()
df = load_data()

FEATURE_LABELS = {
    "hours_studied": "Weekly Study Hours",
    "attendance_pct": "Attendance (%)",
    "previous_score": "Previous Exam Score",
    "sleep_hours": "Average Sleep (hrs/night)",
    "extracurricular": "Extracurricular Activities",
    "parental_support": "Parental Support",
    "internet_access": "Internet Access",
    "study_group": "Studies in a Group",
}

# ---------- Sidebar ----------
st.sidebar.title("🎓 Student Performance")
st.sidebar.markdown(
    "An ML-powered app that predicts a student's final exam score "
    "and pass/fail likelihood from study habits and background factors."
)
st.sidebar.markdown("---")
st.sidebar.caption("Model performance (held-out test set)")
st.sidebar.metric("Regression MAE", f"{metrics['regression']['mae']:.1f} pts")
st.sidebar.metric("Regression R²", f"{metrics['regression']['r2']:.2f}")
st.sidebar.metric("Classifier Accuracy", f"{metrics['classification']['accuracy']*100:.1f}%")

tab_predict, tab_explore, tab_insights = st.tabs(
    ["🔮 Predict", "📊 Data Explorer", "🧠 Model Insights"]
)

# =========================================================
# TAB 1: PREDICT
# =========================================================
with tab_predict:
    st.header("Predict a Student's Performance")
    st.write(
        "Adjust the inputs below to reflect a student's habits and background, "
        "then see the model's predicted final exam score and pass probability."
    )

    col1, col2 = st.columns(2)

    with col1:
        hours_studied = st.slider("Weekly Study Hours", 0, 40, 15)
        attendance_pct = st.slider("Attendance (%)", 40, 100, 80)
        previous_score = st.slider("Previous Exam Score", 0, 100, 65)
        sleep_hours = st.slider("Average Sleep (hrs/night)", 4.0, 10.0, 7.0, step=0.5)

    with col2:
        extracurricular = st.slider("Extracurricular Activities", 0, 4, 2)
        parental_support = st.select_slider(
            "Parental Support", options=[0, 1, 2],
            format_func=lambda x: {0: "Low", 1: "Medium", 2: "High"}[x],
            value=1,
        )
        internet_access = st.radio("Internet Access at Home", ["Yes", "No"], horizontal=True)
        study_group = st.radio("Studies in a Group", ["Yes", "No"], horizontal=True)

    input_row = pd.DataFrame(
        [{
            "hours_studied": hours_studied,
            "attendance_pct": attendance_pct,
            "previous_score": previous_score,
            "sleep_hours": sleep_hours,
            "extracurricular": extracurricular,
            "parental_support": parental_support,
            "internet_access": 1 if internet_access == "Yes" else 0,
            "study_group": 1 if study_group == "Yes" else 0,
        }]
    )[FEATURES]

    if st.button("Predict Performance", type="primary", use_container_width=True):
        pred_score = float(np.clip(reg_model.predict(input_row)[0], 0, 100))
        pass_proba = float(clf_model.predict_proba(input_row)[0][1])

        st.markdown("---")
        r1, r2 = st.columns(2)

        with r1:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=pred_score,
                    number={"suffix": " / 100"},
                    title={"text": "Predicted Final Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#2563eb"},
                        "steps": [
                            {"range": [0, 50], "color": "#fee2e2"},
                            {"range": [50, 75], "color": "#fef9c3"},
                            {"range": [75, 100], "color": "#dcfce7"},
                        ],
                        "threshold": {
                            "line": {"color": "black", "width": 3},
                            "value": 50,
                        },
                    },
                )
            )
            fig.update_layout(height=320, margin=dict(t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with r2:
            verdict = "✅ Likely to PASS" if pass_proba >= 0.5 else "⚠️ At risk of FAILING"
            st.subheader(verdict)
            st.progress(pass_proba)
            st.write(f"Estimated pass probability: **{pass_proba*100:.1f}%**")

            if pred_score < 50:
                st.warning(
                    "This profile suggests significant risk. Consider more study "
                    "hours, better attendance, or a study group."
                )
            elif pred_score < 75:
                st.info("Solid but improvable — small habit changes could raise this further.")
            else:
                st.success("Strong predicted performance. Keep up the current habits!")

# =========================================================
# TAB 2: DATA EXPLORER
# =========================================================
with tab_explore:
    st.header("Explore the Training Data")
    st.caption(f"{len(df)} synthetic student records used to train the models.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Students", len(df))
    c2.metric("Avg. Final Score", f"{df['final_score'].mean():.1f}")
    c3.metric("Pass Rate", f"{df['passed'].mean()*100:.1f}%")
    c4.metric("Avg. Study Hours", f"{df['hours_studied'].mean():.1f}")

    st.markdown("---")

    left, right = st.columns(2)
    with left:
        feature_x = st.selectbox(
            "Feature to plot vs. Final Score",
            [f for f in FEATURES if f not in ("internet_access", "study_group", "parental_support")],
            format_func=lambda x: FEATURE_LABELS.get(x, x),
        )
        fig = px.scatter(
            df, x=feature_x, y="final_score", color="passed",
            color_discrete_map={0: "#ef4444", 1: "#22c55e"},
            labels={feature_x: FEATURE_LABELS.get(feature_x, feature_x), "final_score": "Final Score"},
            opacity=0.6,
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig2 = px.histogram(
            df, x="final_score", nbins=30, color="passed",
            color_discrete_map={0: "#ef4444", 1: "#22c55e"},
            labels={"final_score": "Final Score"},
        )
        fig2.add_vline(x=50, line_dash="dash", line_color="black")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Sample Records")
    st.dataframe(df.sample(15, random_state=1), use_container_width=True)

# =========================================================
# TAB 3: MODEL INSIGHTS
# =========================================================
with tab_insights:
    st.header("How the Model Makes Decisions")

    importances = reg_model.feature_importances_
    imp_df = pd.DataFrame(
        {"feature": [FEATURE_LABELS.get(f, f) for f in FEATURES], "importance": importances}
    ).sort_values("importance", ascending=True)

    fig3 = px.bar(
        imp_df, x="importance", y="feature", orientation="h",
        title="Feature Importance (Regression Model)",
        color="importance", color_continuous_scale="Blues",
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("---")
    st.subheader("Model Performance Metrics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Regressor MAE", f"{metrics['regression']['mae']:.2f} pts")
    m2.metric("Regressor R²", f"{metrics['regression']['r2']:.3f}")
    m3.metric("Classifier F1", f"{metrics['classification']['f1']:.3f}")

    st.caption(
        "MAE = Mean Absolute Error (average points off on final score predictions). "
        "R² = share of score variance explained by the model. "
        "Models are trained on synthetic data generated for this demo — swap in "
        "real student records via data/student_data.csv to use with actual data."
    )
