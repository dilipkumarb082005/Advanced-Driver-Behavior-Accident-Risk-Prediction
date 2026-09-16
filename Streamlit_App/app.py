import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from tensorflow.keras.models import load_model

# ============================================================
# MODEL PATHS
# ============================================================

MODEL_DIR = Path(r"D:\Driving Behaviour\Streamlit_App\models")

RF_MODEL_FILE = MODEL_DIR / "random_forest_risk_model.pkl"
PREPROCESSOR_FILE = MODEL_DIR / "risk_preprocessor.pkl"
AUTOENCODER_FILE = MODEL_DIR / "autoencoder.keras"
ANOMALY_CONFIG_FILE = MODEL_DIR / "anomaly_config.json"


# ============================================================
# LOAD TRAINED MODELS
# ============================================================

@st.cache_resource
def load_models():

    rf_model = joblib.load(RF_MODEL_FILE)

    preprocessor = joblib.load(PREPROCESSOR_FILE)

    autoencoder = load_model(AUTOENCODER_FILE)

    with open(ANOMALY_CONFIG_FILE, "r") as f:
        anomaly_config = json.load(f)

    return (
        rf_model,
        preprocessor,
        autoencoder,
        anomaly_config
    )


rf_model, preprocessor, autoencoder, anomaly_config = load_models()

ANOMALY_THRESHOLD = anomaly_config["anomaly_threshold"]
MAX_ERROR = anomaly_config["max_error"]

# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_engineered_features(df):

    df = df.copy()

    # 1. Speed-related features
    df["speed_excess"] = np.maximum(
        df["speed"] - df["design_speed"],
        0
    )

    df["speed_ratio"] = (
        df["speed"] /
        df["design_speed"].replace(0, np.nan)
    )

    # 2. Acceleration-related features
    df["abs_acceleration"] = np.abs(
        df["acceleration"]
    )

    df["acceleration_squared"] = (
        df["acceleration"] ** 2
    )

    # 3. Engine-related features
    df["rpm_per_throttle"] = (
        df["rpm"] /
        df["throttle_position"].replace(0, np.nan)
    )

    df["engine_stress_index"] = (
        df["engine_temperature"] *
        df["engine_load_value"]
    )

    df["throttle_load_interaction"] = (
        df["throttle_position"] *
        df["engine_load_value"]
    )

    # 4. Driver-stress features
    df["heart_rate_per_speed"] = (
        df["heart_rate"] /
        df["speed"].replace(0, np.nan)
    )

    df["stress_speed_interaction"] = (
        df["heart_rate"] *
        df["speed"]
    )

    df["stress_acceleration_interaction"] = (
        df["heart_rate"] *
        df["abs_acceleration"]
    )

    # 5. Environmental-risk features
    df["visibility_risk"] = (
        1 /
        df["visibility"].replace(0, np.nan)
    )

    df["precipitation_visibility_interaction"] = (
        df["precipitation"] /
        df["visibility"].replace(0, np.nan)
    )

    # 6. Accident exposure
    df["accident_exposure_index"] = (
        df["accidents_onsite"] *
        df["accidents_time"]
    )

    # Handle any division-by-zero results
    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.fillna(0)

    return df
# ============================================================
# DRIVER RISK PREDICTION PIPELINE
# ============================================================

def predict_driver_risk(input_data):

    # Convert input dictionary to DataFrame
    input_df = pd.DataFrame([input_data])

    # Create the same engineered features used during training
    engineered_df = create_engineered_features(input_df)

    # Remove columns that were not used as model features
    drop_columns = [
        "id",
        "risk_level",
        "label_source"
    ]

    engineered_df = engineered_df.drop(
        columns=[
            col for col in drop_columns
            if col in engineered_df.columns
        ],
        errors="ignore"
    )

    # Apply the SAME preprocessing used during training
    processed_data = preprocessor.transform(
        engineered_df
    )

    # --------------------------------------------------------
    # Random Forest prediction
    # --------------------------------------------------------

    predicted_class = rf_model.predict(
        processed_data
    )[0]

    probabilities = rf_model.predict_proba(
        processed_data
    )[0]

    risk_probability = float(
        np.max(probabilities) * 100
    )

    # --------------------------------------------------------
    # Autoencoder anomaly detection
    # --------------------------------------------------------

    reconstruction = autoencoder.predict(
        processed_data,
        verbose=0
    )

    reconstruction_error = float(
        np.mean(
            np.square(
                processed_data - reconstruction
            )
        )
    )

    # Convert reconstruction error to anomaly score
    anomaly_score = (
        reconstruction_error /
        MAX_ERROR
    ) * 100

    anomaly_score = float(
        np.clip(
            anomaly_score,
            0,
            100
        )
    )
    is_anomaly = reconstruction_error > ANOMALY_THRESHOLD

    anomaly_status = (
    "Anomalous"
    if is_anomaly
    else "Normal"
    )
    # --------------------------------------------------------
    # Overall driver risk score
    # --------------------------------------------------------

    risk_severity_score = (
        (predicted_class - 1) / 3
    ) * 100

    overall_driver_risk_score = (
        0.50 * risk_severity_score
        + 0.20 * risk_probability
        + 0.30 * anomaly_score
    )

    overall_driver_risk_score = float(
        np.clip(
            overall_driver_risk_score,
            0,
            100
        )
    )

    # --------------------------------------------------------
    # Final risk level
    # --------------------------------------------------------

    if overall_driver_risk_score <= 25:
        final_risk_level = "Low"

    elif overall_driver_risk_score <= 50:
        final_risk_level = "Medium"

    elif overall_driver_risk_score <= 75:
        final_risk_level = "High"

    else:
        final_risk_level = "Critical"

    return {
    "predicted_risk_level": int(predicted_class),
    "risk_probability": risk_probability,
    "reconstruction_error": reconstruction_error,
    "anomaly_score": anomaly_score,
    "anomaly_status": anomaly_status,
    "overall_driver_risk_score": overall_driver_risk_score,
    "final_risk_level": final_risk_level
   }

import streamlit as st
import pandas as pd
from pathlib import Path

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Driver Risk Intelligence",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# DATA
# ==================================================

RISK_FILE = Path(
    r"D:\Driving Behaviour\Risk Scoring\Risk_Intelligence_Engine_Output\risk_intelligence_output.csv"
)

@st.cache_data
def load_risk_data():
    return pd.read_csv(RISK_FILE)

risk_df = load_risk_data()

# ==================================================
# CUSTOM CSS
# ==================================================
# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.main-title {
    font-size: 38px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    font-size: 17px;
    color: #6b7280;
    margin-bottom: 30px;
}

</style>
""", unsafe_allow_html=True)
# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("🚗 Driver Risk AI")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "👤 Driver Analysis",
        "📊 Risk Analytics",
        "🚨 Anomaly Detection",
        "🧠 Risk Intelligence",
        "🔮 New Driver Prediction",
        "💡 Explainable AI"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Advanced Driver Behavior & Accident Risk Prediction"
)

# ==================================================
# HOME
# ==================================================

if page == "🏠 Home":

    st.markdown(
        '<div class="main-title">🚗 Advanced Driver Behavior & Accident Risk Prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">AI-powered driver risk intelligence using Deep Learning, Random Forest and Autoencoder-based anomaly detection.</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.subheader("📌 Project Overview")

    st.write(
        "This application analyzes driving, vehicle, driver, and environmental "
        "conditions to generate an integrated driver risk assessment."
    )

    st.markdown("### 🧠 AI Risk Intelligence")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "🚗 Drivers Analyzed",
            f"{len(risk_df):,}"
        )

    with col2:
        st.metric(
            "⚠️ High / Critical",
            f"{((risk_df['final_risk_level'].isin(['High', 'Critical'])).sum()):,}"
        )

    with col3:
        st.metric(
            "📊 Average Risk Score",
            f"{risk_df['overall_driver_risk_score'].mean():.2f}"
        )

    with col4:
        st.metric(
            "🚨 Average Anomaly Score",
            f"{risk_df['anomaly_score'].mean():.2f}"
        )

    st.markdown("---")

    st.subheader("🔄 Risk Intelligence Pipeline")

    st.write(
        "🚗 Driver Data  →  ⚙️ Feature Engineering  →  "
        "🤖 ML Risk Prediction  →  🚨 Anomaly Detection  →  "
        "🎯 Overall Risk Score  →  ⚠️ Final Risk Level"
    )

    st.markdown("---")

    st.subheader("📂 Application Modules")

    st.write(
        """
        **👤 Driver Analysis** — Analyze an individual driver's risk profile.

        **📊 Risk Analytics** — Explore overall risk distributions and model scores.

        **🚨 Anomaly Detection** — Identify unusual driver behavior using the Autoencoder.

        **🧠 Risk Intelligence** — Combine ML predictions and anomaly information.

        **🔮 New Driver Prediction** — Enter new driving conditions and generate a risk assessment.

        **💡 Explainable AI** — Understand which features are most influential in the trained model.
        """
    )

    st.info(
        "💡 Use the sidebar to explore the different modules of the driver risk intelligence system."
    )
# ==================================================
# DRIVER ANALYSIS
# ==================================================

elif page == "👤 Driver Analysis":

    st.title("👤 Driver Analysis")

    selected_id = st.selectbox(
        "Select Driver ID",
        risk_df["id"].tolist()
    )

    driver = risk_df[
        risk_df["id"] == selected_id
    ].iloc[0]

    st.markdown("### Driver Risk Profile")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Predicted Risk Level",
            int(driver["predicted_risk_level"])
        )

    with col2:
        st.metric(
            "Risk Probability",
            f"{driver['risk_probability']:.2f}%"
        )

    with col3:
        st.metric(
            "Anomaly Score",
            f"{driver['anomaly_score']:.2f}"
        )
    with col4:
        st.metric(
            "Overall Risk Score",
            f"{driver['overall_driver_risk_score']:.2f}"
        )

    st.markdown("---")

    st.subheader("Final Risk Level")

    st.write(f"## {driver['final_risk_level']}")

# ==================================================
# OTHER PAGES
# ==================================================
elif page == "📊 Risk Analytics":

    import plotly.express as px

    st.title("📊 Risk Analytics")

    st.caption(
        "Interactive analysis of predicted driver risk and risk intelligence scores"
    )

    # ==================================================
    # SUMMARY METRICS
    # ==================================================

    avg_risk_score = risk_df["overall_driver_risk_score"].mean()
    avg_probability = risk_df["risk_probability"].mean()
    avg_anomaly = risk_df["anomaly_score"].mean()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Average Risk Score",
            f"{avg_risk_score:.2f}"
        )

    with col2:
        st.metric(
            "Average Prediction Confidence",
            f"{avg_probability:.2f}%"
        )

    with col3:
        st.metric(
            "Average Anomaly Score",
            f"{avg_anomaly:.2f}"
        )

    st.markdown("---")

    # ==================================================
    # FINAL RISK LEVEL DISTRIBUTION
    # ==================================================

    st.subheader("🎯 Driver Risk Distribution")

    risk_distribution = (
        risk_df["final_risk_level"]
        .value_counts()
        .reindex(
            ["Low", "Medium", "High", "Critical"]
        )
        .fillna(0)
        .astype(int)
        .reset_index()
    )

    risk_distribution.columns = [
        "Risk Level",
        "Driver Count"
    ]

    fig_risk = px.bar(
        risk_distribution,
        x="Risk Level",
        y="Driver Count",
        text="Driver Count",
        title="Final Driver Risk Level Distribution"
    )

    fig_risk.update_traces(
        textposition="outside"
    )

    fig_risk.update_layout(
        height=450,
        xaxis_title="Final Risk Level",
        yaxis_title="Number of Drivers",
        showlegend=False
    )

    st.plotly_chart(
        fig_risk,
        use_container_width=True
    )

    st.markdown("---")

    # ==================================================
    # OVERALL RISK SCORE
    # ==================================================

    st.subheader("📈 Overall Driver Risk Score")

    sorted_risk_scores = (
        risk_df[
            [
                "id",
                "overall_driver_risk_score"
            ]
        ]
        .sort_values(
            "overall_driver_risk_score"
        )
        .reset_index(drop=True)
    )

    sorted_risk_scores["Driver Number"] = (
        sorted_risk_scores.index + 1
    )

    fig_score = px.line(
        sorted_risk_scores,
        x="Driver Number",
        y="overall_driver_risk_score",
        title="Driver Risk Score Distribution"
    )

    fig_score.update_layout(
        height=450,
        xaxis_title="Drivers",
        yaxis_title="Overall Risk Score",
        showlegend=False
    )

    st.plotly_chart(
        fig_score,
        use_container_width=True
    )

    st.markdown("---")

    # ==================================================
    # MODEL PREDICTION CONFIDENCE
    # ==================================================

    st.subheader("🤖 Model Prediction Confidence")

    sorted_probability = (
        risk_df[
            [
                "id",
                "risk_probability"
            ]
        ]
        .sort_values(
            "risk_probability"
        )
        .reset_index(drop=True)
    )

    sorted_probability["Driver Number"] = (
        sorted_probability.index + 1
    )

    fig_probability = px.line(
        sorted_probability,
        x="Driver Number",
        y="risk_probability",
        title="Model Prediction Confidence Distribution"
    )

    fig_probability.update_layout(
        height=450,
        xaxis_title="Drivers",
        yaxis_title="Prediction Confidence (%)",
        showlegend=False
    )

    st.plotly_chart(
        fig_probability,
        use_container_width=True
    )

    st.info(
        "Prediction Confidence represents the probability assigned by "
        "the Random Forest model to its predicted risk class."
    )
# ==================================================
# ANOMALY DETECTION
# ==================================================

elif page == "🚨 Anomaly Detection":

    st.title("🚨 Anomaly Detection")

    st.caption(
        "Autoencoder-based detection of unusual driver behavior "
        "using reconstruction error"
    )

    # ==================================================
    # ANOMALY CALCULATIONS
    # ==================================================

    anomaly_threshold = ANOMALY_THRESHOLD
    max_training_error = MAX_ERROR

    reconstruction_error = (
        risk_df["anomaly_score"] / 100
    ) * max_training_error

    anomaly_status = reconstruction_error.apply(
        lambda x: "Anomalous"
        if x > anomaly_threshold
        else "Normal"
    )

    anomalous_count = (
        anomaly_status == "Anomalous"
    ).sum()

    normal_count = (
        anomaly_status == "Normal"
    ).sum()

    anomaly_rate = (
        anomalous_count / len(risk_df)
    ) * 100

    max_anomaly_score = risk_df[
        "anomaly_score"
    ].max()

    # ==================================================
    # SUMMARY METRICS
    # ==================================================

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Anomalous Drivers",
            f"{anomalous_count:,}"
        )

    with col2:
        st.metric(
            "Normal Drivers",
            f"{normal_count:,}"
        )

    with col3:
        st.metric(
            "Anomaly Rate",
            f"{anomaly_rate:.2f}%"
        )

    with col4:
        st.metric(
            "Maximum Anomaly Score",
            f"{max_anomaly_score:.2f}"
        )

    st.markdown("---")

    # ==================================================
    # AUTOENCODER THRESHOLD INFORMATION
    # ==================================================

    st.subheader("⚙️ Anomaly Detection Configuration")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Anomaly Threshold",
            f"{anomaly_threshold:.4f}"
        )

    with col2:
        st.metric(
            "Maximum Training Error",
            f"{max_training_error:.4f}"
        )

    st.markdown("---")

    # ==================================================
    # ANOMALY STATUS DISTRIBUTION
    # ==================================================

    st.subheader("🎯 Anomaly Status Distribution")

    status_distribution = (
        anomaly_status
        .value_counts()
        .reindex(["Normal", "Anomalous"])
        .fillna(0)
        .astype(int)
    )

    st.bar_chart(status_distribution)

    st.markdown("---")

    # ==================================================
    # ANOMALY SCORE DISTRIBUTION
    # ==================================================

    st.subheader("📈 Anomaly Score Distribution")

    sorted_anomaly_scores = (
        risk_df["anomaly_score"]
        .sort_values()
        .reset_index(drop=True)
    )

    st.line_chart(
        sorted_anomaly_scores
    )

    st.markdown("---")

    # ==================================================
    # TOP ANOMALOUS DRIVERS
    # ==================================================

    st.subheader("🚨 Top 20 Anomalous Drivers")

    top_anomalies = (
        risk_df[
            [
                "id",
                "anomaly_score",
                "overall_driver_risk_score",
                "final_risk_level"
            ]
        ]
        .sort_values(
            "anomaly_score",
            ascending=False
        )
        .head(20)
        .reset_index(drop=True)
    )

    st.table(top_anomalies)


    st.markdown("---")

    st.info(
        "Anomalous drivers are identified using the Autoencoder "
        "reconstruction-error threshold derived from normal driving data."
    )

elif page == "🧠 Risk Intelligence":

    st.title("🧠 Risk Intelligence")
    st.caption(
        "Integrated driver risk intelligence from ML prediction and anomaly detection"
    )

    # ==============================
    # SUMMARY METRICS
    # ==============================

    critical_count = (
        risk_df["final_risk_level"] == "Critical"
    ).sum()

    high_count = (
        risk_df["final_risk_level"] == "High"
    ).sum()

    medium_count = (
        risk_df["final_risk_level"] == "Medium"
    ).sum()

    low_count = (
        risk_df["final_risk_level"] == "Low"
    ).sum()

    average_risk = risk_df["overall_driver_risk_score"].mean()
    average_probability = risk_df["risk_probability"].mean()
    average_anomaly = risk_df["anomaly_score"].mean()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Critical Risk", f"{critical_count:,}")

    with col2:
        st.metric("High Risk", f"{high_count:,}")

    with col3:
        st.metric("Average Risk Score", f"{average_risk:.2f}")

    with col4:
        st.metric("Average Anomaly Score", f"{average_anomaly:.2f}")

    st.markdown("---")

    # ==============================
    # RISK INTELLIGENCE FLOW
    # ==============================

    st.subheader("🔄 Risk Intelligence Pipeline")

    flow_col1, flow_col2, flow_col3, flow_col4, flow_col5 = st.columns(5)

    with flow_col1:
        st.info("🤖 ML Prediction")

    with flow_col2:
        st.info("📊 Risk Probability")

    with flow_col3:
        st.info("🚨 Anomaly Score")

    with flow_col4:
        st.info("🎯 Overall Risk Score")

    with flow_col5:
        st.info("⚠️ Final Risk Level")

    st.markdown("---")

    # ==============================
    # FINAL RISK DISTRIBUTION
    # ==============================

    st.subheader("🎯 Final Risk Level Distribution")

    risk_distribution = (
        risk_df["final_risk_level"]
        .value_counts()
        .reindex(
            ["Low", "Medium", "High", "Critical"]
        )
        .fillna(0)
        .astype(int)
    )

    st.bar_chart(risk_distribution)

    st.markdown("---")

    # ==============================
    # RISK SCORE ANALYSIS
    # ==============================

    st.subheader("📈 Overall Driver Risk Score")

    st.line_chart(
        risk_df["overall_driver_risk_score"]
        .sort_values()
        .reset_index(drop=True)
    )

    st.markdown("---")

    # ==============================
    # HIGH-RISK DRIVER INTELLIGENCE
    # ==============================

    st.subheader("🚨 High-Risk Driver Intelligence")

    high_risk_drivers = (
        risk_df[
            risk_df["final_risk_level"].isin(["High", "Critical"])
        ][
            [
                "id",
                "predicted_risk_level",
                "risk_probability",
                "anomaly_score",
                "overall_driver_risk_score",
                "final_risk_level"
            ]
        ]
        .sort_values(
            "overall_driver_risk_score",
            ascending=False
        )
        .head(20)
        .reset_index(drop=True)
    )

    st.dataframe(
        high_risk_drivers,
        use_container_width=True
    )

    st.markdown("---")

    # ==============================
    # RISK LEVEL COUNTS
    # ==============================

    st.subheader("📋 Risk Level Summary")

    summary_df = pd.DataFrame({
        "Risk Level": ["Low", "Medium", "High", "Critical"],
        "Driver Count": [
            low_count,
            medium_count,
            high_count,
            critical_count
        ]
    })

    st.dataframe(
        summary_df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Overall Driver Risk Score combines predicted risk severity, "
        "risk probability, and Autoencoder anomaly score."
    )

elif page == "🔮 New Driver Prediction":

    st.title("🔮 New Driver Prediction")
    st.caption(
        "Enter driving, vehicle, driver, and environmental conditions "
        "to generate a risk intelligence assessment"
    )

    # ==============================
    # INPUT FORM
    # ==============================

    with st.form("driver_prediction_form"):

        st.subheader("🚗 Driving & Vehicle Parameters")

        col1, col2, col3 = st.columns(3)

        with col1:
            speed = st.number_input(
                "Speed (km/h)",
                min_value=0.0,
                max_value=200.0,
                value=60.0,
                step=1.0
            )

            rpm = st.number_input(
                "RPM",
                min_value=0.0,
                max_value=10000.0,
                value=2000.0,
                step=100.0
            )

            acceleration = st.number_input(
                "Acceleration",
                min_value=-20.0,
                max_value=20.0,
                value=0.0,
                step=0.1
            )

        with col2:
            throttle_position = st.number_input(
                "Throttle Position (%)",
                min_value=0.0,
                max_value=100.0,
                value=40.0,
                step=1.0
            )

            engine_temperature = st.number_input(
                "Engine Temperature",
                min_value=0.0,
                max_value=150.0,
                value=90.0,
                step=1.0
            )

            engine_load_value = st.number_input(
                "Engine Load Value (%)",
                min_value=0.0,
                max_value=100.0,
                value=50.0,
                step=1.0
            )

        with col3:
            design_speed = st.number_input(
                "Design Speed (km/h)",
                min_value=1.0,
                max_value=200.0,
                value=80.0,
                step=1.0
            )

            observation_hour = st.number_input(
                "Observation Hour",
                min_value=0,
                max_value=23,
                value=12,
                step=1
            )

            current_weather = st.selectbox(
                "Current Weather",
                options=[1, 2, 3, 4],
                index=1
            )

        st.markdown("---")

        st.subheader("👤 Driver & Environmental Parameters")

        col1, col2, col3 = st.columns(3)

        with col1:
            heart_rate = st.number_input(
                "Heart Rate",
                min_value=40.0,
                max_value=200.0,
                value=80.0,
                step=1.0
            )

        with col2:
            visibility = st.number_input(
                "Visibility",
                min_value=0.0,
                max_value=20.0,
                value=8.0,
                step=0.1
            )

        with col3:
            precipitation = st.number_input(
                "Precipitation",
                min_value=0.0,
                max_value=50.0,
                value=1.0,
                step=0.1
            )

        col1, col2 = st.columns(2)

        with col1:
            accidents_onsite = st.number_input(
                "Accidents Onsite",
                min_value=0,
                max_value=20,
                value=0,
                step=1
            )

        with col2:
            accidents_time = st.number_input(
                "Accidents Time",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=1.0
            )

        submitted = st.form_submit_button(
            "🔮 Analyze Driver Risk",
            use_container_width=True
        )

    # ==============================
    # INPUT ANALYSIS
    # ==============================
    if submitted:

        # ====================================================
        # CREATE RAW INPUT DATAFRAME
        # ====================================================

        input_data = {
            "speed": speed,
            "rpm": rpm,
            "acceleration": acceleration,
            "throttle_position": throttle_position,
            "engine_temperature": engine_temperature,
            "engine_load_value": engine_load_value,
            "heart_rate": heart_rate,
            "current_weather": current_weather,
            "visibility": visibility,
            "precipitation": precipitation,
            "observation_hour": observation_hour,
            "accidents_onsite": accidents_onsite,
            "design_speed": design_speed,
            "accidents_time": accidents_time
        }

        # ====================================================
        # ENGINEERED FEATURES
        # ====================================================

        input_df = pd.DataFrame([input_data])

        engineered_df = create_engineered_features(
            input_df
        )

        # ====================================================
        # DISPLAY ENGINEERED INDICATORS
        # ====================================================

        st.success(
            "✅ Driver inputs successfully processed"
        )

        st.subheader("📊 Engineered Risk Indicators")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Speed Excess",
                f"{engineered_df['speed_excess'].iloc[0]:.2f}"
            )

            st.metric(
                "Speed Ratio",
                f"{engineered_df['speed_ratio'].iloc[0]:.2f}"
            )

            st.metric(
                "Absolute Acceleration",
                f"{engineered_df['abs_acceleration'].iloc[0]:.2f}"
            )

        with col2:

            st.metric(
                "Engine Stress Index",
                f"{engineered_df['engine_stress_index'].iloc[0]:.2f}"
            )

            st.metric(
                "RPM / Throttle",
                f"{engineered_df['rpm_per_throttle'].iloc[0]:.2f}"
            )

            st.metric(
                "Throttle × Load",
                f"{engineered_df['throttle_load_interaction'].iloc[0]:.2f}"
            )

        with col3:

            st.metric(
                "Visibility Risk",
                f"{engineered_df['visibility_risk'].iloc[0]:.3f}"
            )

            st.metric(
                "Driver Stress",
                f"{engineered_df['heart_rate'].iloc[0]:.0f}"
            )

            st.metric(
                "Accident Exposure",
                f"{engineered_df['accident_exposure_index'].iloc[0]:.2f}"
            )

        # ====================================================
        # ACTUAL ML PREDICTION
        # ====================================================

        result = predict_driver_risk(
            input_data
        )


        st.markdown("---")

        st.subheader("🧠 ML Risk Intelligence")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Predicted Risk Level",
                result["predicted_risk_level"]
            )

        with col2:
            st.metric(
                "Risk Probability",
                f"{result['risk_probability']:.2f}%"
            )

        with col3:
            st.metric(
                "Anomaly Score",
                f"{result['anomaly_score']:.2f}"
            )

        with col4:
            st.metric(
                "Overall Risk Score",
                f"{result['overall_driver_risk_score']:.2f}"
            )
        
        st.markdown("---")

        st.subheader("🚨 Final Driver Risk")
        # ====================================================
        # FINAL DRIVER RISK
        # ====================================================

        st.success(
            f"Final Risk Level: **{result['final_risk_level']}**"
        )

        st.progress(
            result["overall_driver_risk_score"] / 100
        )

        score = result["overall_driver_risk_score"]

        if score <= 25:
            interpretation = (
                "Low-risk driving profile. Current conditions "
                "show relatively limited risk indicators."
            )
        elif score <= 50:
            interpretation = (
                "Moderate-risk driving profile. Some conditions "
                "may require increased driver attention."
            )
        elif score <= 75:
            interpretation = (
                "High-risk driving profile. Multiple risk "
                "indicators require attention."
            )
        else:
            interpretation = (
                "Critical-risk driving profile. Strong risk "
                "indicators are present."
            )

        st.info(
            f"🧠 **Risk Interpretation:** {interpretation}"
        )

        st.caption(
            f"Reconstruction Error: "
            f"{result['reconstruction_error']:.6f}"
        )
elif page == "💡 Explainable AI":

    st.title("💡 Explainable AI")
    st.caption(
        "Global feature importance from the trained Random Forest risk model"
    )

    # Get feature names from the trained preprocessor
    feature_names = preprocessor.get_feature_names_out()

    # Get feature importance from Random Forest
    importances = rf_model.feature_importances_

    # Create feature importance dataframe
    xai_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    # Clean preprocessing prefixes
    xai_df["Feature"] = (
        xai_df["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    # Sort by importance
    xai_df = xai_df.sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    st.subheader("🔍 Top 15 Influential Features")

    top_features = xai_df.head(15).copy()

    # Reverse order so the most important feature appears at the top
    chart_df = top_features.sort_values(
        "Importance",
        ascending=True
    )

    st.bar_chart(
        chart_df.set_index("Feature")["Importance"]
    )

    st.markdown("---")

    st.subheader("📋 Feature Importance Details")

    display_df = xai_df.head(15).copy()

    display_df["Importance (%)"] = (
        display_df["Importance"] * 100
    ).round(2)

    display_df = display_df[
        ["Feature", "Importance (%)"]
    ]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.info(
        "Feature importance shows which input features were most influential "
        "in the Random Forest model's predictions. It indicates model "
        "importance, not causal relationships."
    )
