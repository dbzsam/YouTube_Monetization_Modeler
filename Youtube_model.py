import streamlit as st
import pandas as pd
import joblib


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load("D:/Youtube Content Modeler/Results/youtube_revenue_model.pkl")
feature_columns = joblib.load("D:/Youtube Content Modeler/Results/feature_columns.pkl")

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="YouTube Monetization Modeler",
    page_icon="📺",
    layout="wide"
)

st.title("YouTube Monetization Modeler")
st.markdown(
    "Interactive business model for estimating YouTube channel revenue potential."
)

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📺 Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "📖 About Project",
        "📊 Revenue Prediction",
        "🔍 Key Findings"
    ]
)

# ============================================================
# ABOUT PROJECT PAGE
# ============================================================

if page == "📖 About Project":

    st.title("📺 YouTube Monetization Modeler")

    st.header("📖 About Project")

    st.markdown("""
    This project predicts **YouTube advertising revenue**
    using video performance, engagement, audience,
    and content-related features.

    The project follows a complete machine learning workflow:

    - Dataset Audit & Initial Findings
    - Data Cleaning
    - Exploratory Data Analysis (EDA)
    - Feature Engineering
    - Model Benchmarking
    - Model Interpretation
    - Deployment

    Five machine learning models were evaluated:

    - Linear Regression
    - Lasso Regression
    - Decision Tree
    - Random Forest
    - XGBoost

    Final deployed model is a **Scaled Lasso Regression** pipeline trained on the complete cleaned dataset..
    """)

    st.subheader("🎯 Project Objective")

    st.markdown("""
    The objective of this project is to estimate YouTube
    advertising revenue using video performance,
    engagement, audience, and content attributes.
    """)

    st.subheader("📂 Dataset Overview")

    col1, col2 = st.columns(2)

    with col2:
        st.markdown("""
        ### Dataset Summary

        - 120,000 records after cleaning
        - Target Variable: **ad_revenue_usd**
        - Multiple numerical and categorical features
        """)

    with col1:
        st.markdown("""
        ### Feature Groups

        **Performance Metrics**
        - Views
        - Likes
        - Comments
        - Watch Time

        **Channel Metrics**
        - Subscribers

        **Content Attributes**
        - Category
        - Video Length

        **Audience Information**
        - Device
        - Country
        """)

        st.info("""
        Revenue Estimation Formula

        Estimated Revenue =
        (Total Views / 1000) × CPM

        CPM varies depending on geography,
        content category, and advertiser demand.
        """)

    st.subheader("🏆 Best Model Performance")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("R² Score", "0.953")

    with c2:
        st.metric("MAE", "$3.08")

    with c3:
        st.metric("RMSE", "$13.48")

    st.subheader("💡 Key Project Insight")

    st.info("""
    Watch Time was identified as the dominant predictor
    of advertising revenue.

    When watch_time_minutes was removed from the dataset,
    all model families experienced a dramatic decline in
    predictive performance.

    This suggests that the majority of predictive signal
    originates from watch time.
    """)

# ============================================================
# REVENUE PREDICTION PAGE
# ============================================================

elif page == "📊 Revenue Prediction":

    st.title("📊 Revenue Prediction")

    st.markdown(
        "Enter video and channel metrics to estimate advertising revenue."
    )

    st.subheader("Input Features")


    views = st.number_input(
        "Views",
        min_value=0,
        value=10000
    )

    likes = st.number_input(
        "Likes",
        min_value=0,
        value=1000
    )

    comments = st.number_input(
        "Comments",
        min_value=0,
        value=250
    )

    watch_time_minutes = st.number_input(
        "Watch Time (Minutes)",
        min_value=0.0,
        value=37500.0
    )

    video_length_minutes = st.number_input(
        "Video Length (Minutes)",
        min_value=0.0,
        value=16.0
    )

    subscribers = st.number_input(
        "Subscribers",
        min_value=0,
        value=500000
    )

    engagement_rate = st.number_input(
        "Engagement Rate",
        min_value=0.0,
        value=0.11,
        step=0.01
    )


    category = st.selectbox(
        "Category",
        [
            "Education",
            "Entertainment",
            "Gaming",
            "Lifestyle",
            "Music",
            "Tech"
        ]
    )

    device = st.selectbox(
        "Device",
        [
            "Desktop",
            "Mobile",
            "TV",
            "Tablet"
        ]
    )

    country = st.selectbox(
        "Country",
        [
            "AU",
            "CA",
            "DE",
            "IN",
            "UK",
            "US"
        ]
    )


    input_data = pd.DataFrame({
        "views": [views],
        "likes": [likes],
        "comments": [comments],
        "watch_time_minutes": [watch_time_minutes],
        "video_length_minutes": [video_length_minutes],
        "subscribers": [subscribers],
        "category": [category],
        "device": [device],
        "country": [country],
        "engagement_rate": [engagement_rate]
    })


    input_encoded = pd.get_dummies(
        input_data,
        drop_first=True,
        dtype=int
    )


    input_encoded = input_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )


    if st.button("Predict Revenue"):

        prediction = model.predict(input_encoded)[0]

        st.success(
            f"Estimated Ad Revenue: ${prediction:.2f}"
        )

        st.subheader("Input Summary")

        st.dataframe(input_data)




# ============================================================
# KEY FINDINGS PAGE
# ============================================================

elif page == "🔍 Key Findings":

    st.title("🔍 Key Findings")

    st.markdown("""
    ### Dataset Audit Findings

    - Missing values were successfully imputed.
    - Duplicate records were removed.
    - Strong relationship observed between watch time and revenue.

    ### EDA Findings

    - Watch time exhibited a near-linear relationship with revenue.
    - Other variables showed weak relationships.

    ### Feature Engineering Findings

    - Watch Depth was highly redundant with Watch Time.
    - Engineered features added little independent signal.

    ### Modeling Findings

    - Linear Regression and Lasso achieved the best performance.
    - Complex ensemble models offered minimal improvement.
    - Removing Watch Time caused performance collapse across all models.

    ### Final Conclusion

    Advertising revenue is overwhelmingly driven by
    watch_time_minutes within this dataset.
    """)



