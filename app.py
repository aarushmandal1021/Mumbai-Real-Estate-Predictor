import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Mumbai Real Estate Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Fixed top-right project authors
st.markdown(
    """
    <div style='position:fixed; top:10px; right:30px; background-color:#f0f2f6; padding:8px 18px; border-radius:8px; font-weight:bold; font-size:16px; box-shadow:1px 1px 5px rgba(0,0,0,0.09); z-index:9999;'>
        Project by Basim and Balwider
    </div>
    """,
    unsafe_allow_html=True
)

# --- LOAD ARTIFACTS ---
@st.cache_resource
def load_model_and_regions():
    """Loads the model pipeline and regions list."""
    pipeline = joblib.load('prediction_pipeline.joblib')
    regions = joblib.load('regions.joblib')
    return pipeline, regions

@st.cache_data
def load_data():
    """Loads and processes the CSV data."""
    df_cleaned = pd.read_csv('cleaned_mumbai_data.csv')
    avg_price_per_region = df_cleaned.groupby('region')['price_in_lakhs'].mean()
    avg_sqft_per_region = df_cleaned.groupby('region')['price_per_sqft'].mean()
    return df_cleaned, avg_price_per_region, avg_sqft_per_region

# --- Load all data at the start ---
try:
    pipeline, regions = load_model_and_regions()
    df, avg_price_per_region, avg_sqft_per_region = load_data()
except FileNotFoundError as e:
    st.error(f"Error: A required file was not found. Please check your file paths. Missing file: {e.filename}")
    # Stop the app if core files are missing
    st.stop()


# --- SESSION STATE ---
if 'prediction' not in st.session_state:
    st.session_state.prediction = None
    st.session_state.region = None

# --- SIDEBAR ---
with st.sidebar:
    st.title("🏡 Property Details")
    st.write("Enter the details of the property to get a price estimate.")

    region = st.selectbox("Region", sorted(regions), help="Select the region where the property is located.")
    bhk = st.slider("BHK (Bedrooms)", min_value=1, max_value=6, value=2, help="Number of Bedrooms, Hall, Kitchen.")
    area = st.slider("Area (in sq. ft.)", min_value=300, max_value=5000, value=1000, step=50,
                     help="Carpet area of the property.")

    if st.button("Predict Price", type="primary", use_container_width=True):
        input_data = pd.DataFrame({'area': [area], 'region': [region], 'bhk': [bhk]})
        prediction_lakhs = pipeline.predict(input_data)[0]
        st.session_state.prediction = prediction_lakhs
        st.session_state.region = region

# --- MAIN PAGE ---
st.title("Mumbai Real Estate Dashboard - A PROJECT BY BALWINDER & BASIM ✨")
st.markdown("An interactive tool to predict property prices and analyze the Mumbai real estate market.")

if st.session_state.prediction is None:
    st.info("Please enter property details in the sidebar and click 'Predict Price' to see the results.", icon="ℹ️")
else:
    # --- Pre-calculate values for all tabs ---
    prediction_lakhs = st.session_state.prediction
    predicted_price_rs = prediction_lakhs * 100000
    # 'area' is from the sidebar slider, so it's always available here
    predicted_per_sqft = predicted_price_rs / area

    pred_tab, analysis_tab, model_tab = st.tabs(["📈 **Prediction**", "📊 **Price Analysis**", "🧠 **Model Insights**"])

    with pred_tab:
        st.header(f"Estimated Value for a {bhk} BHK in {st.session_state.region}")

        col1, col2 = st.columns(2)
        with col1:
            if prediction_lakhs >= 100:
                price_display = f"₹ {prediction_lakhs / 100:.2f} Cr"
            else:
                price_display = f"₹ {prediction_lakhs:.2f} L"

            st.metric(label="Predicted Price", value=price_display)
            st.metric(label="Predicted Price per Sq Ft", value=f"₹ {predicted_per_sqft:,.0f}")

        with col2:
            avg_price = avg_price_per_region.get(st.session_state.region, 0)
            avg_sqft = avg_sqft_per_region.get(st.session_state.region, 0)

            price_diff = prediction_lakhs - avg_price
            delta_display = f"{abs(price_diff) / avg_price:.1%}" if avg_price else "N/A"
            st.metric(
                label=f"vs. Avg. in {st.session_state.region}",
                value=f"₹ {avg_price / 100:.2f} Cr" if avg_price >= 100 else f"₹ {avg_price:.2f} L",
                delta=delta_display,
                delta_color="inverse" if price_diff < 0 else "normal"
            )

            st.metric(label=f"Avg. Price per Sq Ft in {st.session_state.region}", value=f"₹ {avg_sqft:,.0f}")

    with analysis_tab:
        st.header(f"Price and Sq Ft Distribution in {st.session_state.region}")

        region_data = df[df['region'] == st.session_state.region]

        fig1 = px.histogram(
            region_data, x="price_in_lakhs", nbins=30,
            title="Distribution of Property Prices",
            labels={'price_in_lakhs': 'Price in Lakhs (₹)'}
        )
        fig1.add_vline(x=st.session_state.prediction, line_width=3, line_dash="dash", line_color="red", annotation_text="Your Prediction")
        st.plotly_chart(fig1, use_container_width=True)

        fig2 = px.histogram(
            region_data, x="price_per_sqft", nbins=30,
            title="Distribution of Per Sq Ft Price",
            labels={'price_per_sqft': 'Per Sq Ft Price (₹)'}
        )
        fig2.add_vline(x=predicted_per_sqft, line_width=3, line_dash="dash", line_color="blue", annotation_text="Your Per Sq Ft")
        st.plotly_chart(fig2, use_container_width=True)

    with model_tab:
        st.header("Key Factors Influencing Price")
        st.write("This chart shows the most important features the model considers when making predictions across all data.")

        try:
            regressor = pipeline.named_steps['regressor']
            preprocessor = pipeline.named_steps['preprocessor']

            # Get feature names from the preprocessor
            num_features = preprocessor.transformers_[0][2]
            cat_features = preprocessor.transformers_[1][1].get_feature_names_out(preprocessor.transformers_[1][2])

            all_feature_names = list(num_features) + list(cat_features)

            # Create the feature importance series
            importances = pd.Series(regressor.feature_importances_, index=all_feature_names)
            st.bar_chart(importances.sort_values(ascending=False).head(15))
        except Exception as e:
            st.error(f"Could not display feature importances. Error: {e}")