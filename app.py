import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")

@st.cache_resource
def load_assets():
    kmeans = joblib.load("models/kmeans_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    cluster_map = joblib.load("models/cluster_map.pkl")
    top_recs = joblib.load("models/top_recs.pkl")
    return kmeans, scaler, cluster_map, top_recs

kmeans, scaler, cluster_map, top_recs = load_assets()

st.sidebar.title("🛒 Navigation")
page = st.sidebar.radio("Go to", ["Home", "Clustering", "Recommendation"])

if page == "Home":
    st.title("🛒 Shopper Spectrum")
    st.markdown("### Customer Segmentation & Product Recommendations in E-Commerce")
    st.write("Use the sidebar to switch between **Customer Segmentation** (RFM K-Means) and **Product Recommendation** (Item-Based Collaborative Filtering).")

elif page == "Clustering":
    st.title("Customer Segmentation")
    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = st.number_input("Frequency (number of purchases)", min_value=1, value=5, step=1)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=10.0)

    if st.button("Predict Segment"):
        input_scaled = scaler.transform(np.log1p([[recency, frequency, monetary]]))
        cluster_id = int(kmeans.predict(input_scaled)[0])
        segment = cluster_map[cluster_id]
        st.success(f"Cluster ID: {cluster_id}")
        st.subheader(f"This customer belongs to: {segment} Shopper")

elif page == "Recommendation":
    st.title("Product Recommender")
    selected_product = st.selectbox("Enter Product Name", options=sorted(top_recs.keys()))

    if st.button("Recommend"):
        st.subheader("Recommended Products:")
        for item in top_recs[selected_product]:
            st.write(item)