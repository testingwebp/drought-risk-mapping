import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestClassifier

# Page Config
st.set_page_config(page_title="Drought Risk Dashboard", layout="wide")
st.title("🌍 Drought Risk Mapping: India (2014-2024)")

# --- 1. DATA GENERATION/LOADING ---
@st.cache_data
def load_data():
    # Synthetic data generation logic
    np.random.seed(42)
    regions = ['North', 'South', 'East', 'West', 'Central']
    data = []
    for year in range(2014, 2025):
        for region in regions:
            ppt = np.random.uniform(200, 1200)   
            pet = np.random.uniform(100, 500)    
            soil_m = np.random.uniform(10, 50)   
            tmax = np.random.uniform(25, 45)     
            d_prob = 1 / (1 + np.exp(-(0.01 * (pet - ppt) + 0.5 * (tmax - 30))))
            target = 1 if d_prob > 0.6 else 0
            data.append([year, region, ppt, pet, soil_m, tmax, target, d_prob])
    return pd.DataFrame(data, columns=['Year', 'Region', 'Precipitation', 'PET', 'SoilMoisture', 'Tmax', 'Drought', 'Prob'])

df = load_data()

# --- 2. SIDEBAR FILTERS ---
st.sidebar.header("Filter Analytics")
selected_year = st.sidebar.slider("Select Year", 2014, 2024, 2024)
region_filter = st.sidebar.multiselect("Select Regions", df['Region'].unique(), default=df['Region'].unique())

filtered_df = df[(df['Year'] == selected_year) & (df['Region'].isin(region_filter))]

# --- 3. DASHBOARD LAYOUT ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("📍 Drought Risk Classification")
    # Risk calculation
    avg_risk = filtered_df.groupby('Region')['Prob'].mean().reset_index()
    fig_map = px.bar(avg_risk, x='Region', y='Prob', color='Prob', 
                     color_continuous_scale='Reds', title="Relative Probability by Region")
    st.plotly_chart(fig_map, use_container_width=True)

with col2:
    st.subheader("📈 Annual Occurrence Trend")
    trend = df.groupby('Year')['Drought'].sum().reset_index()
    fig_line = px.line(trend, x='Year', y='Drought', markers=True, title="Total Drought Events Over Time")
    st.plotly_chart(fig_line, use_container_width=True)

# --- 4. DATA EXPORT ---
st.divider()
st.subheader("📊 Raw Data Analysis")
st.dataframe(filtered_df, use_container_width=True)

@st.cache_data
def convert_df(df):
    return df.to_csv(index=False).encode('utf-8')

csv = convert_df(df)
st.download_button("Download Full Dataset (CSV)", data=csv, file_name='drought_risk_india.csv', mime='text/csv')
