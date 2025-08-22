import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load data
@st.cache_data
def load_data():
    df = pd.read_csv("data/data1.csv")
    df['Rate of Tab'] = df['Rate of Tab'].fillna(df['Rate of Tab'].median())
    df['Publish Date'] = pd.to_datetime(df['Publish Date'], dayfirst=True)
    return df

df = load_data()

# Encode Rank Label
rank_order = ['L1','L2','L3','L4','L5']
df['Rank Label Enc'] = df['Rank Label'].apply(lambda x: rank_order.index(x)+1 if x in rank_order else np.nan)

# One-hot encode Product & Zone
product_names = df['Product Name'].unique().tolist()
zones = ['East','West','North','South','Central','North-East']
df = pd.get_dummies(df, columns=['Product Name','Zone'], drop_first=False)

# Feature columns
feature_cols = [c for c in df.columns if c not in ['Rate of Tab','Company Name','Publish Date','Rank Label','Units','Region']]
X = df[feature_cols]
y = df['Rate of Tab']

# Train model
@st.cache_resource
def train_model():
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    return model

model = train_model()

# Streamlit UI
st.title("Bajaj Healthcare Rate of Tab Predictor")

selected_product = st.selectbox("Select Product", product_names)
zone_options = ['All Zones'] + zones
selected_zone = st.selectbox("Select Zone", zone_options)

# Filter function
def filter_companies(product, selected_zone):
    subset = df[df[f'Product Name_{product}']==1].copy()
    subset = subset[subset['Rank Label Enc'].notna()]
    if selected_zone == 'All Zones':
        subset = subset.groupby('Company Name').filter(lambda x: x['Rank Label Enc'].count() < 2)
    else:
        zone_col = f'Zone_{selected_zone}'
        subset = subset[subset[zone_col] == 1]
        subset = subset.groupby('Company Name').filter(lambda x: x['Rank Label Enc'].count() == 2)
    return subset

# Predict and display
if st.button("Predict Rate of Tab"):
    filtered = filter_companies(selected_product, selected_zone)
    if filtered.empty:
        st.warning("No companies meet threshold criteria.")
    else:
        X_input = filtered[feature_cols]
        predicted_rate = model.predict(X_input)
        st.success(f"Suggested Rate of Tab: {predicted_rate.mean():.2f}")
        st.dataframe(filtered[['Company Name','Product Name','Zone_East','Zone_West','Zone_North','Zone_South','Zone_Central','Zone_North-East','Rate of Tab']])
