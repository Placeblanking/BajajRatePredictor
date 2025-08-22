import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# --------------------- Load and preprocess data ---------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/data1.csv")
    df['Rate of Tab'] = df['Rate of Tab'].fillna(df['Rate of Tab'].median())
    df['Publish Date'] = pd.to_datetime(df['Publish Date'], dayfirst=True)
    # Encode Rank Label
    rank_order = ['L1','L2','L3','L4','L5']
    df['Rank Label Enc'] = df['Rank Label'].apply(lambda x: rank_order.index(x)+1 if x in rank_order else np.nan)
    return df

df = load_data()

# Keep original Product Name for trend calculations
df['Original_Product'] = df['Product Name']

# One-hot encode Product & Zone for ML
zones = ['East','West','North','South','Central','North-East']
df = pd.get_dummies(df, columns=['Product Name','Zone'], drop_first=False)
product_names = df['Original_Product'].unique().tolist()

# --------------------- Add Trend Features ---------------------
df['Publish Days'] = (df['Publish Date'] - df['Publish Date'].min()).dt.days
for z in zones:
    col_name = f'Zone_{z}'
    trend_col = f'Avg_Rate_{z}'
    df[trend_col] = 0
    mask = df[col_name]==1
    df.loc[mask, trend_col] = df[mask].groupby('Original_Product')['Rate of Tab'].transform(lambda x: x.expanding().mean())

# --------------------- Features & Target ---------------------
trend_cols = [f'Avg_Rate_{z}' for z in zones]
feature_cols = [c for c in df.columns if c not in ['Rate of Tab','Company Name','Publish Date','Rank Label','Units','Region','Original_Product']] + trend_cols
X = df[feature_cols]
y = df['Rate of Tab']

# --------------------- Train Model ---------------------
@st.cache_resource
def train_model():
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    return model

model = train_model()

# --------------------- Streamlit UI ---------------------
st.title("Bajaj Healthcare Rate of Tab Predictor")

# Product dropdown
selected_product = st.selectbox("Select Product", product_names)
zone_options = ['All Zones'] + zones
selected_zone = st.selectbox("Select Zone", zone_options)

# --------------------- Filter Function (per state rank logic) ---------------------
def filter_companies(product, zone):
    subset = df[df[f'Product Name_{product}']==1].copy()
    subset = subset[subset['Rank Label Enc'].notna()]
    
    if zone == 'All Zones':
        # Each state counted separately; keep companies with <2 occurrences per state
        def company_ok(g):
            counts = g.groupby('Region')['Rank Label Enc'].count()
            return (counts < 2).all()
        subset = subset.groupby('Company Name').filter(company_ok)
    else:
        # Specific zone selected
        zone_col = f'Zone_{zone}'
        subset = subset[subset[zone_col]==1]
        def company_ok(g):
            counts = g.groupby('Region')['Rank Label Enc'].count()
            return (counts == 2).all()
        subset = subset.groupby('Company Name').filter(company_ok)
        
    return subset

# --------------------- Numeric Rate Trend Summary ---------------------
def rate_trend_summary(product):
    summary = []
    for z in zones:
        zone_col = f'Zone_{z}'
        temp = df[(df[f'Product Name_{product}']==1) & (df[zone_col]==1)]
        if not temp.empty:
            earliest_rate = temp.sort_values('Publish Date')['Rate of Tab'].iloc[0]
            latest_rate = temp.sort_values('Publish Date')['Rate of Tab'].iloc[-1]
            trend = "↑" if latest_rate > earliest_rate else ("↓" if latest_rate < earliest_rate else "→")
            summary.append({
                'Zone': z,
                'Earliest Rate': earliest_rate,
                'Latest Rate': latest_rate,
                'Trend': trend,
                'Earliest Publish Date': temp.sort_values('Publish Date')['Publish Date'].iloc[0].date(),
                'Latest Publish Date': temp.sort_values('Publish Date')['Publish Date'].iloc[-1].date()
            })
    return pd.DataFrame(summary)

# --------------------- Prediction & Display ---------------------
if st.button("Predict Rate of Tab"):
    filtered = filter_companies(selected_product, selected_zone)
    if filtered.empty:
        st.warning("No companies meet threshold criteria.")
    else:
        # Predict
        X_input = filtered[feature_cols]
        predicted_rate = model.predict(X_input)
        avg_pred = predicted_rate.mean()
        st.success(f"Suggested Rate of Tab: {avg_pred:.2f}")
        
        # Display company table including Publish Date, Region, Rank Label
        display_cols = ['Company Name','Original_Product','Rate of Tab','Publish Date','Region','Rank Label']
        st.dataframe(filtered[display_cols])
        
        # Display numeric trend summary
        st.subheader("Rate Trend Over Time per Zone")
        trend_summary = rate_trend_summary(selected_product)
        st.table(trend_summary)
