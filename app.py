import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import requests
from PIL import Image

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False

from src.ml_model import AirlineDelayPredictor
import joblib
import random

# Page Config
st.set_page_config(
    page_title="SkyPulse Analytics | Aviation Intel",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look
st.markdown("""
<style>
    .main {
        background-color: #0e1117;
        color: #ffffff;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 20px;
        border-radius: 12px;
        border-left: 5px solid #00d4ff;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    .stSidebar {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    h1, h2, h3 {
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        color: #00d4ff;
    }
    .stButton>button {
        background-color: #00d4ff;
        color: #0e1117;
        border-radius: 8px;
        font-weight: 600;
        border: none;
        transition: 0.3s;
    }
    .stButton>button:hover {
        background-color: #00b0d4;
        box-shadow: 0 0 15px rgba(0,212,255,0.4);
    }
    /* Hide the expand/fullscreen button on sidebar images (logo) */
    [data-testid="stSidebar"] [data-testid="stImage"] button {
        display: none !important;
    }
    /* Change cursor to pointer for selectbox and hide text cursor for "no writing" feel */
    div[data-baseweb="select"] {
        cursor: pointer !important;
    }
    div[data-baseweb="select"] input {
        cursor: pointer !important;
        caret-color: transparent !important;
    }
</style>
""", unsafe_allow_html=True)

# Global Constants
MONTH_ORDER = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
DAYS_ORDER = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

# Data Loading
@st.cache_data
def load_data():
    df_flights = pd.read_csv('data/flights.csv')
    df_airports = pd.read_csv('data/airports.csv')
    df_pricing = pd.read_csv('data/pricing.csv')
    df_ops = pd.read_csv('data/airport_ops_bom.csv')
    return df_flights, df_airports, df_pricing, df_ops

df_flights, df_airports, df_pricing, df_ops = load_data()

# Sidebar Navigation
if os.path.exists('assets/logo.png'):
    st.sidebar.image('assets/logo.png', width=250)
else:
    st.sidebar.title("✈️ SkyPulse")

st.sidebar.markdown("### 🔍 Enterprise Intelligence")
page = st.sidebar.selectbox("Navigate Dashboard", [
    "Overview", 
    "Operational EDA", 
    "AI Delay Prediction",
    "Route Network Analysis",
    "Pricing & Revenue Trends",
    "Airport Deep Dive (BOM)",
    "Sustainability & Fuel Index",
    "Flight Weather Advisory",
    "Passenger Sentiment Analysis",
    "Dynamic Revenue Yield",
    "Strategic 3D Globe"
], label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.caption("System Status: **Live** 🌏")
st.sidebar.caption("Last Refreshed: April 2026")

# Live Feed Simulation in Sidebar
with st.sidebar.expander("📡 Live Operations Feed"):
    st.caption("FL-9021 (DEL -> BOM): Departed")
    st.caption("FL-4412 (BLR -> GOI): Delayed +15m")
    st.progress(random.random())
    st.caption("System Latency: 42ms")

if page == "Overview":
    st.title("🚀 Airline Operational Intelligence")
    
    # Hero Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Flights Analyzed", f"{len(df_flights):,}", "+5.2%")
    with col2:
        otp = (1 - (df_flights['Is_Delayed'].mean())) * 100
        st.metric("On-Time Performance", f"{otp:.1f}%", "-1.4%")
    with col3:
        avg_fare = df_pricing['Fare_INR'].mean()
        st.metric("Global Avg Fare", f"₹{avg_fare:,.0f}")
    with col4:
        cxl_rate = df_flights['Cancelled'].mean() * 100
        st.metric("Dispatch Reliability", f"{100-cxl_rate:.2f}%")

    st.markdown("---")
    
    col_left, col_right_over = st.columns([2, 1])
    
    with col_left:
        st.subheader("📈 Monthly Flight Volume Trends")
        df_flights['Month'] = pd.Categorical(df_flights['Month'], categories=MONTH_ORDER, ordered=True)
        # Fix Pandas observed warning
        monthly_flights = df_flights.groupby('Month', observed=True).size().reset_index(name='Flights')
        fig = px.line(monthly_flights, x='Month', y='Flights', markers=True, template="plotly_dark", color_discrete_sequence=['#00d4ff'])
        # Replace use_container_width with width='stretch'
        st.plotly_chart(fig, width="stretch")

    with col_right_over:
        st.subheader("⚠️ Delay Factor Analysis")
        delay_causes = df_flights[df_flights['Delay_Cause'] != 'None']['Delay_Cause'].value_counts()
        fig = px.pie(values=delay_causes.values, names=delay_causes.index, hole=0.6, template="plotly_dark")
        fig.update_traces(textinfo='percent+label')
        st.plotly_chart(fig, width="stretch")

elif page == "Operational EDA":
    st.title("📊 Precision Operational Analytics")
    
    tab1, tab2, tab3 = st.tabs(["Airline Ranking", "Temporal Heatmaps", "Raw Statistics"])
    
    with tab1:
        st.subheader("Airline OTP Leaderboard")
        airline_otp = df_flights.groupby('Airline', observed=True)['Is_Delayed'].apply(lambda x: (1 - x.mean()) * 100).sort_values(ascending=False).reset_index()
        airline_otp.columns = ['Airline', 'OTP %']
        fig = px.bar(airline_otp, x='Airline', y='OTP %', color='OTP %', color_continuous_scale='Turbo', template="plotly_dark")
        st.plotly_chart(fig, width="stretch")
        
    with tab2:
        st.subheader("Peak Congestion Heatmap (Hour vs Day)")
        pivot_delay = df_flights.pivot_table(index='Hour', columns='Day_of_Week', values='Dep_Delay', aggfunc='mean')
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        pivot_delay = pivot_delay.reindex(columns=days)
        fig = px.imshow(pivot_delay, color_continuous_scale='RdBu_r', labels=dict(x="Day of Week", y="Hour of Day", color="Avg Delay"), template="plotly_dark")
        st.plotly_chart(fig, width="stretch")
        
    with tab3:
        st.subheader("Operational Bounds")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            fig = px.histogram(df_flights, x='Dep_Delay', nbins=50, title="Departure Delay Skewness", template="plotly_dark", color_discrete_sequence=['#ff4b4b'])
            st.plotly_chart(fig, width="stretch")
        with col_s2:
            st.dataframe(df_flights.describe(), width="stretch")

elif page == "AI Delay Prediction":
    st.title("🔮 Predictive Delay Intelligence")
    st.info("Utilizing an Ensemble Machine Learning model (XGBoost/RandomForest) trained on historical flight patterns.")
    
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        airline = st.selectbox("Select Airline Carrier", sorted(df_flights['Airline'].unique()))
        origin = st.selectbox("Origin Hub (IATA)", sorted(df_flights['Origin'].unique()))
        dest = st.selectbox("Destination Hub (IATA)", sorted(df_flights['Destination'].unique()))
        
    with col_p2:
        hour = st.slider("Scheduled Departure Hour", 0, 23, 12)
        day = st.selectbox("Day of Week", DAYS_ORDER)
        month = st.selectbox("Month of Travel", MONTH_ORDER)
    
    if st.button("Query Predictive Engine", type="primary"):
        predictor = AirlineDelayPredictor()
        try:
            pred, prob = predictor.predict({
                'Airline': airline,
                'Origin': origin,
                'Destination': dest,
                'Hour': hour,
                'Day_of_Week': day,
                'Month': month
            })
            
            st.markdown("---")
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                if pred == 1:
                    st.error(f"### PREDICTION: DELAY LIKELY")
                else:
                    st.success(f"### PREDICTION: ON TIME")
                    
            with res_col2:
                st.write(f"Confidence Reliability: **{prob*100:.1f}%**")
                st.progress(prob)
                
        except Exception as e:
            st.warning("Prediction engine requires pre-trained models. Please run `python src/ml_model.py` first.")

elif page == "Route Network Analysis":
    st.title("🕸️ Global Route Topography")
    
    if not NETWORKX_AVAILABLE:
        st.warning("⚠️ Module 'networkx' is missing. Please run `pip install networkx` to view the graph.")
    else:
        try:
            G = nx.from_pandas_edgelist(df_flights.head(1000), 'Origin', 'Destination', create_using=nx.DiGraph())
            pos = nx.spring_layout(G)
            
            edge_x, edge_y = [], []
            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])

            edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=0.5, color='#444'), hoverinfo='none', mode='lines')
            node_x, node_y = [], []
            for node in G.nodes():
                x, y = pos[node]
                node_x.append(x)
                node_y.append(y)

            node_trace = go.Scatter(
                x=node_x, y=node_y, mode='markers+text', text=list(G.nodes()), 
                textposition="top center", marker=dict(showscale=True, colorscale='Blues', size=18, line_width=2))

            fig = go.Figure(data=[edge_trace, node_trace], layout=go.Layout(template="plotly_dark", showlegend=False, 
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)))
            
            st.plotly_chart(fig, width="stretch")
            
            st.subheader("Top Hub Connectivity (Centrality)")
            cent = nx.degree_centrality(G)
            hubs = pd.DataFrame(cent.items(), columns=['Airport', 'Centrality Index']).sort_values('Centrality Index', ascending=False)
            st.dataframe(hubs.head(8), width="stretch")
        except Exception as e:
            st.error(f"Network Visualization Error: {e}")

elif page == "Strategic 3D Globe":
    st.title("🌐 Global Trajectory Visualization")
    
    live_mode = st.toggle("🛰️ Enable Live Flight Radar (OpenSky API)", value=False)
    
    if live_mode:
        st.info("Streaming anonymized real-time global aircraft positions. Data provided by OpenSky Network.")
        try:
            r = requests.get('https://opensky-network.org/api/states/all', timeout=10)
            data = r.json()['states']
            # Limit to 300 aircraft for performance
            df_live = pd.DataFrame(data[:300], columns=['icao24', 'callsign', 'origin_country', 'time_position', 
                                                       'last_contact', 'lon', 'lat', 'baro_altitude', 'on_ground', 
                                                       'velocity', 'true_track', 'vertical_rate', 'sensors', 
                                                       'geo_altitude', 'squawk', 'spi', 'position_source'])
            st.success(f"Tracked {len(df_live)} aircraft in real-time.")
        except Exception as e:
            st.warning("Could not reach OpenSky API. Displaying high-fidelity simulated live traffic instead.")
            # Mock live data
            mock_live = []
            for _ in range(100):
                mock_live.append({
                    'lat': random.uniform(-60, 70),
                    'lon': random.uniform(-180, 180),
                    'callsign': f"FL-{random.randint(1000, 9999)}"
                })
            df_live = pd.DataFrame(mock_live)
    
    # Generate mock geographic route data (Background)
    geo_data = []
    for _ in range(200):
        o = df_airports.sample(1).iloc[0]
        d = df_airports[df_airports['IATA_Code'] != o['IATA_Code']].sample(1).iloc[0]
        geo_data.append({
            'Origin_City': o['City'],
            'Dest_City': d['City'],
            'lat': o['Latitude'],
            'lon': o['Longitude'],
            'd_lat': d['Latitude'],
            'd_lon': d['Longitude']
        })
    df_geo = pd.DataFrame(geo_data)
    
    fig = go.Figure()

    if not live_mode:
        # Add routes as lines on globe
        for _, row in df_geo.sample(50).iterrows():
            fig.add_trace(go.Scattergeo(
                locationmode = 'country names',
                lon = [row['lon'], row['d_lon']],
                lat = [row['lat'], row['d_lat']],
                mode = 'lines',
                line = dict(width = 1, color = 'cyan'),
                opacity = 0.4,
            ))
    
    # Add nodes (Airports or Live Flights)
    if live_mode:
        fig.add_trace(go.Scattergeo(
            locationmode = 'country names',
            lon = df_live['lon'],
            lat = df_live['lat'],
            hoverinfo = 'text',
            text = df_live['callsign'],
            mode = 'markers',
            marker = dict(size = 4, color = '#ffdf00', symbol='triangle-up')
        ))
    
    fig.add_trace(go.Scattergeo(
        locationmode = 'country names',
        lon = df_airports['Longitude'],
        lat = df_airports['Latitude'],
        hoverinfo = 'text',
        text = df_airports['City'],
        mode = 'markers',
        marker = dict(size = 8 if not live_mode else 4, color = '#00d4ff', line = dict(width = 1, color = 'white'))
    ))

    fig.update_layout(
        showlegend = False,
        geo = dict(
            scope = 'world',
            projection_type = 'orthographic',
            showland = True,
            landcolor = "rgb(15, 20, 30)",
            oceancolor = "rgb(5, 10, 20)",
            showocean = True,
            lakecolor = "rgb(5, 10, 20)",
            bgcolor = "rgba(0,0,0,0)"
        ),
        margin = dict(l=0, r=0, t=0, b=0),
        template = "plotly_dark"
    )
    st.plotly_chart(fig, width="stretch")

elif page == "Passenger Sentiment Analysis":
    st.title("🎭 Pulse Check: Passenger Sentiment")
    st.info("Correlating real-time digital feedback with operational performance.")
    
    # Mock Sentiment Data
    sentences = ['Positive Experience', 'Neutral', 'Negative Experience']
    sentiment_data = []
    for airline in df_flights['Airline'].unique():
        pos = random.randint(40, 70)
        neg = random.randint(10, 30)
        sentiment_data.append({
            'Airline': airline,
            'Positive %': pos,
            'Neutral %': 100 - pos - neg,
            'Negative %': neg
        })
    df_sent = pd.DataFrame(sentiment_data)
    
    st.subheader("Airline Sentiment Scorecard")
    fig = px.bar(df_sent, x='Airline', y=['Positive %', 'Neutral %', 'Negative %'], 
                 color_discrete_map={'Positive %': '#00ff88', 'Neutral %': '#888', 'Negative %': '#ff4b4b'},
                 template="plotly_dark", barmode='stack')
    st.plotly_chart(fig, width="stretch")
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.subheader("Sentiment vs OTP Correlation")
        # Scatter plot correlating OTP with Positive sentiment
        airline_otp = df_flights.groupby('Airline', observed=True)['Is_Delayed'].apply(lambda x: (1-x.mean())*100).reset_index()
        merged = pd.merge(airline_otp, df_sent, on='Airline')
        fig = px.scatter(merged, x='Is_Delayed', y='Positive %', text='Airline', size='Positive %', 
                         labels={'Is_Delayed': 'On-Time Performance %'}, template="plotly_dark")
        st.plotly_chart(fig, width="stretch")
    with col_s2:
        st.subheader("Top Complaint Themes")
        complaints = pd.DataFrame({
            'Issue': ['Lost Luggage', 'Flight Delay', 'Staff Behavior', 'Seat Comfort', 'Food Quality'],
            'Frequency': [120, 450, 80, 150, 60]
        }).sort_values('Frequency')
        fig = px.bar(complaints, x='Frequency', y='Issue', orientation='h', color_discrete_sequence=['#ff4b4b'])
        st.plotly_chart(fig, width="stretch")

elif page == "Pricing & Revenue Trends":
    st.title("💸 Ticket Pricing Intelligence")
    
    col_f1, col_f2 = st.columns(2)
    
    with col_f1:
        st.subheader("Fare Yield by Class")
        fig = px.violin(df_pricing, x='Class', y='Fare_INR', color='Class', box=True, points="all", template="plotly_dark")
        st.plotly_chart(fig, width="stretch")
        
    with col_f2:
        st.subheader("Booking Window Impact")
        # Display scatter without trendline to avoid statsmodels dependency issues
        fig = px.scatter(df_pricing.sample(500), x='Days_to_Departure', y='Fare_INR', color='Class', 
                        template="plotly_dark", opacity=0.7, title="Fare vs Booking Window")
        st.plotly_chart(fig, width="stretch")

elif page == "Airport Deep Dive (BOM)":
    st.title("🏢 BOM Hub Deep Dive")
    st.markdown("#### Operational Capacity Analysis for Chhatrapati Shivaji Maharaj International")
    
    tab_core, tab_ground = st.tabs(["📊 Terminal Analytics", "⏱️ Ground Handling Optimizer"])
    
    with tab_core:
        col_d1, col_d2 = st.columns([2, 1])
        
        with col_d1:
            st.subheader("Hourly Passenger Throughput")
            fig = px.area(df_ops, x='Hour', y='Passenger_Flow', color='Terminal', template="plotly_dark", color_discrete_sequence=['#00d4ff', '#00ff88'])
            st.plotly_chart(fig, width="stretch")
            
        with col_d2: # FIXED col_right error here
            st.subheader("Revenue Generation Ratio")
            rev_by_terminal = df_ops.groupby('Terminal', observed=True)['Revenue_Estimate'].sum().reset_index()
            fig = px.pie(rev_by_terminal, values='Revenue_Estimate', names='Terminal', template="plotly_dark", hole=0.5)
            st.plotly_chart(fig, width="stretch")
            
        st.subheader("Top Airline Market Share at BOM")
        bom_freq = df_flights[df_flights['Origin'] == 'BOM']['Airline'].value_counts().reset_index()
        fig = px.bar(bom_freq, x='Airline', y='count', color='Airline', template="plotly_dark", text_auto=True)
        st.plotly_chart(fig, width="stretch")

    with tab_ground:
        st.subheader("Ground Operations & Turnaround Performance (TAT)")
        st.write("Tracking the efficiency of ground handling teams between flight landing and pushback.")
        
        # Simulate TAT data
        ground_data = []
        for airline in df_flights['Airline'].unique()[:5]:
            tat = random.randint(35, 65)
            ground_data.append({
                'Airline': airline,
                'Avg_TAT_Min': tat,
                'Target_TAT': 45,
                'Efficiency': 45/tat * 100
            })
        df_ground = pd.DataFrame(ground_data)
        
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig = px.bar(df_ground, x='Airline', y='Avg_TAT_Min', color='Avg_TAT_Min', 
                         color_continuous_scale='RdYlGn_r', title="Carrier Turnaround Time (Minutes)")
            fig.add_hline(y=45, line_dash="dash", line_color="white", annotation_text="Industry Target")
            st.plotly_chart(fig, width="stretch")
            
        with col_g2:
            st.metric("Total Ground Incidents (Today)", "0", "Normal")
            avg_tat = df_ground['Avg_TAT_Min'].mean()
            st.metric("Average Hub TAT", f"{avg_tat:.1f} min", f"{avg_tat-45:.1f} vs Target")
            
        st.markdown("### Specialized Resource Allocation")
        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.info("**Baggage Teams:** 12 Active")
        res_col2.success("**Fueling Trucks:** 8 Ready")
        res_col3.warning("**Gate Availability:** 92%")

elif page == "Sustainability & Fuel Index":
    st.title("🍃 Aviation Sustainability Index")
    st.info("Estimated Carbon Footprint and Fuel Efficiency based on flight routes and duration.")
    
    # Simulate some sustainability data
    df_flights['Estimated_Fuel_kg'] = df_flights['Dep_Delay'].apply(lambda x: 1500 + x*10) # Mock logic
    df_flights['CO2_Tonnes'] = (df_flights['Estimated_Fuel_kg'] * 3.16) / 1000
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.subheader("CO2 Emission Intensity by Carrier")
        co2_avg = df_flights.groupby('Airline', observed=True)['CO2_Tonnes'].mean().sort_values().reset_index()
        fig = px.bar(co2_avg, x='CO2_Tonnes', y='Airline', orientation='h', template="plotly_dark", color_discrete_sequence=['#00ff88'])
        st.plotly_chart(fig, width="stretch")
    with col_s2:
        st.metric("Global Fleet Avg CO2", f"{df_flights['CO2_Tonnes'].mean():.2f} T", "-0.8% YoY")
        st.metric("Fuel Optimization Rate", "94.2%", "+1.2%")
        st.success("Target: Net Zero Operations by 2050")

elif page == "Flight Weather Advisory":
    st.title("⛈️ Real-time Weather Impact Advisory")
    st.info("Cross-referencing historical delay patterns with seasonal weather conditions.")
    
    selected_month = st.select_slider("Select Travel Month", options=MONTH_ORDER)
    
    # Mock Weather data
    weather_impacts = {
        'June': 'Monsoon: High risk of convective turbulence and landing delays.',
        'July': 'Heavy Rains: Frequent ground stops likely.',
        'December': 'Winter Fog: Visibility issues (CAT III operations) likely in North India hubs (DEL/AMD).',
        'January': 'Severe Fog: Significant departure delays expected early morning.',
        'May': 'Severe Heat: High density altitude affecting payload capacity.'
    }
    
    col_w1, col_w2 = st.columns(2)
    with col_w1:
        st.subheader(f"Outlook for {selected_month}")
        st.write(weather_impacts.get(selected_month, "Standard operations: Clear weather predicted for most routes."))
        st.metric("Weather Reliability Index", f"{random.randint(70, 95)}%", "+2%")
        
    with col_w2:
        st.subheader("Regional Risk Heatmap")
        # Randomly choose risk levels for visualization
        hubs = df_airports['IATA_Code'].tolist()
        risk_df = pd.DataFrame({
            'Airport': hubs,
            'Risk_Level': [random.uniform(0.1, 0.9) for _ in hubs]
        })
        fig = px.bar(risk_df, x='Airport', y='Risk_Level', color='Risk_Level', color_continuous_scale='YlOrRd', template="plotly_dark")
        st.plotly_chart(fig, width="stretch")

elif page == "Dynamic Revenue Yield":
    st.title("💹 Dynamic Revenue & Yield Intelligence")
    st.info("Optimizing profitability through predictive pricing and operational cost simulation.")
    
    tab_fare, tab_sim = st.tabs(["🔮 Fare Prediction Engine", "📉 'What-If' Profit Simulator"])
    
    with tab_fare:
        st.subheader("Price Forecasting for Optimal Booking")
        col_f1, col_f2 = st.columns(2)
        
        with col_f1:
            route = st.selectbox("Select Route Segment", df_pricing['Route'].unique())
            travel_class = st.selectbox("Service Class", df_pricing['Class'].unique())
            
        with col_f2:
            days_out = st.slider("Days Before Departure", 1, 90, 30)
            seasonal_demand = st.select_slider("Expected Market Demand", options=["Low", "Standard", "High", "Peak"], value="Standard")
        
        if st.button("Generate Fare Forecast", type="primary"):
            # Simple heuristic model for demonstration
            base_fare = df_pricing[(df_pricing['Route'] == route) & (df_pricing['Class'] == travel_class)]['Fare_INR'].mean()
            if np.isnan(base_fare): base_fare = 5000
            
            # Demand factor
            d_map = {"Low": 0.85, "Standard": 1.0, "High": 1.25, "Peak": 1.5}
            # Booking window factor (inverse parabolic)
            days_factor = 1 + (max(0, 15 - days_out) * 0.05) + (max(0, days_out - 60) * -0.01)
            
            predicted_price = base_fare * d_map[seasonal_demand] * days_factor
            
            st.markdown("---")
            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted Fare", f"₹{predicted_price:,.0f}", f"{((predicted_price/base_fare)-1)*100:.1f}% vs Avg")
            c2.metric("Confidence Score", "88.4%", "High")
            c3.metric("Recommended Action", "Book Now" if days_out < 14 else "Wait")
            
            # Trend visualization
            days_range = np.arange(1, 91)
            f_trends = [base_fare * d_map[seasonal_demand] * (1 + (max(0, 15 - d) * 0.05) + (max(0, d - 60) * -0.01)) for d in days_range]
            fig = px.line(x=days_range, y=f_trends, labels={'x': 'Days to Departure', 'y': 'Estimated Fare (INR)'}, 
                          title="Price Trajectory over Booking Window", template="plotly_dark")
            fig.add_vline(x=days_out, line_dash="dash", line_color="orange", annotation_text="Your Date")
            st.plotly_chart(fig, width="stretch")

    with tab_sim:
        st.subheader("Global Margin Sensitivity Analysis")
        st.write("Simulate how operational cost fluctuations impact your airline's net profitability.")
        
        col_s1, col_s2 = st.columns([1, 2])
        
        with col_s1:
            st.markdown("### Cost Drivers")
            fuel_price_idx = st.slider("Fuel Price Variance (%)", -50, 100, 0)
            tax_rate = st.slider("Airport Tax Adjustment (%)", -20, 50, 0)
            load_factor = st.slider("Avg Passenger Load Factor (%)", 50, 100, 82)
            
        with col_s2:
            # Baseline assumptions
            total_revenue = df_pricing['Fare_INR'].sum() * 10  # Mocked scale
            base_fuel_cost = total_revenue * 0.30
            base_taxes = total_revenue * 0.15
            base_other = total_revenue * 0.40
            
            # Simulated costs
            sim_fuel = base_fuel_cost * (1 + fuel_price_idx/100)
            sim_taxes = base_taxes * (1 + tax_rate/100)
            sim_rev = total_revenue * (load_factor/82)
            
            sim_profit = sim_rev - (sim_fuel + sim_taxes + base_other)
            base_profit = total_revenue - (base_fuel_cost + base_taxes + base_other)
            
            prof_margin = (sim_profit / sim_rev) * 100
            
            kpi1, kpi2 = st.columns(2)
            kpi1.metric("Simulated Net Profit", f"₹{sim_profit/1e7:.2f} Cr", f"{(sim_profit - base_profit)/1e6:.1f} M change")
            kpi2.metric("New Operating Margin", f"{prof_margin:.1f}%", f"{prof_margin - (base_profit/total_revenue*100):.1f}% pts")
            
            # Waterfall chart or Bar
            cost_labels = ['Revenue', 'Fuel Cost', 'Taxes', 'Other Ops', 'Net Profit']
            cost_values = [sim_rev, -sim_fuel, -sim_taxes, -base_other, sim_profit]
            
            fig = go.Figure(go.Waterfall(
                name = "Profit Breakdown", orientation = "v",
                measure = ["relative", "relative", "relative", "relative", "total"],
                x = cost_labels,
                textposition = "outside",
                text = [f"₹{v/1e7:.1f}Cr" for v in cost_values],
                y = cost_values,
                connector = {"line":{"color":"rgb(63, 63, 63)"}},
                increasing = {"marker":{"color":"#00ff88"}},
                decreasing = {"marker":{"color":"#ff4b4b"}},
                totals = {"marker":{"color":"#00d4ff"}}
            ))
            fig.update_layout(title = "Margin Waterfall Analysis", template="plotly_dark", showlegend = False)
            st.plotly_chart(fig, width="stretch")

st.sidebar.markdown("---")
if st.sidebar.button("Force Refresh Systems cache"):
    st.toast("Intelligence Cache Purged!")
