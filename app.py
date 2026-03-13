import streamlit as st
import numpy as np
import pandas as pd
import time
import datetime
import plotly.express as px
import psutil
import shap
from models.detection_model import create_hybrid_model, compile_model, explain_prediction
from models.triage_engine import TriageEngine
from remediation.action_broker import ActionBroker

# Page config
st.set_page_config(page_title="Self-Healing Security Dashboard", layout="wide")

st.title("🛡️ Self-Healing Network Security Dashboard")
st.markdown("Live Intrusion Detection, Triage, and Autonomous Remediation")

# Initialize components (Cached to avoid re-loading)
@st.cache_resource
def init_framework():
    time_steps = 5
    features = 10
    num_classes = 10
    
    # Initialize Detection Model
    input_shape = (time_steps, features)
    model = create_hybrid_model(input_shape, num_classes)
    model = compile_model(model)
    
    # Initialize Triage Engine
    triage = TriageEngine()
    triage.train_triage_model()
    
    # Initialize Action Broker
    broker = ActionBroker()
    
    return model, triage, broker, time_steps, features

model, triage, broker, time_steps, features = init_framework()

# Initialize session state
if 'alerts' not in st.session_state:
    st.session_state.alerts = pd.DataFrame(columns=["Timestamp", "Attack Type", "Severity", "Target", "ID"])
if 'remediation_logs' not in st.session_state:
    st.session_state.remediation_logs = []
if 'ttm_values' not in st.session_state:
    st.session_state.ttm_values = []
if 'predictions' not in st.session_state:
    st.session_state.predictions = []
if 'ground_truth' not in st.session_state:
    st.session_state.ground_truth = []
if 'packet_count' not in st.session_state:
    st.session_state.packet_count = 0
if 'shap_explanations' not in st.session_state:
    st.session_state.shap_explanations = {}

# --- UI Tabs ---
tab1, tab2 = st.tabs(["Live Dashboard", "Simulation"])

with tab1:
    # Sidebar
    st.sidebar.header("System Control")
    run_engine = st.sidebar.toggle("Start/Stop Live IDS Engine", value=False)
    st.sidebar.header("System Status")
    cpu_placeholder = st.sidebar.empty()
    mem_placeholder = st.sidebar.empty()

    # Main Layout
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Live Alert Table")
        alert_table_placeholder = st.empty()

    with col2:
        st.subheader("Performance Metrics")
        acc_metric_placeholder = st.empty()
        ttm_metric_placeholder = st.empty()

    st.subheader("Security Analytics")
    analytics_col1, analytics_col2 = st.columns(2)
    with analytics_col1:
        st.subheader("Packets vs. Threats")
        threats_chart_placeholder = st.empty()
    with analytics_col2:
        st.subheader("Attack Distribution")
        dist_chart_placeholder = st.empty()

    st.subheader("🛠️ Autonomous Remediation Log")
    remediation_log_container = st.container(height=200)
    with remediation_log_container:
        remediation_log_placeholder = st.empty()

    st.subheader("XAI: Explainable AI")
    xai_col = st.container()

with tab2:
    st.header("Inject Malicious Packet Simulation")
    if st.button("Inject DDoS Packet"):
        st.info("Injecting a synthetic DDoS packet...")
        detection_start = datetime.datetime.now()
        packet = np.random.rand(1, time_steps, features) * 0.5
        packet[0, :, [8, 6, 4]] += 0.5 # Indicative of DDoS
        target_ip = "10.1.1.100"
        
        # Process through framework
        pred_probs = model.predict(packet, verbose=0)
        pred_idx = np.argmax(pred_probs[0])
        st.session_state.packet_count += 1
        st.session_state.predictions.append(pred_idx)
        st.session_state.ground_truth.append(triage.label_encoder.transform(['DoS'])[0])
        
        normal_idx = triage.label_encoder.transform(['Normal'])[0]
        if pred_idx != normal_idx:
            triage_res = triage.triage_prediction(pred_idx)
            alert_id = f"sim_{st.session_state.packet_count}"
            new_alert = {
                "Timestamp": detection_start.strftime("%H:%M:%S"),
                "Attack Type": triage_res['attack_type'],
                "Severity": triage_res['priority'],
                "Target": target_ip,
                "ID": alert_id
            }
            st.session_state.alerts = pd.concat([pd.DataFrame([new_alert]), st.session_state.alerts], ignore_index=True)
            
            action = broker.execute_policy(triage_res, target_ip, detection_start)
            if action:
                log_msg = f"[{action['timestamp']}] {action['action']} on {action['target']} due to {triage_res['priority']} severity {triage_res['attack_type']}"
                st.session_state.remediation_logs.insert(0, log_msg)
                if action['ttm_seconds']:
                    st.session_state.ttm_values.append(action['ttm_seconds'])
            
            # Generate SHAP
            background_data = np.random.rand(10, time_steps, features)
            # explain_prediction returns shap_values (list of arrays)
            shap_values = explain_prediction(model, background_data, packet, feature_names=[f"F{i}" for i in range(features)])
            # Store the SHAP values for the predicted class only to save memory and simplify UI
            if isinstance(shap_values, list):
                class_shap = shap_values[pred_idx]
            else:
                class_shap = shap_values
            st.session_state.shap_explanations[alert_id] = (class_shap, packet)
            
        st.success("DDoS packet processed. See Live Dashboard.")

# Function to update all UI components
def update_ui():
    alert_table_placeholder.dataframe(st.session_state.alerts.head(10))
    remediation_log_placeholder.text("\n".join(st.session_state.remediation_logs))
    
    accuracy = np.mean(np.array(st.session_state.predictions) == np.array(st.session_state.ground_truth)) if st.session_state.predictions else 0
    avg_ttm = np.mean(st.session_state.ttm_values) if st.session_state.ttm_values else 0
    acc_metric_placeholder.metric("Current Accuracy", f"{accuracy:.2%}")
    ttm_metric_placeholder.metric("Average TTM", f"{avg_ttm:.4f}s")

    # Charts
    normal_idx = triage.label_encoder.transform(['Normal'])[0]
    threats_count = np.sum(np.array(st.session_state.predictions) != normal_idx)
    threats_data = pd.DataFrame({'Category': ['Processed', 'Threats'], 'Count': [st.session_state.packet_count, threats_count]})
    threats_chart_placeholder.bar_chart(threats_data, x='Category', y='Count')

    if not st.session_state.alerts.empty:
        dist = st.session_state.alerts["Attack Type"].value_counts().reset_index()
        dist.columns = ['Attack Type', 'count']
        fig = px.pie(dist, values='count', names='Attack Type', title='Attack Distribution')
        dist_chart_placeholder.plotly_chart(fig, width='stretch')

    # XAI
    if not st.session_state.alerts.empty:
        with xai_col:
            selected = st.selectbox("Explain Alert:", options=st.session_state.alerts["ID"].unique())
            if selected in st.session_state.shap_explanations:
                class_shap, packet = st.session_state.shap_explanations[selected]
                st.write(f"SHAP for Alert ID: {selected}")
                st.write("Feature Importance (Mean Absolute SHAP over time steps):")
                # class_shap is (1, time_steps, features)
                importance = np.mean(np.abs(class_shap[0]), axis=0)
                st.bar_chart(pd.DataFrame({'Importance': importance}, index=[f"F{i}" for i in range(features)]))

# Main Loop
if run_engine:
    while run_engine:
        cpu_placeholder.metric("CPU", f"{psutil.cpu_percent()}%")
        mem_placeholder.metric("MEM", f"{psutil.virtual_memory().percent}%")
        
        # Sim packet
        detection_start = datetime.datetime.now()
        packet = np.random.rand(1, time_steps, features)
        target_ip = f"192.168.1.{np.random.randint(100, 200)}"
        
        pred_probs = model.predict(packet, verbose=0)
        pred_idx = np.argmax(pred_probs[0])
        st.session_state.packet_count += 1
        st.session_state.predictions.append(pred_idx)
        st.session_state.ground_truth.append(np.random.randint(0, 10))
        
        normal_idx = triage.label_encoder.transform(['Normal'])[0]
        if pred_idx != normal_idx:
            triage_res = triage.triage_prediction(pred_idx)
            alert_id = f"live_{st.session_state.packet_count}"
            new_alert = {
                "Timestamp": detection_start.strftime("%H:%M:%S"),
                "Attack Type": triage_res['attack_type'],
                "Severity": triage_res['priority'],
                "Target": target_ip,
                "ID": alert_id
            }
            st.session_state.alerts = pd.concat([pd.DataFrame([new_alert]), st.session_state.alerts], ignore_index=True)
            
            action = broker.execute_policy(triage_res, target_ip, detection_start)
            if action:
                log_msg = f"[{action['timestamp']}] {action['action']} on {action['target']} due to {triage_res['priority']} severity {triage_res['attack_type']}"
                st.session_state.remediation_logs.insert(0, log_msg)
                if action['ttm_seconds']:
                    st.session_state.ttm_values.append(action['ttm_seconds'])
        
        update_ui()
        time.sleep(1)
else:
    update_ui()
    st.info("Engine stopped. Start in sidebar.")
