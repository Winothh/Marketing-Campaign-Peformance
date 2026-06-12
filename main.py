import pickle
import warnings
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Marketing Campaign Analytics ",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# STYLES
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; background: #F7F8FC; }
body, [data-testid="stAppViewContainer"] { background: #F7F8FC; }

[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid #E2E6F0;
}
[data-testid="stSidebar"] * { color: #1E2A3A !important; }

/* Metric cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #E2E6F0;
    border-radius: 12px;
    padding: 16px 14px;
    text-align: center;
    margin: 4px 0;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
.metric-card .label {
    font-size: 11px; color: #6B7280;
    text-transform: uppercase; letter-spacing: 0.9px;
    font-weight: 600; margin-bottom: 6px;
}
.metric-card .value { font-size: 26px; font-weight: 700; color: #111827; line-height: 1.2; }
.metric-card .sub   { font-size: 11px; color: #9CA3AF; margin-top: 4px; }

/* Model result card with accuracy + metrics */
.model-result-card {
    background: #FFFFFF;
    border: 1px solid #E2E6F0;
    border-radius: 12px;
    padding: 16px 14px;
    text-align: center;
    margin: 4px 0;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
}
.model-result-card .model-name {
    font-size: 11px; color: #6B7280;
    text-transform: uppercase; letter-spacing: 0.8px;
    font-weight: 600; margin-bottom: 6px;
}
.model-result-card .prediction {
    font-size: 24px; font-weight: 800; line-height: 1.2; margin-bottom: 6px;
}
.model-result-card .accuracy-row {
    font-size: 12px; font-weight: 600; color: #1A56DB; margin-bottom: 5px;
}
.model-result-card .metrics-row {
    display: flex; justify-content: center; gap: 8px; flex-wrap: wrap; margin-top: 4px;
}
.mini-badge {
    background: #F0F3FA; border-radius: 6px;
    padding: 2px 7px; font-size: 10px; font-weight: 600; color: #374151;
}
.metric-card.accent .value { color: #1A56DB; }
.metric-card.green  .value { color: #059669; }
.metric-card.rose   .value { color: #E11D48; }
.metric-card.violet .value { color: #7C3AED; }
.metric-card.amber  .value { color: #D97706; }

/* Prediction result box */
.pred-box {
    background: linear-gradient(135deg, #EEF2FF 0%, #E0E7FF 100%);
    border: 2px solid #1A56DB;
    border-radius: 14px;
    padding: 20px 24px;
    margin: 16px 0;
    text-align: center;
}
.pred-box .plabel { font-size: 12px; color: #4B5563; font-weight: 600;
                    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }
.pred-box .pvalue { font-size: 36px; font-weight: 800; color: #1A56DB; }
.pred-box .psub   { font-size: 12px; color: #6B7280; margin-top: 4px; }

.section-header {
    font-size: 15px; font-weight: 700; color: #111827;
    margin: 18px 0 10px 0; padding-left: 10px;
    border-left: 4px solid #1A56DB; line-height: 1.4;
}

h1 { color: #111827 !important; font-weight: 700 !important; font-size: 26px !important; }
h2 { color: #1E2A3A !important; font-weight: 600 !important; }
h3 { color: #374151 !important; }
p, span, label, div { color: #374151; }

.stTabs [data-baseweb="tab-list"] {
    background: #FFFFFF; border-radius: 8px;
    border: 1px solid #E2E6F0; padding: 4px 6px;
}
.stTabs [data-baseweb="tab"] {
    color: #6B7280 !important; font-size: 13px;
    font-weight: 500; border-radius: 6px; padding: 6px 16px;
}
.stTabs [aria-selected="true"] { background: #1A56DB !important; color: #FFFFFF !important; }

hr { border-color: #E2E6F0 !important; }
.stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD PICKLE FILES
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_pickles():
    with open('reg_models.pkl', 'rb') as f:
        R = pickle.load(f)
    with open('clf_models.pkl', 'rb') as f:
        C = pickle.load(f)
    return R, C

try:
    R, C = load_pickles()
except FileNotFoundError as e:
    st.error(f"Pickle file not found: {e}")
    st.info("Run regression_model.ipynb and classification_model.ipynb first to generate the .pkl files.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# UNPACK WHAT WE NEED FROM PICKLES
# ─────────────────────────────────────────────────────────────────────────────
df          = R.get('reg_raw_df')           # full dataframe for overview KPIs
reg_features = R['reg_features']            # list of 13 feature names
reg_target   = R['reg_target']              # 'Revenue'
reg_scaler   = R['reg_scaler']              # StandardScaler (for Linear Regression only)

# All 4 regression models
reg_linear  = R['reg_linear']
reg_rf      = R['reg_rf']
reg_gb      = R['reg_gb']
reg_xgb     = R['reg_xgb']

clf_features = C['clf_features']            # list of classification feature names
clf_scaler   = C['clf_scaler']              # StandardScaler (for all clf models)
clf_models   = C['clf_models']              # dict: name -> trained model object

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 12px 0 4px 0;">
        <div style="font-size:17px; font-weight:700; color:#111827;">Campaign Analytics</div>
        <div style="display:flex; gap:6px; margin-top:8px; align-items:center;">
            <span style="width:10px;height:10px;border-radius:50%;background:#E91E8C;display:inline-block;"></span>
            <span style="font-size:12px;color:#6B7280;font-weight:500;">Nykaa</span>
            <span style="width:10px;height:10px;border-radius:50%;background:#7B2FBE;display:inline-block;margin-left:8px;"></span>
            <span style="font-size:12px;color:#6B7280;font-weight:500;">Purplle</span>
            <span style="width:10px;height:10px;border-radius:50%;background:#FF6B35;display:inline-block;margin-left:8px;"></span>
            <span style="font-size:12px;color:#6B7280;font-weight:500;">Tira</span>
        </div>
    </div>
    <hr style="margin: 10px 0 14px 0;"/>
    """, unsafe_allow_html=True)

    page = st.radio("Navigate", ["Overview", "Regression Model", "Classification Model"],
                    label_visibility="collapsed")

    st.markdown("<hr style='margin:14px 0 10px 0;'/>", unsafe_allow_html=True)
    st.caption("v4.0  |  Beauty Industry ML Analytics")

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: metric card HTML
# ─────────────────────────────────────────────────────────────────────────────
def mcard(label, value, sub="", color="accent"):
    return f"""<div class="metric-card {color}">
        <div class="label">{label}</div>
        <div class="value">{value}</div>
        <div class="sub">{sub}</div>
    </div>"""

CHART = dict(
    paper_bgcolor="#FFFFFF", plot_bgcolor="#F7F8FC",
    font=dict(color="#374151", family="Inter, sans-serif", size=12),
    xaxis=dict(gridcolor="#E5E7EB", linecolor="#D1D5DB"),
    yaxis=dict(gridcolor="#E5E7EB", linecolor="#D1D5DB"),
    margin=dict(l=10, r=10, t=40, b=10),
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────
if page == "Overview":
    st.markdown("""
    <div style="padding: 40px 0 28px 0; text-align: center;">
        <div style="font-size:13px; font-weight:600; color:#6B7280;
                    letter-spacing:3px; text-transform:uppercase; margin-bottom:12px;">
            Beauty Industry · Campaign Analytics
        </div>
        <div style="font-size:40px; font-weight:800; color:#111827; line-height:1.2; margin-bottom:14px;">
            ML Campaign Dashboard
        </div>
        <div style="display:flex; justify-content:center; align-items:center; gap:28px; margin-bottom:36px;">
            <span style="font-size:16px; font-weight:700; color:#E91E8C;">● Nykaa</span>
            <span style="color:#D1D5DB; font-size:20px;">·</span>
            <span style="font-size:16px; font-weight:700; color:#7B2FBE;">● Purplle</span>
            <span style="color:#D1D5DB; font-size:20px;">·</span>
            <span style="font-size:16px; font-weight:700; color:#FF6B35;">● Tira</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # KPI cards from the dataset
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(mcard("Total Campaigns", f"{len(df):,}",                   "rows in dataset",        "accent"), unsafe_allow_html=True)
    c2.markdown(mcard("Avg Revenue",     f"₹{df['Revenue'].mean():,.0f}",  "per campaign",           "green"),  unsafe_allow_html=True)
    c3.markdown(mcard("Avg ROI",         f"{df['ROI'].mean():.2%}",        "across all campaigns",   "violet"), unsafe_allow_html=True)
    c4.markdown(mcard("Profitable",      f"{(df['ROI']>0).mean():.1%}",    "campaigns with ROI > 0", "amber"),  unsafe_allow_html=True)

    st.markdown("""
    <div style="text-align:center; margin-top:40px; color:#9CA3AF; font-size:13px;">
        Use the sidebar to go to <b>Regression Model</b> or <b>Classification Model</b>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: REGRESSION MODEL
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Regression Model":
    st.markdown("# Regression Model — Revenue Prediction")

    st.markdown("---")

    # ── Pre-compute regression metrics from test data (used in both tabs) ─────
    _y_test = R['reg_y_test']
    _X_test = R['reg_X_test']
    _X_sc   = reg_scaler.transform(_X_test)

    reg_perf = {}
    for _name, (_model, _use_sc) in [
        ("Linear Regression",    (reg_linear, True)),
        ("Random Forest",        (reg_rf,     False)),
        ("Gradient Boosting",    (reg_gb,     False)),
        ("XGBoost",              (reg_xgb,    False)),
    ]:
        _Xin   = _X_sc if _use_sc else _X_test
        _ypred = _model.predict(_Xin)
        reg_perf[_name] = {
            "R2":   round(r2_score(_y_test, _ypred), 4),
            "MAE":  round(mean_absolute_error(_y_test, _ypred), 2),
            "RMSE": round(np.sqrt(mean_squared_error(_y_test, _ypred)), 2),
            "MAPE": round(np.mean(np.abs((_y_test - _ypred) / (np.abs(_y_test) + 1e-9))) * 100, 2),
        }

    tab_pred, tab_metrics = st.tabs(["Predict Revenue", "Model Performance"])

    # ─── TAB 1: USER INPUT + PREDICTION ──────────────────────────────────────
    with tab_pred:
        st.markdown('<div class="section-header">Enter Feature Values</div>', unsafe_allow_html=True)
        st.caption("Fill in all the campaign details below, then click Predict Revenue.")

        # We show input fields for the 7 numeric features + 6 channel binary features
        # Get some reference values from dataset to use as defaults
        num_feats    = ['Impressions', 'Clicks', 'Leads', 'Conversions',
                        'Acquisition_Cost', 'ROI', 'Engagement_Score']
        channel_feats = ['Channel_Email', 'Channel_Facebook', 'Channel_Google',
                         'Channel_Instagram', 'Channel_WhatsApp', 'Channel_YouTube']

        col1, col2, col3 = st.columns(3)

        with col1:
            impressions      = st.number_input("Impressions",      min_value=0,    value=50000, step=1000)
            clicks           = st.number_input("Clicks",           min_value=0,    value=2500,  step=100)
            leads            = st.number_input("Leads",            min_value=0,    value=150,   step=10)

        with col2:
            conversions      = st.number_input("Conversions",      min_value=0,    value=50,    step=5)
            acquisition_cost = st.number_input("Acquisition Cost", min_value=0.0,  value=5000.0, step=100.0)
            roi              = st.number_input("ROI",              value=0.25,     step=0.01,   format="%.4f")

        with col3:
            engagement_score = st.number_input("Engagement Score", min_value=0.0,  value=65.0,  step=1.0)
            st.markdown("**Channel Used** (select one or more):")
            ch_email     = st.checkbox("Email",     value=False)
            ch_facebook  = st.checkbox("Facebook",  value=True)
            ch_google    = st.checkbox("Google",    value=False)
            ch_instagram = st.checkbox("Instagram", value=False)
            ch_whatsapp  = st.checkbox("WhatsApp",  value=False)
            ch_youtube   = st.checkbox("YouTube",   value=False)

        # Build input row in the exact same order as reg_features
        input_values = {
            'Impressions':      impressions,
            'Clicks':           clicks,
            'Leads':            leads,
            'Conversions':      conversions,
            'Acquisition_Cost': acquisition_cost,
            'ROI':              roi,
            'Engagement_Score': engagement_score,
            'Channel_Email':    int(ch_email),
            'Channel_Facebook': int(ch_facebook),
            'Channel_Google':   int(ch_google),
            'Channel_Instagram':int(ch_instagram),
            'Channel_WhatsApp': int(ch_whatsapp),
            'Channel_YouTube':  int(ch_youtube),
        }

        # Create a DataFrame with one row, columns in the right order
        input_df = pd.DataFrame([input_values])[reg_features]

        st.markdown("---")

        if st.button("Predict Revenue", type="primary"):

            # Linear Regression needs scaled input
            input_scaled = reg_scaler.transform(input_df)

            # Predict with all 4 models
            pred_linear = reg_linear.predict(input_scaled)[0]
            pred_rf     = reg_rf.predict(input_df)[0]
            pred_gb     = reg_gb.predict(input_df)[0]
            pred_xgb    = reg_xgb.predict(input_df)[0]

            reg_preds = {
                "Linear Regression": pred_linear,
                "Random Forest":     pred_rf,
                "Gradient Boosting": pred_gb,
                "XGBoost":           pred_xgb,
            }

            # ── Best Model Highlight (highest R²) — shown first, centered ──
            best_model_name = max(reg_perf, key=lambda m: reg_perf[m]["R2"])
            best_pred       = reg_preds[best_model_name]
            best_perf       = reg_perf[best_model_name]

            st.markdown('<div class="section-header" style="text-align:center;">🏆 Best Model</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div style="display:flex; justify-content:center;">
                <div class="model-result-card" style="border:2px solid #1A56DB; max-width:340px;">
                    <div class="model-name">{best_model_name}</div>
                    <div class="prediction" style="color:#1A56DB;">₹{best_pred:,.0f}</div>
                    <div style="font-size:11px;color:#6B7280;margin-bottom:6px;">Predicted Revenue (Highest R²)</div>
                    <div class="accuracy-row">R²: {best_perf['R2']*100:.2f}%</div>
                    <div class="metrics-row">
                        <span class="mini-badge">MAE: ₹{best_perf['MAE']:,.0f}</span>
                        <span class="mini-badge">RMSE: ₹{best_perf['RMSE']:,.0f}</span>
                        <span class="mini-badge">MAPE: {best_perf['MAPE']:.2f}%</span>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("---")

            st.markdown('<div class="section-header">Prediction Results — All Models</div>', unsafe_allow_html=True)

            r1, r2, r3, r4 = st.columns(4)
            for col, (mname, pred_val) in zip([r1, r2, r3, r4], reg_preds.items()):
                perf = reg_perf[mname]
                card_html = f"""
                <div class="model-result-card">
                    <div class="model-name">{mname}</div>
                    <div class="prediction" style="color:#1A56DB;">₹{pred_val:,.0f}</div>
                    <div style="font-size:11px;color:#6B7280;margin-bottom:6px;">Predicted Revenue</div>
                    <div class="accuracy-row">R²: {perf['R2']*100:.2f}%</div>
                    <div class="metrics-row">
                        <span class="mini-badge">MAE: ₹{perf['MAE']:,.0f}</span>
                        <span class="mini-badge">RMSE: ₹{perf['RMSE']:,.0f}</span>
                        <span class="mini-badge">MAPE: {perf['MAPE']:.2f}%</span>
                    </div>
                </div>"""
                col.markdown(card_html, unsafe_allow_html=True)

            # Bar chart comparing R² accuracy across models
            acc_df = pd.DataFrame({
                "Model": list(reg_perf.keys()),
                "R² Score": [v["R2"] for v in reg_perf.values()]
            })
            fig = px.bar(acc_df.sort_values("R² Score"), x="Model", y="R² Score",
                         color="Model",
                         color_discrete_sequence=["#1A56DB", "#059669", "#7C3AED", "#D97706"],
                         title="Model Accuracy Comparison (R² Score)")
            fig.update_layout(**CHART, height=350, showlegend=False, yaxis_tickformat=".2%")
            st.plotly_chart(fig, use_container_width=True)



    # ─── TAB 2: MODEL PERFORMANCE ON TEST DATA ────────────────────────────────
    with tab_metrics:
        st.markdown('<div class="section-header">Model Performance on Test Data</div>', unsafe_allow_html=True)

        results_df = pd.DataFrame([
            {"Model": n, "R² Score": v["R2"], "MAE": v["MAE"], "RMSE": v["RMSE"], "MAPE (%)": v["MAPE"]}
            for n, v in reg_perf.items()
        ])

        st.dataframe(results_df.style.background_gradient(subset=["R² Score"], cmap="Blues")
                                     .background_gradient(subset=["MAE", "RMSE", "MAPE (%)"], cmap="Reds_r"),
                     use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig_r2 = px.bar(results_df.sort_values("R² Score"), x="R² Score", y="Model",
                            orientation="h", color="R² Score",
                            color_continuous_scale="Blues", title="R² Score (higher is better)")
            fig_r2.update_layout(**CHART, height=300, showlegend=False)
            st.plotly_chart(fig_r2, use_container_width=True)

        with col2:
            fig_rmse = px.bar(results_df.sort_values("RMSE", ascending=False), x="RMSE", y="Model",
                              orientation="h", color="RMSE",
                              color_continuous_scale="Reds", title="RMSE (lower is better)")
            fig_rmse.update_layout(**CHART, height=300, showlegend=False)
            st.plotly_chart(fig_rmse, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# PAGE: CLASSIFICATION MODEL
# ─────────────────────────────────────────────────────────────────────────────
elif page == "Classification Model":
    st.markdown("# Classification Model — Profit / Loss Prediction")

    st.markdown("---")

    # ── Load model metrics directly from saved pickle results ─────────────────
    # clf_results is already computed correctly during training — no recomputation needed
    _saved = C['clf_results'].set_index('Model')

    clf_perf = {}
    for mname in clf_models.keys():
        row = _saved.loc[mname]
        clf_perf[mname] = {
            "Accuracy":  row['Accuracy'],
            "Precision": row['Precision'],
            "Recall":    row['Recall'],
            "F1":        row['F1'],
            "ROC-AUC":   row['ROC-AUC'],
        }

    # ── Build label → encoded value maps ──────────────────────────────────────
    # Both pickles use campaign_data_encoded.csv (original text columns are dropped).
    # So we read all_campaign_data_cleaned.csv directly — it sits in the same folder.
    # LabelEncoder sorts unique values alphabetically: index = encoded number.
    try:
        _orig_df = pd.read_csv('all_campaign_data_cleaned.csv')
    except FileNotFoundError:
        st.error("all_campaign_data_cleaned.csv not found. Make sure it is in the same folder as main.py.")
        st.stop()

    def get_label_map(column):
        """Returns sorted unique values — same order LabelEncoder assigns 0,1,2..."""
        return sorted(_orig_df[column].dropna().unique().tolist())

    campaign_types     = get_label_map('Campaign_Type')
    target_audiences   = get_label_map('Target_Audience')
    customer_segments  = get_label_map('Customer_Segment')
    languages          = get_label_map('Language')

    # Channel options from the Channel_Used column (multi-label)
    all_channels = sorted(
        set(ch.strip() for row in _orig_df['Channel_Used'].dropna()
            for ch in row.split(','))
    )

    tab_pred, tab_metrics = st.tabs(["Predict Outcome", "Model Performance"])

    # ─── TAB 1: USER INPUT + PREDICTION ──────────────────────────────────────
    with tab_pred:
        st.markdown('<div class="section-header">Enter Campaign Details</div>', unsafe_allow_html=True)
        st.caption("Select or type the values. Encoding is done automatically — you just fill in what you know.")

        col1, col2, col3 = st.columns(3)

        with col1:
            impressions      = st.number_input("Impressions",      min_value=0,   value=50000, step=1000)
            clicks           = st.number_input("Clicks",           min_value=0,   value=2500,  step=100)
            leads            = st.number_input("Leads",            min_value=0,   value=150,   step=10)
            conversions      = st.number_input("Conversions",      min_value=0,   value=50,    step=5)
            engagement_score = st.number_input("Engagement Score", min_value=0.0, value=65.0,  step=1.0)

        with col2:
            campaign_type    = st.selectbox("Campaign Type",    campaign_types)
            target_audience  = st.selectbox("Target Audience",  target_audiences)
            customer_segment = st.selectbox("Customer Segment", customer_segments)
            language         = st.selectbox("Language",         languages)
            duration         = st.number_input("Duration (days)", min_value=1, value=30, step=1)

        with col3:
            st.markdown("**Channel Used** (select one or more)")
            selected_channels = []
            ch_cols = st.columns(2)
            for i, ch in enumerate(all_channels):
                if ch_cols[i % 2].checkbox(ch, value=(ch == "Facebook")):
                    selected_channels.append(ch)

            month = st.number_input("Month (1–12)", min_value=1, max_value=12, value=6)
            year  = st.number_input("Year",         min_value=2020, max_value=2030, value=2024, step=1)

        st.markdown("---")

        if st.button("Predict Outcome", type="primary"):

            # ── Encode categorical inputs the same way as training ────────────
            # LabelEncoder assigns index of sorted unique values
            camp_enc   = campaign_types.index(campaign_type)
            targ_enc   = target_audiences.index(target_audience)
            seg_enc    = customer_segments.index(customer_segment)
            lang_enc   = languages.index(language)

            # Channel one-hot encoding
            channel_vals = {f"Channel_{ch}": int(ch in selected_channels) for ch in all_channels}

            # Build the input row — must match clf_features order exactly
            raw_input = {
                'Impressions':              impressions,
                'Clicks':                   clicks,
                'Leads':                    leads,
                'Conversions':              conversions,
                'Engagement_Score':         engagement_score,
                'Duration':                 duration,
                'Month':                    month,
                'Year':                     year,
                'Campaign_Type_Encoded':    camp_enc,
                'Target_Audience_Encoded':  targ_enc,
                'Customer_Segment_Encoded': seg_enc,
                'Language_Encoded':         lang_enc,
            }
            raw_input.update(channel_vals)

            # Keep only features that clf_features expects, in the right order
            input_clf_df     = pd.DataFrame([raw_input])[clf_features]
            input_clf_scaled = clf_scaler.transform(input_clf_df)

            # ── Run all 5 models, collect results first ───────────────────────
            pred_results = {}
            for mname, mobj in clf_models.items():
                prediction = mobj.predict(input_clf_scaled)[0]
                label      = "Profit" if prediction == 1 else "Loss"
                pred_color = "#059669" if prediction == 1 else "#E11D48"
                proba = mobj.predict_proba(input_clf_scaled)[0][1] if hasattr(mobj, 'predict_proba') else float(prediction)
                pred_results[mname] = {"label": label, "color": pred_color, "proba": proba}

            # ── Best Model Highlight (highest Accuracy) — shown first, centered ──
            best_clf_name = max(clf_perf, key=lambda m: clf_perf[m]["Accuracy"])
            best_clf_perf = clf_perf[best_clf_name]
            best_label    = pred_results[best_clf_name]["label"]
            best_proba    = pred_results[best_clf_name]["proba"]
            best_color    = pred_results[best_clf_name]["color"]

            st.markdown('<div class="section-header" style="text-align:center;">🏆 Best Model</div>', unsafe_allow_html=True)
            st.markdown(f"""
            <div style="display:flex; justify-content:center;">
                <div class="model-result-card" style="border:2px solid #1A56DB; max-width:340px;">
                    <div class="model-name">{best_clf_name}</div>
                    <div class="prediction" style="color:{best_color};">{best_label}</div>
                    <div style="font-size:11px;color:#6B7280;margin-bottom:6px;">Prob: {best_proba:.1%} (Highest Accuracy)</div>
                    <div class="accuracy-row">Accuracy: {best_clf_perf['Accuracy']*100:.1f}%</div>
                    <div class="metrics-row">
                        <span class="mini-badge">P: {best_clf_perf['Precision']:.2f}</span>
                        <span class="mini-badge">R: {best_clf_perf['Recall']:.2f}</span>
                        <span class="mini-badge">F1: {best_clf_perf['F1']:.2f}</span>
                        <span class="mini-badge">AUC: {best_clf_perf['ROC-AUC']:.2f}</span>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("---")

            # ── Show all 5 model results ───────────────────────────────────
            st.markdown('<div class="section-header">Prediction Results — All Models</div>', unsafe_allow_html=True)

            pred_rows = []
            result_cols = st.columns(len(clf_models))

            for i, (mname, mobj) in enumerate(clf_models.items()):
                r    = pred_results[mname]
                perf = clf_perf[mname]

                # Card: model name, prediction, accuracy, mini metric badges
                card_html = f"""
                <div class="model-result-card">
                    <div class="model-name">{mname}</div>
                    <div class="prediction" style="color:{r['color']};">{r['label']}</div>
                    <div style="font-size:11px;color:#6B7280;margin-bottom:6px;">Prob: {r['proba']:.1%}</div>
                    <div class="accuracy-row">Accuracy: {perf['Accuracy']*100:.1f}%</div>
                    <div class="metrics-row">
                        <span class="mini-badge">P: {perf['Precision']:.2f}</span>
                        <span class="mini-badge">R: {perf['Recall']:.2f}</span>
                        <span class="mini-badge">F1: {perf['F1']:.2f}</span>
                        <span class="mini-badge">AUC: {perf['ROC-AUC']:.2f}</span>
                    </div>
                </div>"""
                result_cols[i].markdown(card_html, unsafe_allow_html=True)
                pred_rows.append({"Model": mname, "Prediction": r['label'], "Profit Probability": round(r['proba'], 4)})

            # Summary bar chart
            pred_df = pd.DataFrame(pred_rows)
            fig = px.bar(pred_df, x="Model", y="Profit Probability",
                         color="Prediction",
                         color_discrete_map={"Profit": "#059669", "Loss": "#E11D48"},
                         title="Profit Probability — All Models")
            fig.add_hline(y=0.5, line_dash="dash", line_color="#9CA3AF",
                          annotation_text="Decision boundary (0.5)")
            fig.update_layout(**CHART, height=360)
            st.plotly_chart(fig, use_container_width=True)

    # ─── TAB 2: MODEL PERFORMANCE ON TEST DATA ────────────────────────────────
    with tab_metrics:
        st.markdown('<div class="section-header">Model Performance on Test Data</div>', unsafe_allow_html=True)

        clf_results_df = pd.DataFrame([
            {"Model": n, **v} for n, v in clf_perf.items()
        ])

        st.dataframe(
            clf_results_df.style.background_gradient(
                subset=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], cmap="Greens"),
            use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            fig_acc = px.bar(clf_results_df.sort_values("Accuracy"), x="Accuracy", y="Model",
                             orientation="h", color="Accuracy",
                             color_continuous_scale="Greens", title="Accuracy (higher is better)")
            fig_acc.update_layout(**CHART, height=300, showlegend=False)
            st.plotly_chart(fig_acc, use_container_width=True)

        with col2:
            fig_f1 = px.bar(clf_results_df.sort_values("F1"), x="F1", y="Model",
                            orientation="h", color="F1",
                            color_continuous_scale="Blues", title="F1 Score (higher is better)")
            fig_f1.update_layout(**CHART, height=300, showlegend=False)
            st.plotly_chart(fig_f1, use_container_width=True)

        # Confusion matrix — use saved predictions from pickle (fast, correct)
        st.markdown('<div class="section-header">Confusion Matrix</div>', unsafe_allow_html=True)
        selected_clf = st.selectbox("Select model", list(clf_models.keys()))
        y_pred_cm = C['clf_preds'][selected_clf]
        y_test_cm = C['clf_y_test']
        cm = confusion_matrix(y_test_cm, y_pred_cm)
        fig_cm = px.imshow(cm, text_auto=True,
                           x=["Pred Loss", "Pred Profit"],
                           y=["True Loss", "True Profit"],
                           color_continuous_scale="Blues",
                           title=f"Confusion Matrix — {selected_clf}")
        fig_cm.update_layout(**CHART, height=380)
        st.plotly_chart(fig_cm, use_container_width=True)