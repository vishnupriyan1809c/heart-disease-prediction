import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ── Load artifacts ───────────────────────────────────────────────────────────
model   = joblib.load('framingham_lr_model.pkl')
scaler  = joblib.load('framingham_scaler.pkl')
imputer = joblib.load('framingham_imputer.pkl')

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title='CHD Risk Predictor', page_icon='🫀', layout='centered')

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 760px; }

.sec-label {
    font-size: 10.5px; font-weight: 600; letter-spacing: 0.1em;
    text-transform: uppercase; color: #6B7280;
    margin-top: 1.6rem; margin-bottom: 0.5rem;
    padding-bottom: 6px; border-bottom: 1px solid #1F2937;
}
.result-high {
    background: linear-gradient(135deg, #1F0A0A 0%, #2D1111 100%);
    border: 1px solid #7F1D1D; border-radius: 14px;
    padding: 1.5rem 1.75rem; margin-top: 1.2rem;
}
.result-low {
    background: linear-gradient(135deg, #071A0F 0%, #0D2818 100%);
    border: 1px solid #14532D; border-radius: 14px;
    padding: 1.5rem 1.75rem; margin-top: 1.2rem;
}
.result-title { font-size: 20px; font-weight: 600; margin-bottom: 4px; }
.result-prob {
    font-family: 'DM Mono', monospace; font-size: 38px;
    font-weight: 500; line-height: 1.1; margin: 10px 0 6px 0;
}
.result-sub { font-size: 13px; color: #9CA3AF; margin-bottom: 14px; }
.disc {
    font-size: 12px; color: #6B7280; line-height: 1.65;
    padding-top: 12px; border-top: 1px solid #374151; margin-top: 14px;
}
.stProgress > div > div { border-radius: 99px; }
input[type=number] { font-family: 'DM Mono', monospace !important; }
.stTabs [data-baseweb="tab-list"] {
    gap: 4px; background: transparent;
    border-bottom: 1px solid #1F2937; padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    font-size: 13px; font-weight: 500;
    padding: 8px 16px; border-radius: 8px 8px 0 0; color: #6B7280;
}
.stTabs [aria-selected="true"] {
    color: #F9FAFB !important; background: #111827 !important;
}
hr { border-color: #1F2937 !important; }
#MainMenu, footer, header { visibility: hidden; }
[data-testid="metric-container"] {
    background: #111827; border: 1px solid #1F2937;
    border-radius: 10px; padding: 12px 16px;
}
</style>
""", unsafe_allow_html=True)

# ── Demo profile pools ────────────────────────────────────────────────────────
HIGH_RISK_PROFILES = [
    dict(age=64, sex='Male',   education='1 — Some high school',  current_smoker='Yes', cigs_per_day=30, bp_meds='Yes', prevalent_stroke='Yes', hypertension='Yes', diabetes='Yes', tot_chol=320, sys_bp=178, dia_bp=105, bmi=34.5, heart_rate=90, glucose=210),
    dict(age=71, sex='Male',   education='1 — Some high school',  current_smoker='Yes', cigs_per_day=40, bp_meds='Yes', prevalent_stroke='No',  hypertension='Yes', diabetes='Yes', tot_chol=305, sys_bp=185, dia_bp=112, bmi=37.2, heart_rate=96, glucose=245),
    dict(age=58, sex='Male',   education='2 — High school / GED', current_smoker='Yes', cigs_per_day=25, bp_meds='Yes', prevalent_stroke='Yes', hypertension='Yes', diabetes='No',  tot_chol=288, sys_bp=168, dia_bp=100, bmi=31.8, heart_rate=88, glucose=140),
    dict(age=66, sex='Female', education='1 — Some high school',  current_smoker='Yes', cigs_per_day=20, bp_meds='Yes', prevalent_stroke='No',  hypertension='Yes', diabetes='Yes', tot_chol=340, sys_bp=175, dia_bp=108, bmi=35.9, heart_rate=92, glucose=220),
]

# FIX 3: cigs_per_day is explicitly 0 in all low risk profiles
LOW_RISK_PROFILES = [
    dict(age=32, sex='Female', education='4 — College degree', current_smoker='No', cigs_per_day=0, bp_meds='No', prevalent_stroke='No', hypertension='No', diabetes='No', tot_chol=185, sys_bp=112, dia_bp=72,  bmi=22.1, heart_rate=65, glucose=78),
    dict(age=27, sex='Male',   education='4 — College degree', current_smoker='No', cigs_per_day=0, bp_meds='No', prevalent_stroke='No', hypertension='No', diabetes='No', tot_chol=175, sys_bp=108, dia_bp=68,  bmi=21.4, heart_rate=60, glucose=74),
    dict(age=41, sex='Female', education='3 — Some college',   current_smoker='No', cigs_per_day=0, bp_meds='No', prevalent_stroke='No', hypertension='No', diabetes='No', tot_chol=195, sys_bp=118, dia_bp=75,  bmi=23.6, heart_rate=68, glucose=82),
    dict(age=35, sex='Male',   education='4 — College degree', current_smoker='No', cigs_per_day=0, bp_meds='No', prevalent_stroke='No', hypertension='No', diabetes='No', tot_chol=188, sys_bp=115, dia_bp=70,  bmi=24.0, heart_rate=63, glucose=79),
]

# ── Session state init ────────────────────────────────────────────────────────
if 'high_idx' not in st.session_state:
    st.session_state.high_idx = 0
if 'low_idx' not in st.session_state:
    st.session_state.low_idx  = 0

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom:0.25rem;">
  <span style="font-size:28px; font-weight:600; letter-spacing:-0.5px;">🫀 CHD Risk Predictor</span>
</div>
<p style="color:#6B7280; font-size:13.5px; margin-top:2px; margin-bottom:0;">
  Framingham Heart Study &nbsp;·&nbsp; Logistic Regression &nbsp;·&nbsp; 10-Year Risk Estimation
</p>
""", unsafe_allow_html=True)

# FIX 1: About the model expander
with st.expander("ℹ️  About this model"):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy",  "67%")
    c2.metric("Recall",    "0.60")
    c3.metric("ROC-AUC",   "0.70")
    c4.metric("Trained on","4,238 pts")
    st.markdown("""
    <p style="font-size:13px; color:#9CA3AF; margin-top:10px; line-height:1.7;">
    This model is a <strong>Logistic Regression</strong> classifier trained on the
    <strong>Framingham Heart Study (1984)</strong> dataset. It predicts the 10-year
    probability of Coronary Heart Disease using 15 clinical features.<br><br>
    <strong>Recall of 0.60</strong> means it correctly identifies 60% of real CHD cases.
    <strong>ROC-AUC of 0.70</strong> indicates reasonable discriminative ability above random chance (0.5).
    The model is optimised for recall over precision — it is better to flag a healthy patient
    than to miss a real CHD case.
    </p>
    """, unsafe_allow_html=True)

st.divider()

# ── Demo profiles ─────────────────────────────────────────────────────────────
st.markdown('<p class="sec-label">Quick Demo Profiles</p>', unsafe_allow_html=True)
st.caption("Load a pre-filled patient profile. Press again to cycle through different profiles.")

col_h, col_l = st.columns(2)
with col_h:
    if st.button('⚠️  Load High Risk Patient', use_container_width=True):
        idx = st.session_state.high_idx % len(HIGH_RISK_PROFILES)
        st.session_state.update(HIGH_RISK_PROFILES[idx])
        st.session_state.high_idx += 1
with col_l:
    if st.button('✅  Load Low Risk Patient', use_container_width=True):
        idx = st.session_state.low_idx % len(LOW_RISK_PROFILES)
        st.session_state.update(LOW_RISK_PROFILES[idx])
        st.session_state.low_idx += 1

st.divider()

# ── Helper ────────────────────────────────────────────────────────────────────
def sval(key, default):
    return st.session_state.get(key, default)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(['✏️   Manual Entry', '📂   Upload CSV'])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — Manual Entry
# ════════════════════════════════════════════════════════════════════════════
with tab1:

    st.markdown('<p class="sec-label">Patient Profile</p>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1, 1.6])
    with c1:
        age = st.number_input('Age (yrs)', min_value=20, max_value=80,
                              value=int(sval('age', 45)), step=1)
    with c2:
        sex = st.selectbox('Gender', ['Female', 'Male'],
                           index=['Female','Male'].index(sval('sex','Female')))
    with c3:
        edu_opts = ['1 — Some high school','2 — High school / GED',
                    '3 — Some college','4 — College degree']
        education = st.selectbox('Education Level', edu_opts,
                                 index=edu_opts.index(sval('education','1 — Some high school')))

    c4, c5 = st.columns(2)
    with c4:
        diabetes = st.radio('Diabetes', ['No','Yes'], horizontal=True,
                            index=['No','Yes'].index(sval('diabetes','No')))
    with c5:
        hypertension = st.radio('Hypertension', ['No','Yes'], horizontal=True,
                                index=['No','Yes'].index(sval('hypertension','No')))

    st.markdown('<p class="sec-label">Smoking</p>', unsafe_allow_html=True)
    c6, c7 = st.columns(2)
    with c6:
        current_smoker = st.radio('Current Smoker', ['No','Yes'], horizontal=True,
                                  index=['No','Yes'].index(sval('current_smoker','No')))
    with c7:
        cigs_per_day = st.number_input(
            'Cigarettes Per Day',
            min_value=0, max_value=70,
            value=int(sval('cigs_per_day', 0)) if current_smoker == 'Yes' else 0,
            step=1,
            disabled=(current_smoker == 'No'),
            help='Only active when Current Smoker is Yes'
        )

    st.markdown('<p class="sec-label">Vitals</p>', unsafe_allow_html=True)
    c8, c9, c10 = st.columns(3)
    with c8:
        sys_bp   = st.number_input('Systolic BP (mmHg)',  80,  300, int(sval('sys_bp',   130)), step=1)
        dia_bp   = st.number_input('Diastolic BP (mmHg)', 40,  150, int(sval('dia_bp',    80)), step=1)
    with c9:
        tot_chol = st.number_input('Total Cholesterol',  100,  700, int(sval('tot_chol', 235)), step=1)
        glucose  = st.number_input('Glucose (mg/dL)',     40,  400, int(sval('glucose',   80)), step=1)
    with c10:
        bmi        = st.number_input('BMI', 10.0, 60.0, float(sval('bmi', 25.0)),
                                     step=0.1, format='%.1f',
                                     help='e.g. 25.0 — one decimal place')
        heart_rate = st.number_input('Heart Rate (bpm)',  40,  150, int(sval('heart_rate', 75)), step=1)

    st.markdown('<p class="sec-label">Medical History</p>', unsafe_allow_html=True)
    c11, c12 = st.columns(2)
    with c11:
        bp_meds = st.radio('On BP Medication', ['No','Yes'], horizontal=True,
                           index=['No','Yes'].index(sval('bp_meds','No')))
    with c12:
        prevalent_stroke = st.radio('History of Stroke', ['No','Yes'], horizontal=True,
                                    index=['No','Yes'].index(sval('prevalent_stroke','No')))

    st.divider()

    if st.button('🫀   Predict CHD Risk', use_container_width=True, type='primary', key='manual_btn'):

        male       = 1 if sex == 'Male' else 0
        smoker_enc = 1 if current_smoker == 'Yes' else 0
        cigs_enc   = int(cigs_per_day) if current_smoker == 'Yes' else 0
        bp_enc     = 1 if bp_meds == 'Yes' else 0
        stroke_enc = 1 if prevalent_stroke == 'Yes' else 0
        hyp_enc    = 1 if hypertension == 'Yes' else 0
        diab_enc   = 1 if diabetes == 'Yes' else 0
        edu_val    = int(education[0])

        input_df = pd.DataFrame(
            [[male, age, edu_val, smoker_enc, cigs_enc,
              bp_enc, stroke_enc, hyp_enc, diab_enc,
              tot_chol, sys_bp, dia_bp, bmi, heart_rate, glucose]],
            columns=['male','age','education','currentSmoker','cigsPerDay',
                     'BPMeds','prevalentStroke','prevalentHyp','diabetes',
                     'totChol','sysBP','diaBP','BMI','heartRate','glucose']
        )

        imputed = imputer.transform(input_df)
        scaled  = scaler.transform(imputed)
        pred    = model.predict(scaled)[0]
        prob    = model.predict_proba(scaled)[0][1] * 100

        # ── Result card ───────────────────────────────────────────────────────
        st.divider()
        st.markdown("### 📋 Result")

        if pred == 1:
            st.markdown(f"""
            <div class="result-high">
              <div class="result-title" style="color:#FCA5A5;">⚠️  High Risk</div>
              <div class="result-prob" style="color:#F87171;">{prob:.1f}%</div>
              <div class="result-sub">Estimated 10-year probability of developing Coronary Heart Disease</div>
              <div class="disc">
                <strong>Disclaimer:</strong> This result is produced by a machine learning model trained on the
                Framingham Heart Study dataset. It is intended for <strong>screening purposes only</strong> and
                does not constitute medical advice. Please consult a qualified healthcare professional
                before making any clinical decisions.
              </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-low">
              <div class="result-title" style="color:#86EFAC;">✅  Low Risk</div>
              <div class="result-prob" style="color:#4ADE80;">{prob:.1f}%</div>
              <div class="result-sub">Estimated 10-year probability of developing Coronary Heart Disease</div>
              <div class="disc">
                <strong>Disclaimer:</strong> This result is produced by a machine learning model trained on the
                Framingham Heart Study dataset. It is intended for <strong>screening purposes only</strong> and
                does not constitute medical advice. Please consult a qualified healthcare professional
                before making any clinical decisions.
              </div>
            </div>
            """, unsafe_allow_html=True)

        st.progress(min(prob / 100, 1.0))

        # FIX 1 (add-on): Feature contribution breakdown
        st.markdown('<p class="sec-label" style="margin-top:1.4rem;">Why this score — top contributing factors</p>', unsafe_allow_html=True)

        feature_names = ['Gender','Age','Education','Smoker','Cigs/Day',
                         'BP Meds','Stroke Hx','Hypertension','Diabetes',
                         'Cholesterol','Systolic BP','Diastolic BP','BMI',
                         'Heart Rate','Glucose']
        coefs      = model.coef_[0]
        scaled_row = scaled[0]
        contribs   = coefs * scaled_row
        contrib_df = pd.DataFrame({
            'Feature':      feature_names,
            'Contribution': contribs
        }).reindex(pd.Series(contribs).abs().sort_values(ascending=False).index)
        contrib_df = contrib_df.head(6).reset_index(drop=True)
        contrib_df['Direction'] = contrib_df['Contribution'].apply(
            lambda x: '🔴 Increases risk' if x > 0 else '🟢 Decreases risk'
        )
        contrib_df['Impact Score'] = contrib_df['Contribution'].abs().round(3)
        contrib_df = contrib_df[['Feature', 'Impact Score', 'Direction']]
        st.dataframe(contrib_df, use_container_width=True, hide_index=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — CSV Upload
# ════════════════════════════════════════════════════════════════════════════
with tab2:

    st.markdown('<p class="sec-label">Batch Prediction</p>', unsafe_allow_html=True)
    st.markdown("Upload a CSV file with multiple patients to get predictions for all of them at once.")
    st.markdown("**Required columns:**")
    st.code("male, age, education, currentSmoker, cigsPerDay, BPMeds, prevalentStroke,\nprevalentHyp, diabetes, totChol, sysBP, diaBP, BMI, heartRate, glucose", language='text')

    uploaded_file = st.file_uploader('Choose a CSV file', type='csv', label_visibility='collapsed')

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.success(f"**{len(df)} patient records loaded.**")
        st.dataframe(df.head(5), use_container_width=True)

        if st.button('🫀   Run Batch Prediction', use_container_width=True, type='primary', key='batch_btn'):
            try:
                imputed = imputer.transform(df)
                scaled  = scaler.transform(imputed)
                preds   = model.predict(scaled)
                probs   = model.predict_proba(scaled)[:, 1] * 100

                results = df.copy()
                results['CHD Risk (%)'] = probs.round(1)
                results['Risk Level']   = ['High Risk' if p == 1 else 'Low Risk' for p in preds]

                high_count = int(sum(preds))
                low_count  = len(preds) - high_count

                st.divider()
                m1, m2, m3 = st.columns(3)
                m1.metric('Total Patients', len(df))
                m2.metric('High Risk',      high_count)
                m3.metric('Low Risk',       low_count)

                # FIX 2: Show all columns, with filter
                st.markdown('<p class="sec-label">Results — filter by risk level</p>', unsafe_allow_html=True)
                filter_opt = st.radio('Show', ['All', 'High Risk only', 'Low Risk only'], horizontal=True)

                display_df = results.copy()
                if filter_opt == 'High Risk only':
                    display_df = display_df[display_df['Risk Level'] == 'High Risk']
                elif filter_opt == 'Low Risk only':
                    display_df = display_df[display_df['Risk Level'] == 'Low Risk']

                st.dataframe(display_df, use_container_width=True)

                csv_out = results.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label='⬇️  Download Full Results as CSV',
                    data=csv_out,
                    file_name='chd_predictions.csv',
                    mime='text/csv',
                    use_container_width=True
                )

                st.markdown("""
                <p style="font-size:12px; color:#6B7280; margin-top:14px; line-height:1.65;">
                <strong>Disclaimer:</strong> These predictions are generated by a machine learning model
                trained on the Framingham Heart Study dataset. For <strong>screening purposes only</strong>.
                Consult a qualified healthcare professional before making clinical decisions.
                </p>
                """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f'❌ Error: {e}')
                st.info('Please ensure your CSV columns exactly match the required format above.')