import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

# Set page configuration
st.set_page_config(
    page_title="Grand Cru Analytics",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Advanced Custom CSS for Premium Glassmorphism Look
st.markdown("""
<style>
    /* Import Premium Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Montserrat:wght@300;400;500;600&display=swap');

    /* Global Background - Dark Wine Aesthetic */
    .stApp {
        background-color: #0a0a0a;
        background-image: linear-gradient(rgba(10, 10, 10, 0.85), rgba(10, 10, 10, 0.95)), 
                          url("https://images.unsplash.com/photo-1506377247377-2a5b3b417ebb?ixlib=rb-4.0.3&auto=format&fit=crop&w=2070&q=80");
        background-size: cover;
        background-attachment: fixed;
        background-position: center;
        font-family: 'Montserrat', sans-serif;
        color: #e0e0e0;
    }

    /* Hide standard headers */
    header {visibility: hidden;}
    footer {visibility: hidden;}

    /* Typography */
    h1, h2, h3 {
        font-family: 'Cinzel', serif !important;
        color: #D4AF37 !important; /* Premium Gold */
        text-shadow: 0 2px 4px rgba(0,0,0,0.5);
    }
    
    p, span, label, div {
        color: #e0e0e0 !important;
    }

    /* Glassmorphism Cards */
    .glass-card {
        background: rgba(25, 10, 15, 0.4);
        backdrop-filter: blur(15px);
        -webkit-backdrop-filter: blur(15px);
        border: 1px solid rgba(212, 175, 55, 0.15);
        border-radius: 16px;
        padding: 30px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
        margin-bottom: 20px;
        transition: transform 0.3s ease, border-color 0.3s ease;
    }
    .glass-card:hover {
        border-color: rgba(212, 175, 55, 0.5);
        transform: translateY(-2px);
    }

    /* Header Section */
    .hero-section {
        text-align: center;
        padding: 50px 0 40px 0;
        animation: fadeInDown 1s ease-out;
    }
    .hero-title {
        font-size: 4.5rem;
        font-weight: 700;
        margin-bottom: 10px;
        background: linear-gradient(to right, #D4AF37, #FFF8D6, #D4AF37);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 1.2rem;
        font-weight: 300;
        letter-spacing: 3px;
        color: #aaaaaa !important;
        text-transform: uppercase;
    }

    /* Custom Button */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #722F37 0%, #4a1922 100%);
        color: #D4AF37 !important;
        font-family: 'Cinzel', serif;
        font-size: 1.2rem;
        font-weight: 600;
        padding: 16px 0;
        border: 1px solid rgba(212, 175, 55, 0.4);
        border-radius: 8px;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        box-shadow: 0 4px 15px rgba(0,0,0,0.5);
    }
    .stButton>button:hover {
        background: linear-gradient(135deg, #8a3842 0%, #5e202b 100%);
        border-color: #D4AF37;
        box-shadow: 0 0 20px rgba(212, 175, 55, 0.3);
        transform: scale(1.02);
    }

    /* Score Display */
    .score-circle {
        position: relative;
        width: 220px;
        height: 220px;
        margin: 0 auto 20px auto;
        border-radius: 50%;
        background: conic-gradient(from 0deg, #722F37, #D4AF37, #722F37);
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 0 30px rgba(212, 175, 55, 0.2);
        animation: pulse 2s infinite alternate;
    }
    .score-inner {
        width: 200px;
        height: 200px;
        background: #120a0d;
        border-radius: 50%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
    }
    .score-text {
        font-family: 'Cinzel', serif;
        font-size: 4.5rem;
        font-weight: 700;
        color: #fff;
        line-height: 1;
        text-shadow: 0 0 10px rgba(212, 175, 55, 0.5);
    }
    
    /* Animations */
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes pulse {
        0% { box-shadow: 0 0 20px rgba(114, 47, 55, 0.4); }
        100% { box-shadow: 0 0 40px rgba(212, 175, 55, 0.6); }
    }

    /* Slider Styling - Refined for visibility */
    .stSlider label {
        font-family: 'Montserrat', sans-serif !important;
        font-weight: 500 !important;
        letter-spacing: 1px !important;
        color: #D4AF37 !important;
    }
    
    /* Divider */
    hr {
        border: 0;
        height: 1px;
        background-image: linear-gradient(to right, rgba(0, 0, 0, 0), rgba(212, 175, 55, 0.5), rgba(0, 0, 0, 0));
        margin: 30px 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    model_path = 'wine_model.pkl'
    scaler_path = 'wine_scaler.pkl'
    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        return model, scaler
    else:
        return None, None

def plot_radar_chart(input_data):
    # Dark themed radar chart
    means = {
        'fixed acidity': 8.3, 'volatile acidity': 0.5, 'citric acid': 0.27,
        'residual sugar': 2.5, 'chlorides': 0.08, 'free sulfur dioxide': 15.0,
        'total sulfur dioxide': 46.0, 'density': 0.996, 'pH': 3.3,
        'sulphates': 0.65, 'alcohol': 10.4
    }
    
    labels = ['Acidity', 'Sugar', 'Chlorides', 'Sulfur', 'Density', 'pH', 'Alcohol']
    
    def norm(key, agg=False):
        if not agg:
            return min(input_data[key] / means[key], 2.0)
        else:
            return min(np.mean([input_data[k] / means[k] for k in key]), 2.0)

    input_vals = [
        norm(['fixed acidity', 'volatile acidity', 'citric acid'], agg=True),
        norm('residual sugar'),
        norm('chlorides'),
        norm(['free sulfur dioxide', 'total sulfur dioxide'], agg=True),
        norm('density'),
        norm('pH'),
        norm('alcohol')
    ]
    
    input_vals += input_vals[:1]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    
    # Transparent background for dark theme
    fig.patch.set_alpha(0.0)
    ax.set_facecolor('none')
    
    # Grid styling
    ax.spines['polar'].set_color((212/255, 175/255, 55/255, 0.3))
    ax.grid(color=(1, 1, 1, 0.1))
    
    # Plot inputs
    ax.plot(angles, input_vals, color='#D4AF37', linewidth=2, linestyle='solid')
    ax.fill(angles, input_vals, color='#D4AF37', alpha=0.3)
    
    # Plot average line
    ax.plot(angles, [1.0]*len(angles), color=(1, 1, 1, 0.4), linewidth=1.5, linestyle='--')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=11, color='#e0e0e0', weight='500')
    ax.set_yticklabels([])
    
    plt.tight_layout()
    return fig

def main():
    # Hero Section
    st.markdown("""
    <div class="hero-section">
        <div class="hero-title">GRAND CRU ANALYTICS</div>
        <div class="hero-subtitle">Algorithmic Sommelier & Quality Prediction</div>
    </div>
    """, unsafe_allow_html=True)

    model, scaler = load_models()
    if model is None or scaler is None:
        st.error("Model or scaler not found. Please run the training notebook first.")
        st.stop()

    # Main Layout
    col_input, spacer, col_result = st.columns([13, 1, 9])

    with col_input:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("<h3>Laboratory Parameters</h3>", unsafe_allow_html=True)
        st.markdown("<p style='font-size:0.9rem; color:#aaa!important;'>Dial in the precise physicochemical properties of your vintage to evaluate its potential quality score against historically rated wines.</p>", unsafe_allow_html=True)
        
        st.markdown("<hr>", unsafe_allow_html=True)
        
        # Tabs for better organization
        tab1, tab2, tab3 = st.tabs(["🏛️ Core Profile", "🧪 Sulfur & Salts", "⚖️ Balance & Density"])
        
        with tab1:
            st.markdown("<br>", unsafe_allow_html=True)
            fixed_acidity = st.slider("Fixed Acidity (Tartaric Acid - g/dm³)", 4.0, 16.0, 8.3)
            volatile_acidity = st.slider("Volatile Acidity (Acetic Acid - g/dm³)", 0.1, 2.0, 0.5)
            citric_acid = st.slider("Citric Acid (g/dm³)", 0.0, 1.0, 0.27)
            pH = st.slider("pH Level", 2.7, 4.0, 3.3)

        with tab2:
            st.markdown("<br>", unsafe_allow_html=True)
            free_sulfur_dioxide = st.slider("Free Sulfur Dioxide (mg/dm³)", 1.0, 72.0, 15.0)
            total_sulfur_dioxide = st.slider("Total Sulfur Dioxide (mg/dm³)", 6.0, 289.0, 46.0)
            sulphates = st.slider("Sulphates (Potassium Sulphate - g/dm³)", 0.3, 2.0, 0.65)
            chlorides = st.slider("Chlorides (Sodium Chloride - g/dm³)", 0.01, 0.6, 0.08)

        with tab3:
            st.markdown("<br>", unsafe_allow_html=True)
            residual_sugar = st.slider("Residual Sugar (g/dm³)", 0.5, 15.5, 2.5)
            alcohol = st.slider("Alcohol Content (% vol.)", 8.0, 15.0, 10.4)
            density = st.slider("Density (g/cm³)", 0.990, 1.004, 0.996)

        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        analyze_btn = st.button("EVALUATE VINTAGE ✦")

    with col_result:
        st.markdown('<div class="glass-card" style="min-height: 650px;">', unsafe_allow_html=True)
        st.markdown("<h3 style='text-align: center;'>Prediction Engine</h3>", unsafe_allow_html=True)
        
        input_data = {
            'fixed acidity': fixed_acidity,
            'volatile acidity': volatile_acidity,
            'citric acid': citric_acid,
            'residual sugar': residual_sugar,
            'chlorides': chlorides,
            'free sulfur dioxide': free_sulfur_dioxide,
            'total sulfur dioxide': total_sulfur_dioxide,
            'density': density,
            'pH': pH,
            'sulphates': sulphates,
            'alcohol': alcohol
        }

        if analyze_btn:
            df_input = pd.DataFrame([input_data])
            with st.spinner("Decanting data..."):
                scaled_input = scaler.transform(df_input)
                prediction = model.predict(scaled_input)[0]
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Premium Score Display
            st.markdown(f"""
            <div class="score-circle">
                <div class="score-inner">
                    <div class="score-text">{prediction:.1f}</div>
                    <div style="color: #D4AF37; font-size: 0.9rem; letter-spacing: 2px;">SCORE</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Judgment Badge
            if prediction >= 7:
                st.markdown("<div style='text-align:center; padding: 10px; background: rgba(212,175,55,0.1); border: 1px solid #D4AF37; border-radius: 8px; color: #D4AF37; font-weight: 600; letter-spacing: 1px;'>🌟 EXCEPTIONAL RESERVE</div>", unsafe_allow_html=True)
            elif prediction >= 5.5:
                st.markdown("<div style='text-align:center; padding: 10px; background: rgba(255,255,255,0.05); border: 1px solid #888; border-radius: 8px; color: #ccc; font-weight: 600; letter-spacing: 1px;'>🍷 CLASSIQUE VINTAGE</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div style='text-align:center; padding: 10px; background: rgba(255,0,0,0.1); border: 1px solid #a33; border-radius: 8px; color: #f88; font-weight: 600; letter-spacing: 1px;'>⚠️ TABLE WINE</div>", unsafe_allow_html=True)
                
            st.markdown("<hr>", unsafe_allow_html=True)
            
            # Radar Chart
            st.markdown("<p style='text-align: center; color: #aaa; font-size: 0.85rem; font-style: italic;'>Sensory Analysis Map vs. Historical Average (Dashed)</p>", unsafe_allow_html=True)
            fig = plot_radar_chart(input_data)
            st.pyplot(fig)
            
        else:
            st.markdown("""
            <div style='text-align: center; padding: 80px 20px; opacity: 0.5;'>
                <div style='font-size: 5rem; margin-bottom: 20px; color: #D4AF37;'>✦</div>
                <p style='font-family: "Cinzel", serif; font-size: 1.2rem; color: #D4AF37;'>Awaiting Configuration</p>
                <p style='font-size: 0.9rem;'>Set the laboratory parameters and execute the evaluation to forecast quality.</p>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == '__main__':
    main()
