import streamlit as st
import pandas as pd
import joblib
import google.generativeai as genai

# ======================================================
# LOAD MODEL (pipeline lengkap)
# ======================================================
model = joblib.load("model.pkl")

# ======================================================
# KONFIGURASI GEMINI
# ======================================================
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
chat_ai = genai.GenerativeModel("models/gemini-2.5-flash")

# ======================================================
# PAGE CONFIG (UI lebih cantik)
# ======================================================
st.set_page_config(
    page_title="Prediksi Harga Mobil Toyota",
    page_icon="🚗",
    layout="wide",
)
# CSS agar bubble chat rapi & tidak berantakan
st.markdown("""
<style>
.chat-message {
    padding: 10px 15px;
    border-radius: 10px;
    margin-bottom: 8px;
    max-width: 85%;
    line-height: 1.5;
    font-size: 15px;
}

.user-msg {
    background-color: #DCF8C6;
    margin-left: auto;
}

.ai-msg {
    background-color: #F1F0F0;
    margin-right: auto;
}

.chat-container {
    display: flex;
    flex-direction: column;
    gap: 6px;
}

</style>
""", unsafe_allow_html=True)

# CSS custom agar lebih cantik
st.markdown("""
    <style>
    .big-title {
        font-size: 40px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 10px;
    }
    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #888;
        margin-bottom: 30px;
    }
    .result-box {
        padding: 20px;
        background-color: #e8f0fe;
        border-radius: 10px;
        border-left: 6px solid #1a73e8;
        font-size: 20px;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

# ======================================================
# HEADER
# ======================================================
st.markdown('<div class="big-title">🚗 Prediksi Harga Mobil Toyota</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Aplikasi modern untuk memprediksi harga mobil & chat dengan AI Gemini</div>', unsafe_allow_html=True)

# ======================================================
# TAB
# ======================================================
tab1, tab2 = st.tabs(["🔮 Prediksi Harga", "💬 Chat AI Gemini"])


# ======================================================
# TAB 1 — PREDIKSI
# ======================================================
with tab1:

    st.write("### 📝 Isi Data Mobil")
    st.write("Masukkan data sesuai kondisi mobil. Aplikasi akan memprediksi harga berdasarkan model machine learning.")

    col1, col2 = st.columns(2)

    MODEL_OPTIONS = [
        ' GT86', ' Corolla', ' RAV4', ' Yaris', ' Auris', ' Aygo', ' C-HR',
        ' Prius', ' Avensis', ' Verso', ' Hilux', ' PROACE VERSO',
        ' Land Cruiser', ' Supra', ' Camry', ' Verso-S', ' IQ', ' Urban Cruiser'
    ]
    TRANSMISSION = ['Manual', 'Automatic', 'Semi-Auto', 'Other']
    FUELTYPE = ['Petrol', 'Diesel', 'Hybrid', 'Electric', 'Other']

    with col1:
        model_name = st.selectbox("🚘 Model Mobil", MODEL_OPTIONS)
        year = st.number_input("📅 Tahun", min_value=1980, max_value=2024, value=2015)
        transmission = st.selectbox("⚙️ Transmisi", TRANSMISSION)
        fuelType = st.selectbox("⛽ Jenis Bahan Bakar", FUELTYPE)

    with col2:
        mileage = st.number_input("📍 Mileage (km)", min_value=0, max_value=500000, value=50000)
        tax = st.number_input("💰 Tax (£)", min_value=0, max_value=1000, value=150)
        mpg = st.number_input("📊 MPG", min_value=0.0, max_value=200.0, value=40.0)
        engineSize = st.number_input("🔧 Engine Size (L)", min_value=0.5, max_value=6.0, value=1.6)

    center_button = st.columns([4, 2, 4])[1]
    with center_button:
        predict_btn = st.button("🔍 Prediksi Harga", use_container_width=True)

    if predict_btn:
        input_data = pd.DataFrame([{
            "model": model_name,
            "year": year,
            "transmission": transmission,
            "mileage": mileage,
            "fuelType": fuelType,
            "tax": tax,
            "mpg": mpg,
            "engineSize": engineSize
        }])

        try:
            pred_price = model.predict(input_data)[0]
            st.markdown(
                f"<div class='result-box'>💰 Estimasi Harga Mobil: <b>£{pred_price:,.2f}</b></div>",
                unsafe_allow_html=True
            )
        except Exception as e:
            st.error(f"❌ Terjadi ERROR saat prediksi: {e}")


# ======================================================
# TAB 2 — CHAT GEMINI (ENTER TO SEND + INPUT DI ATAS)
# ======================================================
with tab2:

    st.markdown("""
    <style>
    .chat-box {
        padding: 10px 15px;
        border-radius: 10px;
        margin-bottom: 10px;
        max-width: 90%;
        line-height: 1.5;
        font-size: 15px;
        white-space: pre-wrap;
    }
    .user {
        background-color: #DCF8C6;
        margin-left: auto;
    }
    .bot {
        background-color: #F1F0F0;
        margin-right: auto;
    }
    </style>
    """, unsafe_allow_html=True)

    st.write("### 🤖 Chat dengan AI Gemini")

    # History
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # ---------- FORM AGAR ENTER BISA MENGIRIM ----------
    with st.form("chat_form", clear_on_submit=True):
        user_message = st.text_input("Ketik pertanyaan kamu...", "")
        send = st.form_submit_button("Kirim ✅")

    # Jika ENTER ditekan (submit)
    if send and user_message:
        st.session_state.chat_history.append(("user", user_message))

        system_prompt = """
        Kamu adalah AI otomotif yang menjawab semua merek mobil.
        Jawaban harus singkat, rapi, dan poin-poin.
        """

        prompt = f"{system_prompt}\n\nUser: {user_message}"
        ai_reply = chat_ai.generate_content(prompt).text
        ai_reply = ai_reply.replace("•", "-")

        st.session_state.chat_history.append(("bot", ai_reply))

        st.rerun()

    # ---------- TAMPILKAN CHAT DI BAWAH INPUT ----------
    for role, msg in st.session_state.chat_history:
        css_class = "user" if role == "user" else "bot"
        st.markdown(f"<div class='chat-box {css_class}'>{msg}</div>", unsafe_allow_html=True)
