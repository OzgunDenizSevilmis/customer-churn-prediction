
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

THRESHOLD = 0.31

MODEL_PATH = (
    Path(__file__).parent
    / "models"
    / "catboost_churn_pipeline.joblib"
)


# ==================================================
# 2. MODEL LOADING
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

YES_INDEX = list(model.classes_).index("Yes")


# ==================================================
# 3. LANGUAGE SETTINGS
# ==================================================

TEXT = {
    "tr": {
        "title": "Müşteri Kaybı Tahmini",
        "subtitle": "Telekom müşterilerinin ayrılma riskini makine öğrenmesi ile analiz edin.",
        "profile": "Müşteri Bilgileri",
        "subscription": "Abonelik Bilgileri",
        "services": "Hizmet Bilgileri",
        "billing": "Fatura ve Ödeme",
        "profile_desc": "Müşterinin temel demografik bilgileri",
        "subscription_desc": "Abonelik süresi ve sözleşme detayları",
        "services_desc": "Kullanılan telefon ve internet hizmetleri",
        "billing_desc": "Fatura ve ödeme tercihleri",
        "gender": "Cinsiyet",
        "male": "Erkek",
        "female": "Kadın",
        "senior": "65 yaş ve üzeri",
        "partner": "Partner",
        "dependents": "Bakmakla yükümlü olunan kişiler",
        "yes": "Evet",
        "no": "Hayır",
        "tenure": "Müşteri süresi (ay)",
        "contract": "Sözleşme türü",
        "monthly": "Aylık",
        "one_year": "1 yıllık",
        "two_year": "2 yıllık",
        "phone": "Telefon hizmeti",
        "multiple_lines": "Birden fazla telefon hattı",
        "internet": "İnternet hizmeti",
        "dsl": "DSL",
        "fiber": "Fiber optik",
        "no_internet": "İnternet hizmeti yok",
        "security": "Çevrimiçi güvenlik",
        "backup": "Çevrimiçi yedekleme",
        "protection": "Cihaz koruması",
        "support": "Teknik destek",
        "tv": "TV yayını",
        "movies": "Film yayını",
        "paperless": "Elektronik fatura",
        "payment": "Ödeme yöntemi",
        "electronic": "Elektronik çek",
        "mailed": "Posta yoluyla çek",
        "bank": "Otomatik banka transferi",
        "credit": "Otomatik kredi kartı",
        "monthly_charges": "Aylık ücret",
        "total_charges": "Toplam ücret",
        "predict": "Churn Tahmini Yap",
        "result": "Tahmin Sonucu",
        "probability": "Ayrılma olasılığı",
        "prediction": "Risk seviyesi",
        "threshold": "Karar eşiği",
        "high": "Yüksek Risk",
        "low": "Düşük Risk",
        "high_message": "Bu müşterinin ayrılma riski yüksek görünüyor.",
        "low_message": "Bu müşterinin ayrılma riski düşük görünüyor.",
        "disclaimer": "Bu sonuç bir model tahminidir. Müşterinin kesin olarak ayrılacağı veya kalacağı anlamına gelmez.",
        "footer": "CatBoost Machine Learning Model",
        "complete": "Müşteri bilgilerini girerek tahmin oluşturabilirsiniz.",
        "no_internet_info": "İnternet hizmeti bulunmadığı için internet ek hizmetleri uygulanamaz.",
        "no_phone_info": "Telefon hizmeti bulunmadığı için ek hat seçeneği uygulanamaz."
    },

    "en": {
        "title": "Customer Churn Prediction",
        "subtitle": "Analyze telecom customer churn risk using machine learning.",
        "profile": "Customer Information",
        "subscription": "Subscription Information",
        "services": "Service Information",
        "billing": "Billing and Payment",
        "profile_desc": "Basic customer information",
        "subscription_desc": "Contract and subscription details",
        "services_desc": "Phone and internet services",
        "billing_desc": "Billing and payment preferences",
        "gender": "Gender",
        "male": "Male",
        "female": "Female",
        "senior": "Senior Citizen",
        "partner": "Partner",
        "dependents": "Dependents",
        "yes": "Yes",
        "no": "No",
        "tenure": "Customer tenure (months)",
        "contract": "Contract type",
        "monthly": "Month-to-month",
        "one_year": "One year",
        "two_year": "Two year",
        "phone": "Phone service",
        "multiple_lines": "Multiple lines",
        "internet": "Internet service",
        "dsl": "DSL",
        "fiber": "Fiber optic",
        "no_internet": "No internet service",
        "security": "Online security",
        "backup": "Online backup",
        "protection": "Device protection",
        "support": "Tech support",
        "tv": "Streaming TV",
        "movies": "Streaming movies",
        "paperless": "Paperless billing",
        "payment": "Payment method",
        "electronic": "Electronic check",
        "mailed": "Mailed check",
        "bank": "Bank transfer (automatic)",
        "credit": "Credit card (automatic)",
        "monthly_charges": "Monthly charges",
        "total_charges": "Total charges",
        "predict": "Predict Churn",
        "result": "Prediction Result",
        "probability": "Churn probability",
        "prediction": "Risk level",
        "threshold": "Decision threshold",
        "high": "High Risk",
        "low": "Low Risk",
        "high_message": "This customer appears to have a high churn risk.",
        "low_message": "This customer appears to have a low churn risk.",
        "disclaimer": "This is a model prediction, not a guarantee that the customer will leave or stay.",
        "footer": "CatBoost Machine Learning Model",
        "complete": "Enter customer information to generate a prediction.",
        "no_internet_info": "Internet add-on services are unavailable without an internet subscription.",
        "no_phone_info": "Multiple lines are unavailable without phone service."
    }
}


# ==================================================
# 4. LANGUAGE SELECTION
# ==================================================

language = st.sidebar.selectbox(
    "🌐 Language / Dil",
    ["Türkçe", "English"]
)

lang = "tr" if language == "Türkçe" else "en"

t = TEXT[lang]


# ==================================================
# 5. CUSTOM STYLE
# ==================================================

st.markdown("""
<style>

    .block-container {
        max-width: 1150px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }

    .subtitle {
        color: #9CA3AF;
        margin-bottom: 1.5rem;
        font-size: 1rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        border: 1px solid rgba(128,128,128,0.18);
        border-radius: 12px;
        padding: 18px;
    }

    div.stButton > button {
        border-radius: 9px;
        min-height: 45px;
        font-weight: 600;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px;
    }

</style>
""", unsafe_allow_html=True)


# ==================================================
# 6. HEADER
# ==================================================

st.markdown(
    f'<div class="main-title">📊 {t["title"]}</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="subtitle">{t["subtitle"]}</div>',
    unsafe_allow_html=True
)


# ==================================================
# 7. CUSTOMER INFORMATION
# ==================================================

with st.container(border=True):

    st.subheader(f"01 · {t['profile']}")
    st.caption(t["profile_desc"])

    col1, col2 = st.columns(2)

    with col1:

        gender_label = st.selectbox(
            t["gender"],
            [t["male"], t["female"]],
            key="gender"
        )

        partner_label = st.selectbox(
            t["partner"],
            [t["yes"], t["no"]],
            key="partner"
        )

    with col2:

        senior_citizen = st.selectbox(
            t["senior"],
            [0, 1],
            format_func=lambda x: (
                t["yes"] if x == 1 else t["no"]
            ),
            key="senior"
        )

        dependents_label = st.selectbox(
            t["dependents"],
            [t["yes"], t["no"]],
            key="dependents"
        )


# ==================================================
# 8. SUBSCRIPTION INFORMATION
# ==================================================

with st.container(border=True):

    st.subheader(f"02 · {t['subscription']}")
    st.caption(t["subscription_desc"])

    col1, col2 = st.columns(2)

    with col1:

        tenure = st.number_input(
            t["tenure"],
            min_value=0,
            max_value=72,
            value=12,
            key="tenure"
        )

    with col2:

        contract_label = st.selectbox(
            t["contract"],
            [t["monthly"], t["one_year"], t["two_year"]],
            key="contract"
        )


# ==================================================
# 9. SERVICE INFORMATION
# ==================================================

with st.container(border=True):

    st.subheader(f"03 · {t['services']}")
    st.caption(t["services_desc"])

    col1, col2 = st.columns(2)

    with col1:

        phone_label = st.selectbox(
            t["phone"],
            [t["yes"], t["no"]],
            key="phone"
        )

        if phone_label == t["yes"]:

            multiple_lines_label = st.selectbox(
                t["multiple_lines"],
                [t["yes"], t["no"]],
                key="multiple_lines"
            )

        else:

            multiple_lines_label = None

            st.info(t["no_phone_info"])

        internet_label = st.selectbox(
            t["internet"],
            [t["dsl"], t["fiber"], t["no_internet"]],
            key="internet"
        )

    with col2:

        if internet_label != t["no_internet"]:

            security_label = st.selectbox(
                t["security"],
                [t["yes"], t["no"]],
                key="security"
            )

            backup_label = st.selectbox(
                t["backup"],
                [t["yes"], t["no"]],
                key="backup"
            )

            protection_label = st.selectbox(
                t["protection"],
                [t["yes"], t["no"]],
                key="protection"
            )

            support_label = st.selectbox(
                t["support"],
                [t["yes"], t["no"]],
                key="support"
            )

            tv_label = st.selectbox(
                t["tv"],
                [t["yes"], t["no"]],
                key="tv"
            )

            movies_label = st.selectbox(
                t["movies"],
                [t["yes"], t["no"]],
                key="movies"
            )

        else:

            security_label = "No internet service"
            backup_label = "No internet service"
            protection_label = "No internet service"
            support_label = "No internet service"
            tv_label = "No internet service"
            movies_label = "No internet service"

            st.info(t["no_internet_info"])


# ==================================================
# 10. BILLING AND PAYMENT
# ==================================================

with st.container(border=True):

    st.subheader(f"04 · {t['billing']}")
    st.caption(t["billing_desc"])

    col1, col2 = st.columns(2)

    with col1:

        paperless_label = st.selectbox(
            t["paperless"],
            [t["yes"], t["no"]],
            key="paperless"
        )

        payment_options = [
            (t["electronic"], "Electronic check"),
            (t["mailed"], "Mailed check"),
            (t["bank"], "Bank transfer (automatic)"),
            (t["credit"], "Credit card (automatic)")
        ]

        payment_label = st.selectbox(
            t["payment"],
            [option[0] for option in payment_options],
            key="payment"
        )

    with col2:

        monthly_charges = st.number_input(
            t["monthly_charges"],
            min_value=0.0,
            value=70.0,
            step=1.0,
            key="monthly_charges"
        )

        total_charges = st.number_input(
            t["total_charges"],
            min_value=0.0,
            value=840.0,
            step=10.0,
            key="total_charges"
        )


# ==================================================
# 11. PREDICTION BUTTON
# ==================================================

st.write("")

predict_clicked = st.button(
    f"🔍 {t['predict']}",
    use_container_width=True,
    type="primary"
)


# ==================================================
# 12. PREDICTION
# ==================================================

if predict_clicked:

    # Original dataset values

    gender = (
        "Male" if gender_label == t["male"]
        else "Female"
    )

    partner = (
        "Yes" if partner_label == t["yes"]
        else "No"
    )

    dependents = (
        "Yes" if dependents_label == t["yes"]
        else "No"
    )

    contract_map = {
        t["monthly"]: "Month-to-month",
        t["one_year"]: "One year",
        t["two_year"]: "Two year"
    }

    internet_map = {
        t["dsl"]: "DSL",
        t["fiber"]: "Fiber optic",
        t["no_internet"]: "No"
    }

    payment_map = {
        option[0]: option[1]
        for option in payment_options
    }

    phone_service = (
        "Yes" if phone_label == t["yes"]
        else "No"
    )

    multiple_lines = (
        "No phone service"
        if phone_service == "No"
        else (
            "Yes" if multiple_lines_label == t["yes"]
            else "No"
        )
    )

    internet_service = internet_map[internet_label]

    def convert_yes_no(value):

        if value == t["yes"]:
            return "Yes"

        if value == t["no"]:
            return "No"

        return value

    # Prepare customer data

    customer_data = pd.DataFrame([{

        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,

        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,

        "OnlineSecurity": convert_yes_no(security_label),
        "OnlineBackup": convert_yes_no(backup_label),
        "DeviceProtection": convert_yes_no(protection_label),
        "TechSupport": convert_yes_no(support_label),
        "StreamingTV": convert_yes_no(tv_label),
        "StreamingMovies": convert_yes_no(movies_label),

        "Contract": contract_map[contract_label],
        "PaperlessBilling": convert_yes_no(paperless_label),
        "PaymentMethod": payment_map[payment_label],

        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges

    }])

    # Predict probability

    probability = model.predict_proba(
        customer_data
    )[0, YES_INDEX]

    prediction = (
        "Yes" if probability >= THRESHOLD
        else "No"
    )


    # ==================================================
    # 13. RESULTS
    # ==================================================

    st.divider()

    st.subheader(f"📈 {t['result']}")

    result_col1, result_col2 = st.columns(2)

    risk_label = (
        t["high"] if prediction == "Yes"
        else t["low"]
    )

    with result_col1:

        st.metric(
            t["probability"],
            f"%{probability * 100:.2f}"
        )

    with result_col2:

        st.metric(
            t["prediction"],
            risk_label
        )

    st.progress(float(probability))

    st.caption(
        f"{t['threshold']}: {THRESHOLD * 100:.0f}%"
    )

    if prediction == "Yes":

        st.error(f"⚠️ {t['high_message']}")

    else:

        st.success(f"✓ {t['low_message']}")

    st.info(t["disclaimer"])


# ==================================================
# 14. FOOTER
# ==================================================

st.divider()

st.caption(
    f"{t['footer']} | Threshold: {THRESHOLD:.2f}"
)
