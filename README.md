# Customer Churn Prediction

[English](#english) | [Türkçe](#turkce)

<a id="english"></a>

A machine learning project that predicts customer churn in the telecommunications industry using customer demographics, subscription details, service usage, and billing information.

The project covers data preprocessing, exploratory data analysis, model development, hyperparameter optimization, model evaluation, explainability, and an interactive Streamlit application.

## Project Overview

Customer churn is a major challenge for telecommunications companies. Identifying customers who are likely to leave allows businesses to develop targeted retention strategies.

This project uses the IBM Telco Customer Churn dataset to build a binary classification model that estimates the probability of a customer leaving the service.

**Main Objectives**
- Analyze customer characteristics and churn patterns.
- Build and compare machine learning classification models.
- Optimize model parameters and classification threshold.
- Explain model predictions using SHAP.
- Develop an interactive customer churn prediction application.

## Technologies

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- CatBoost
- XGBoost
- LightGBM
- SHAP
- Jupyter Notebook
- Streamlit
- Joblib

## Dataset

The project uses the IBM Telco Customer Churn dataset.

| Property | Value |
|---|---|
| Customers | 7,043 |
| Input Features | 19 |
| Target Variable | Churn (Yes / No) |
| Problem Type | Binary Classification |

The dataset contains customer demographics, account information, subscribed services, contract types, and billing details.

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── catboost_churn_pipeline.joblib
│
├── notebooks/
│   ├── 00_environment_check.ipynb
│   ├── 01_data_inspection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_advanced_modeling.ipynb
│   └── 05_final_evaluation.ipynb
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Methodology

### 1. Data Cleaning and Inspection

- Inspected dataset dimensions, data types, and missing values.
- Converted `TotalCharges` into a numeric feature.
- Handled 11 blank `TotalCharges` values by replacing them with zero, as these records belonged to customers with zero tenure.
- Removed `customerID` from model features.
- Examined target class distribution.

### 2. Exploratory Data Analysis (EDA)

Analyzed churn patterns across:

- Customer tenure
- Contract type
- Internet service
- Payment method
- Monthly charges
- Technical support
- Online security

Visualizations and statistical summaries were used to identify patterns associated with customer churn.

### 3. Preprocessing and Feature Engineering

- Used an 80/20 stratified train-test split.
- Applied `StandardScaler` to numerical features.
- Applied `OneHotEncoder` to categorical features.
- Combined preprocessing and model training using Scikit-learn pipelines.
- Evaluated additional engineered features and retained the original feature set when experiments did not provide meaningful improvement.

### 4. Model Development and Optimization

Compared multiple classification algorithms:

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost

Also investigated class imbalance handling, hyperparameter optimization, threshold selection, and ensemble methods.

CatBoost was selected as the final model based on cross-validation performance and further parameter comparisons.

### 5. Model Evaluation and Explainability

The final model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision

Additional evaluation techniques included:

- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- SHAP Feature Importance
- SHAP Summary Analysis

## Final Model

**Selected Algorithm:** CatBoost Classifier

| Parameter | Value |
|---|---:|
| Iterations | 300 |
| Depth | 4 |
| Learning Rate | 0.05 |
| L2 Leaf Regularization | 1 |
| Random Seed | 42 |
| Class Weights | None |
| Classification Threshold | 0.31 |

The final model uses the original 19 input features and an integrated preprocessing pipeline.

## Final Test Results

The following metrics were obtained on the holdout test set using a classification threshold of 0.31.

| Metric | Score |
|---|---:|
| Accuracy | 76.22% |
| Precision | 53.71% |
| Recall | 75.40% |
| F1-score | 62.74% |
| ROC-AUC | 0.8433 |
| Average Precision | 0.6585 |

### Confusion Matrix

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 792 | 243 |
| Actual Yes | 92 | 282 |

The selected threshold prioritizes identifying customers who are likely to churn, resulting in higher recall at the cost of additional false positives.

**Evaluation Note:** The holdout test set had also been used in an earlier Logistic Regression evaluation during experimentation. Therefore, these results should not be interpreted as a completely untouched independent test estimate.

## SHAP Explainability

SHAP analysis was used to understand how input features influence model predictions.

The most influential features included:

1. Customer tenure
2. Month-to-month contract
3. Fiber optic internet service
4. Monthly charges
5. Online security
6. Total charges
7. Electronic check payment method
8. Two-year contract
9. Technical support
10. Paperless billing

The analysis indicated that shorter customer tenure, month-to-month contracts, and the absence of certain support services were associated with higher churn predictions.

These relationships describe model behavior and do not establish causation.

## Streamlit Application

An interactive application was developed to generate churn predictions for individual customers.

**Application Features**
- Turkish and English language support.
- Customer demographic information input.
- Subscription and contract information.
- Phone and internet service selection.
- Billing and payment information.
- Automatic handling of unavailable service options.
- Churn probability and risk classification.
- Configurable decision threshold through the application code.

The application loads the saved preprocessing and CatBoost pipeline using Joblib.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/OzgunDenizSevilmis/customer-churn-prediction.git

cd customer-churn-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## Business Insights and Recommendations

Based on exploratory analysis and model findings, potential customer retention strategies include:

- **New Customer Retention:** Focus on early-stage customers, particularly during the first 12 months.
- **Contract Incentives:** Encourage month-to-month customers to consider longer-term contracts.
- **Service Improvement:** Investigate customer satisfaction and service quality among fiber optic subscribers.
- **Support Services:** Consider targeted offers for online security and technical support services.
- **Payment Experience:** Examine the relationship between electronic check payments and customer churn.

These are potential business strategies based on observed associations, not proven causal interventions.

## Limitations

- The dataset represents a limited customer population and may not reflect every telecommunications market.
- The target variable is imbalanced.
- The available features do not capture every factor influencing customer decisions.
- Model performance may change when applied to new customer populations.
- Predicted probabilities and classification thresholds require monitoring and validation before real-world deployment.
- Model predictions should support, not replace, business decisions.

## Author

**Özgün Deniz Sevilmiş**

Software Engineering Student  
Fırat University

GitHub: [OzgunDenizSevilmis](https://github.com/OzgunDenizSevilmis)

---
<a id="turkce"></a>

# Müşteri Kaybı Tahmini (Customer Churn Prediction)

Telekomünikasyon sektöründe müşteri kaybını (churn) tahmin etmek amacıyla geliştirilmiş bir makine öğrenmesi projesidir.

Proje; müşteri demografik özellikleri, abonelik bilgileri, kullanılan hizmetler ve fatura verilerini kullanarak müşterilerin hizmetten ayrılma olasılığını tahmin etmeyi amaçlamaktadır.

## Proje Hakkında

Müşteri kaybı, telekomünikasyon şirketlerinin karşılaştığı önemli sorunlardan biridir. Ayrılma ihtimali yüksek müşterilerin önceden belirlenmesi, şirketlerin hedefe yönelik müşteri tutundurma stratejileri geliştirmesine yardımcı olabilir.

Bu projede IBM Telco Customer Churn veri seti kullanılarak ikili sınıflandırma modeli geliştirilmiştir.

**Projenin Temel Hedefleri**
- Müşteri özellikleri ve churn davranışlarını analiz etmek.
- Farklı makine öğrenmesi algoritmalarını karşılaştırmak.
- Model parametrelerini ve sınıflandırma eşik değerini optimize etmek.
- SHAP ile model tahminlerini açıklamak.
- Streamlit kullanarak etkileşimli bir tahmin uygulaması geliştirmek.

## Kullanılan Teknolojiler

- Python
- Pandas ve NumPy
- Matplotlib ve Seaborn
- Scikit-learn
- CatBoost
- XGBoost
- LightGBM
- SHAP
- Jupyter Notebook
- Streamlit
- Joblib

## Veri Seti

Projede IBM Telco Customer Churn veri seti kullanılmıştır.

| Özellik | Değer |
|---|---|
| Müşteri sayısı | 7.043 |
| Girdi özellikleri | 19 |
| Hedef değişken | Churn (Yes / No) |
| Problem türü | İkili sınıflandırma |

Veri seti; müşteri demografik bilgileri, hesap bilgileri, abonelik hizmetleri, sözleşme türleri ve fatura bilgilerini içermektedir.

## Proje Yapısı

```text
customer-churn-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── catboost_churn_pipeline.joblib
│
├── notebooks/
│   ├── 00_environment_check.ipynb
│   ├── 01_data_inspection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_advanced_modeling.ipynb
│   └── 05_final_evaluation.ipynb
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Proje Aşamaları

### 1. Veri Temizleme ve İnceleme

- Veri setinin boyutu, veri tipleri ve eksik değerleri incelendi.
- `TotalCharges` değişkeni sayısal formata dönüştürüldü.
- Sıfır müşteri süresine sahip 11 kayıttaki boş `TotalCharges` değerleri sıfır olarak dolduruldu.
- `customerID` model özelliklerinden çıkarıldı.
- Hedef değişkenin sınıf dağılımı incelendi.

### 2. Keşifsel Veri Analizi (EDA)

Müşteri kaybıyla ilişkili olabilecek değişkenler analiz edildi:

- Müşteri abonelik süresi
- Sözleşme türü
- İnternet hizmeti
- Ödeme yöntemi
- Aylık ücret
- Teknik destek
- Çevrimiçi güvenlik

Grafikler ve istatistiksel analizlerle churn davranışları incelendi.

### 3. Veri Ön İşleme ve Özellik Mühendisliği

- Stratified yöntemiyle %80 eğitim, %20 test ayrımı yapıldı.
- Sayısal değişkenlere `StandardScaler` uygulandı.
- Kategorik değişkenlere `OneHotEncoder` uygulandı.
- Ön işleme ve model eğitimi Scikit-learn Pipeline yapısında birleştirildi.
- Yeni özellikler denendi; anlamlı performans artışı sağlamayan özellikler nihai modelde tutulmadı.

### 4. Model Geliştirme ve Optimizasyonu

Aşağıdaki algoritmalar karşılaştırıldı:

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost

Ayrıca sınıf dengesizliği, hiperparametre optimizasyonu, threshold seçimi ve ensemble yöntemleri değerlendirildi.

Çapraz doğrulama ve parametre karşılaştırmaları sonucunda nihai model olarak CatBoost seçildi.

### 5. Model Değerlendirme ve Açıklanabilirlik

Nihai model aşağıdaki metriklerle değerlendirildi:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision

Ek olarak:

- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- SHAP Feature Importance
- SHAP Summary Analysis

çalışmaları gerçekleştirildi.

## Nihai Model

**Seçilen algoritma:** CatBoost Classifier

| Parametre | Değer |
|---|---:|
| Iterations | 300 |
| Depth | 4 |
| Learning Rate | 0.05 |
| L2 Leaf Regularization | 1 |
| Random Seed | 42 |
| Class Weights | Kullanılmadı |
| Classification Threshold | 0.31 |

Nihai model, orijinal 19 girdi özelliğini ve bütün ön işleme adımlarını içeren bir pipeline kullanmaktadır.

## Nihai Test Sonuçları

Model, 0.31 sınıflandırma eşik değeri kullanılarak test veri setinde değerlendirilmiştir.

| Metrik | Sonuç |
|---|---:|
| Accuracy | %76,22 |
| Precision | %53,71 |
| Recall | %75,40 |
| F1-score | %62,74 |
| ROC-AUC | 0,8433 |
| Average Precision | 0,6585 |

### Confusion Matrix

| | Tahmin: No | Tahmin: Yes |
|---|---:|---:|
| Gerçek: No | 792 | 243 |
| Gerçek: Yes | 92 | 282 |

Seçilen threshold, ayrılma ihtimali bulunan müşterileri yakalamaya öncelik vermektedir. Bu yaklaşım daha yüksek Recall sağlarken yanlış pozitif tahmin sayısını da artırmaktadır.

**Değerlendirme Notu:** Test veri seti, daha önceki Logistic Regression değerlendirmesinde de kullanılmıştır. Bu nedenle sonuçlar tamamen daha önce görülmemiş bağımsız bir test tahmini olarak değerlendirilmemelidir.

## SHAP ile Model Açıklanabilirliği

SHAP analizi kullanılarak modelin tahminlerinde etkili olan özellikler incelendi.

En önemli özellikler:

1. Müşteri abonelik süresi (tenure)
2. Aylık sözleşme (Month-to-month)
3. Fiber optik internet hizmeti
4. Aylık ücret
5. Çevrimiçi güvenlik
6. Toplam ücret
7. Elektronik çek ödeme yöntemi
8. İki yıllık sözleşme
9. Teknik destek
10. Kağıtsız fatura

Analiz, kısa abonelik süresi, aylık sözleşme ve bazı destek hizmetlerinin bulunmamasının modelin churn tahminleriyle ilişkili olduğunu göstermiştir.

Bu ilişkiler modelin öğrendiği örüntüleri ifade eder; doğrudan nedensellik kanıtı değildir.

## Streamlit Uygulaması

Eğitilmiş model kullanılarak bireysel müşteri tahmini yapabilen etkileşimli bir uygulama geliştirildi.

**Uygulama Özellikleri**
- Türkçe ve İngilizce dil desteği.
- Müşteri demografik bilgilerinin girilmesi.
- Abonelik ve sözleşme bilgilerinin girilmesi.
- Telefon ve internet hizmetlerinin seçilmesi.
- Fatura ve ödeme bilgilerinin girilmesi.
- Kullanılmayan hizmet seçeneklerinin otomatik olarak yönetilmesi.
- Churn olasılığının ve risk seviyesinin gösterilmesi.
- Uygulama kodu üzerinden karar eşiğinin belirlenmesi.

Uygulama, Joblib ile kaydedilen ön işleme ve CatBoost pipeline'ını yükleyerek tahmin üretmektedir.

## Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın

```bash
git clone https://github.com/OzgunDenizSevilmis/customer-churn-prediction.git

cd customer-churn-prediction
```

### 2. Sanal Ortam Oluşturun

```bash
python -m venv .venv
```

Windows üzerinde etkinleştirmek için:

```bash
.venv\Scripts\activate
```

### 3. Gerekli Kütüphaneleri Yükleyin

```bash
pip install -r requirements.txt
```

### 4. Uygulamayı Başlatın

```bash
streamlit run app.py
```

Uygulama genellikle tarayıcıda aşağıdaki adreste açılır:

```text
http://localhost:8501
```

## İşletme İçin Öneriler

Keşifsel veri analizi ve model bulgularına dayanarak aşağıdaki müşteri tutundurma stratejileri değerlendirilebilir:

- **Yeni Müşteri Tutundurma:** Özellikle ilk 12 aylık dönemdeki müşterilere yönelik özel kampanyalar geliştirilebilir.
- **Sözleşme Teşvikleri:** Aylık sözleşme kullanan müşterilerin daha uzun süreli sözleşmelere geçişi teşvik edilebilir.
- **Hizmet Kalitesinin İyileştirilmesi:** Fiber optik internet kullanan müşterilerin memnuniyet ve hizmet kalitesi incelenebilir.
- **Destek Hizmetleri:** Çevrimiçi güvenlik ve teknik destek hizmetlerine yönelik hedefli teklifler sunulabilir.
- **Ödeme Deneyimi:** Elektronik çek kullanan müşterilerde gözlemlenen churn ilişkisi incelenebilir.

Bu öneriler gözlemlenen ilişkilerden hareketle oluşturulmuştur; nedenselliği kanıtlanmış müdahaleler değildir.

## Sınırlılıklar

- Veri seti belirli bir müşteri grubunu temsil etmektedir ve tüm telekomünikasyon pazarlarını yansıtmayabilir.
- Hedef değişkende sınıf dengesizliği bulunmaktadır.
- Kullanılan özellikler müşteri kararlarını etkileyen bütün faktörleri kapsamamaktadır.
- Model performansı farklı müşteri gruplarında değişebilir.
- Gerçek kullanım öncesinde tahmin olasılıkları ve threshold düzenli olarak izlenmelidir.
- Model tahminleri işletme kararlarını desteklemeli, onların yerini almamalıdır.

## Geliştirici

**Özgün Deniz Sevilmiş**

Yazılım Mühendisliği Öğrencisi  
Fırat Üniversitesi

GitHub: [OzgunDenizSevilmis](https://github.com/OzgunDenizSevilmis)