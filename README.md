# Doğal Dil İşleme ile İngilizce Metin Duygu Analizi

> **Furkan Batuhan KOÇAK** · Bilgisayar Mühendisliği · 02235076088

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-black?logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

---

## Proje Hakkında

Bu proje, İngilizce metinlerdeki duygu durumlarını (**sevinç, üzüntü, öfke, korku, sürpriz, aşk**) otomatik olarak tespit eden, uçtan uca bir **Doğal Dil İşleme (NLP)** ve **Makine Öğrenmesi** sistemidir.

Dijital platformlarda her gün milyonlarca yorum üretilmektedir. Bu yorumların manuel incelenmesi son derece maliyetli ve zaman alıcıdır; üstelik insan yorgunluğuna bağlı tutarsızlıklar içerir. Geliştirilen sistem; müşteri geri bildirim analizinden sosyal medya moderasyonuna, çevrimiçi oyunlardaki toksik söylemlerin tespitinden dijital zorbalıkla mücadeleye kadar pek çok alanda anlık ve güvenilir duygu analizi sunar.

Projenin akademik arka planı, **[Proje Ön Hazırlık Raporu](docs/architecture.md)**'nda ayrıntılı biçimde belgelenmiştir.

---

## Özellikler

### Makine Öğrenmesi Motoru
- **TF-IDF** (10.000 özellik) ile metin vektörleştirme
- **Lojistik Regresyon** ve **Random Forest** modellerinin karşılaştırmalı eğitimi
- Eğitilmiş modeller `models/` klasörüne kaydedilir; uygulama başlarken diskten yüklenir — ilk çalıştırmada model yoksa otomatik eğitim başlar

### Flask Web Arayüzü
- Gerçek zamanlı REST API (`POST /analyze`)
- Analiz sonucu: tahmin edilen duygu sınıfı + güven skoru + kelime katkı grafiği

### Karanlık Mod (Dark Mode) UI
- **Catppuccin Mocha** renk paleti ile tasarlanmış modern, gözü yormayan arayüz
- Tek tıkla açılıp kapanabilen dark/light mod geçişi

### Web Speech API Entegrasyonu
- Tarayıcı tabanlı ses tanıma — ek bir uygulama kurulumu gerektirmez
- Kullanıcı mikrofona İngilizce konuşur; sistem sesi metne dönüştürür ve anlık analiz yapar

### SHAP Waterfall (Şelale) Grafiği
- **Leave-One-Out** yöntemiyle her kelimenin tahmin olasılığına katkısı hesaplanır
- En etkili 10 kelime renkli yatay bar grafiğiyle görselleştirilir (kırmızı → duyguya katkı, mavi → duyguya zıt etki)
- Modelin kararını şeffaf biçimde açıklayan **Explainable AI (XAI)** yaklaşımı

---

## Kullanılan Teknolojiler

| Katman | Teknoloji |
|---|---|
| Dil | Python 3.10+ |
| Web Arka Planı | Flask |
| NLP / ML | scikit-learn, NLTK |
| Görselleştirme | Matplotlib, Seaborn |
| XAI | SHAP (leave-one-out) |
| Ses Tanıma | Web Speech API (tarayıcı tabanlı) |
| Model Serileştirme | Joblib |

---

## Veri Seti

**Kaggle — Emotions Dataset for NLP**

| Özellik | Detay |
|---|---|
| Kaynak | [Kaggle / praveengovi](https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp) |
| Duygu Sınıfları | sadness · anger · love · joy · surprise · fear |
| Toplam Örnek | ~20.000 |
| Veri Formatı | Metin ; etiket (noktalı virgülle ayrılmış) |
| Bölünme | train.txt / val.txt / test.txt |

> GoEmotions (Google Research, 58.000+ örnek, 27 sınıf) da değerlendirilmiş; donanım optimizasyonu ve web entegrasyonu kolaylığı açısından 6 sınıflı Kaggle veri seti tercih edilmiştir.

---

## Kurulum

### Gereksinimler

- Python 3.10 veya üzeri
- `pip`
- (İsteğe bağlı) `virtualenv` veya `venv`

### 1. Depoyu Klonlayın

```bash
git clone https://github.com/furkannbatuhan/duygu-analizi.git
cd duygu-analizi
```

### 2. Sanal Ortam Oluşturun

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Bağımlılıkları Yükleyin

```bash
pip install flask scikit-learn nltk joblib matplotlib seaborn shap numpy pandas
```

### 4. NLTK Verilerini İndirin

```bash
python -c "import nltk; nltk.download('stopwords')"
```

### 5. Uygulamayı Başlatın

```bash
python app.py
```

Tarayıcınızda `http://localhost:5000` adresini açın.

> **Not:** `models/` klasöründe kayıtlı model yoksa uygulama ilk başlatmada modeli otomatik eğitir (~60 saniye). Sonraki başlatmalarda diskten yüklenir.

---

## Kullanım

### Metin ile Analiz
1. Metin kutusuna İngilizce bir cümle yazın.
2. **Analiz Et** butonuna tıklayın.
3. Duygu sınıfı, güven skoru ve SHAP waterfall grafiği ekranda görüntülenir.

### Sesli Analiz (Web Speech API)
1. Mikrofon simgesine tıklayarak sesi etkinleştirin.
2. İngilizce bir cümle söyleyin; tarayıcı sesi otomatik olarak metne dönüştürür.
3. Analiz sonuçları gerçek zamanlı olarak görüntülenir.

---

## Proje Yapısı

```
duygu-analizi/
├── app.py              # Flask uygulaması & SHAP waterfall API
├── train_model.py      # Veri yükleme, ön işleme, model eğitimi
├── evaluate.py         # Model değerlendirme betikleri
├── templates/
│   └── index.html      # Dark mode arayüz (Web Speech API dahil)
├── static/
│   ├── confusion_matrix.png
│   └── shap_summary.png
├── train.txt           # Eğitim verisi
├── val.txt             # Doğrulama verisi
├── test.txt            # Test verisi
├── docs/
│   └── architecture.md # Teknik mimari ve yol haritası
└── models/             # Eğitilmiş modeller (.gitignore'd — büyük binary)
    ├── rf_model.joblib
    └── vectorizer.joblib
```

---

## Model Boru Hattı

```
Ham Metin
    │
    ▼
Ön İşleme (küçük harf · noktalama temizleme · stop-words kaldırma)
    │
    ▼
TF-IDF Vektörleştirme (max_features=10.000)
    │
    ├──► Lojistik Regresyon
    │
    └──► Random Forest (n_estimators=100)  ◄── Üretimde kullanılan model
              │
              ▼
    Duygu Tahmini + Güven Skoru
              │
              ▼
    SHAP Leave-One-Out Waterfall Grafiği
```

---

## Model Değerlendirme

Modeller aşağıdaki metriklerle değerlendirilmiştir:

| Metrik | Açıklama |
|---|---|
| **Accuracy** | Genel doğruluk oranı |
| **F1-Score (weighted)** | Sınıf dengesizliğine karşı dengeli başarı ölçütü |
| **Confusion Matrix** | Hangi duygu sınıflarının birbiriyle karıştığını gösterir |

Görsel çıktılar `static/` klasöründe yer almaktadır.

---

## Kullanım Alanları

- **E-ticaret** — Müşteri yorumlarının anlık duygu analizi
- **Müşteri Destek Sistemleri** — Şikayet ve memnuniyet tespiti
- **Sosyal Medya Moderasyonu** — Toksik söylemlerin otomatik tespiti
- **Çevrimiçi Oyun Platformları** — Dijital zorbalığın önlenmesi
- **Akademik Araştırma** — XAI (Açıklanabilir Yapay Zeka) demosu

---

## Akademik Bağlam

Bu proje, NLP alanındaki aşağıdaki literatür çalışmalarından ilham almıştır:

| # | Çalışma | Yıl | Yöntem |
|---|---|---|---|
| 1 | Machine Learning Approaches for Product Review Classification | 2020 | Lojistik Regresyon |
| 2 | Deep Learning vs Traditional ML in Twitter Sentiment Analysis | 2021 | LSTM |
| 3 | Feature Extraction Techniques in Text Mining: TF-IDF vs Word2Vec | 2019 | Random Forest + TF-IDF |
| 4 | BERT-based Text Classification for Customer Reviews | 2022 | BERT |
| 5 | Explainable AI in Sentiment Analysis using SHAP | 2021 | SHAP (XAI) |

---

## Lisans

Bu proje [MIT Lisansı](LICENSE) kapsamında dağıtılmaktadır.

---

<div align="center">
  <sub>Furkan Batuhan KOÇAK · Bilgisayar Mühendisliği · 2026</sub>
</div>
