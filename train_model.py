import os
import re
import numpy as np
import pandas as pd
import nltk
import joblib
import matplotlib
matplotlib.use('Agg')  # Ekransız ortamda PNG kaydetmek için
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# Stop-words listesini bir kez yükle
STOP_WORDS = set(stopwords.words('english'))


def load_data(train_path, test_path, val_path):
    """Veri dosyalarını okur ve DataFrame olarak döndürür."""
    names = ['text', 'label']
    train_df = pd.read_csv(train_path, sep=';', header=None, names=names)
    test_df  = pd.read_csv(test_path,  sep=';', header=None, names=names)
    val_df   = pd.read_csv(val_path,   sep=';', header=None, names=names)
    return train_df, test_df, val_df


def clean_text(text):
    """Tek bir metni temizler: küçük harf, noktalama kaldırma, stop-words temizleme."""
    # Küçük harfe çevir
    text = text.lower()
    # Harf ve boşluk dışındaki karakterleri kaldır
    text = re.sub(r'[^a-z\s]', '', text)
    # Tokenize et ve stop-words filtrele
    tokens = [word for word in text.split() if word not in STOP_WORDS]
    return ' '.join(tokens)


def preprocess(train_df, test_df, val_df):
    """Tüm setlere temizleme uygular, TF-IDF vektörlerini döndürür."""
    # Her set için temizlenmiş sütun ekle
    train_df['cleaned_text'] = train_df['text'].apply(clean_text)
    test_df['cleaned_text']  = test_df['text'].apply(clean_text)
    val_df['cleaned_text']   = val_df['text'].apply(clean_text)

    # TF-IDF: sadece train'e fit, diğerlerine transform
    vectorizer = TfidfVectorizer(max_features=10000)
    X_train = vectorizer.fit_transform(train_df['cleaned_text'])
    X_test  = vectorizer.transform(test_df['cleaned_text'])
    X_val   = vectorizer.transform(val_df['cleaned_text'])

    return X_train, X_test, X_val, vectorizer


def train_and_evaluate(X_train, y_train, X_test, y_test):
    """Her iki modeli eğitir ve test metrikleri döndürür."""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }

    results = {}
    for name, model in models.items():
        print(f"{name} eğitiliyor...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        results[name] = {
            'model':    model,
            'accuracy': accuracy_score(y_test, y_pred),
            'f1':       f1_score(y_test, y_pred, average='weighted'),
        }

    return results


def save_confusion_matrix(model, X_test, y_test, output_path='confusion_matrix.png'):
    """Random Forest için Confusion Matrix görselini PNG olarak kaydeder."""
    labels = sorted(y_test.unique())
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel('Tahmin Edilen')
    ax.set_ylabel('Gerçek')
    ax.set_title('Random Forest — Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Confusion Matrix kaydedildi: {output_path}")


def save_shap_summary(rf_model, vectorizer, output_path='shap_summary.png'):
    """RF feature_importances_ ile Top-20 kelime önem grafiğini (SHAP Summary) kaydeder."""
    feature_names     = vectorizer.get_feature_names_out()
    importances       = rf_model.feature_importances_
    top20_idx         = np.argsort(importances)[-20:]  # küçükten büyüğe (yatay bar için)
    top20_features    = feature_names[top20_idx]
    top20_importances = importances[top20_idx]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.RdBu_r(np.linspace(0.1, 0.9, 20))
    ax.barh(range(20), top20_importances, color=colors)
    ax.set_yticks(range(20))
    ax.set_yticklabels(top20_features)
    ax.set_xlabel('Feature Importance (Mean Decrease Impurity)')
    ax.set_title('SHAP Summary — Random Forest: En Önemli 20 Kelime')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"SHAP Summary Plot kaydedildi: {output_path}")


def save_shap_waterfall_puppy(rf_model, vectorizer, output_path='shap_waterfall_puppy.png'):
    """'I just found a puppy at my door!' cümlesinin SHAP Waterfall analizini kaydeder."""
    sentence     = 'I just found a puppy at my door!'
    cleaned      = clean_text(sentence)
    vector_dense = vectorizer.transform([cleaned]).toarray()

    prediction  = rf_model.predict(vector_dense)[0]
    class_names = rf_model.classes_.tolist()
    pred_idx    = class_names.index(prediction)

    print(f"\nSHAP Waterfall — Analiz edilen cümle : '{sentence}'")
    print(f"Temizlenmiş metin                    : '{cleaned}'")
    print(f"Model tahmini                        : {prediction.upper()}")

    feature_names = vectorizer.get_feature_names_out()
    nonzero_idx   = np.where(vector_dense[0] != 0)[0]
    word_names    = feature_names[nonzero_idx]

    # Temel olasılık: tüm kelimeler mevcut
    base_prob = rf_model.predict_proba(vector_dense)[0, pred_idx]

    # Her kelimeyi sıfırlayıp olasılık farkını hesapla (leave-one-out)
    contributions = {}
    for idx, name in zip(nonzero_idx, word_names):
        modified = vector_dense.copy()
        modified[0, idx] = 0
        new_prob = rf_model.predict_proba(modified)[0, pred_idx]
        # Pozitif → kelime bu duyguya katkıda bulunuyor
        contributions[name] = base_prob - new_prob

    # Büyükten küçüğe sırala, en fazla 10 kelime
    sorted_items = sorted(contributions.items(), key=lambda x: x[1], reverse=True)[:10]
    words  = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]
    colors = ['#d62728' if v > 0 else '#1f77b4' for v in values]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(words[::-1], values[::-1], color=colors[::-1], edgecolor='white')
    ax.axvline(x=0, color='black', linewidth=0.8, linestyle='--')
    ax.set_xlabel(f'P({prediction}) üzerindeki katkı (kelime çıkarılırsa değişim)')
    ax.set_title(
        f'Kelime Katkı Analizi (SHAP) — "{sentence}"\n'
        f'Tahmin: {prediction.upper()}  |  Model güveni: {base_prob:.1%}',
        pad=12
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"SHAP Waterfall Plot kaydedildi: {output_path}")


def interactive_predict(model, vectorizer):
    """Kullanıcıdan cümle alır ve duygu tahminini yazdırır; 'exit' ile çıkılır."""
    print("\n--- Canlı Duygu Tahmini (çıkmak için 'exit' yaz) ---")
    while True:
        sentence = input("Cümle girin: ").strip()
        if sentence.lower() == 'exit':
            print("Çıkılıyor...")
            break
        if not sentence:
            continue
        # Aynı ön işleme pipeline'ını uygula
        cleaned = clean_text(sentence)
        vector  = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]
        print(f"  → Tahmin edilen duygu: {prediction}\n")


def main():
    train_df, test_df, val_df = load_data('train.txt', 'test.txt', 'val.txt')

    print(f"Yüklenen kayıt sayıları — Train: {len(train_df)}, Test: {len(test_df)}, Val: {len(val_df)}")
    print(f"Etiket dağılımı:\n{train_df['label'].value_counts()}\n")

    X_train, X_test, X_val, vectorizer = preprocess(train_df, test_df, val_df)
    y_train = train_df['label']
    y_test  = test_df['label']

    results = train_and_evaluate(X_train, y_train, X_test, y_test)

    # Sonuçları yazdır
    print("\n--- Model Sonuçları (Test Seti) ---")
    for name, res in results.items():
        print(f"{name:25s} | Accuracy: {res['accuracy']:.4f} | F1-Score (weighted): {res['f1']:.4f}")

    # Random Forest için Confusion Matrix kaydet
    rf_model = results['Random Forest']['model']
    save_confusion_matrix(rf_model, X_test, y_test)

    # SHAP: genel özellik önem grafiği
    save_shap_summary(rf_model, vectorizer)

    # SHAP: puppy cümlesinin waterfall analizi
    save_shap_waterfall_puppy(rf_model, vectorizer)

    # Model ve vektörleyiciyi diske kaydet
    MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(rf_model,   os.path.join(MODELS_DIR, 'rf_model.joblib'))
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, 'vectorizer.joblib'))
    print("Model ve vektörleyici 'models/' klasörüne kaydedildi.")

    # Canlı tahmin döngüsü
    interactive_predict(rf_model, vectorizer)


if __name__ == '__main__':
    main()
