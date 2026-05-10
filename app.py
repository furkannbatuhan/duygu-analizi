import os
import io
import base64
import joblib
import numpy as np
import nltk

nltk.download('stopwords', quiet=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from flask import Flask, request, jsonify, render_template
from train_model import clean_text, load_data, preprocess, train_and_evaluate

app = Flask(__name__)

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
MODEL_PATH = os.path.join(MODELS_DIR, 'rf_model.joblib')
VEC_PATH   = os.path.join(MODELS_DIR, 'vectorizer.joblib')

# Modül seviyesi global değişkenler
rf_model   = None
vectorizer = None


def load_or_train_model():
    """models/ klasöründe .joblib varsa yükle, yoksa eğit ve kaydet."""
    global rf_model, vectorizer
    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        rf_model   = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VEC_PATH)
        print("Model diskten yüklendi.")
    else:
        print("Kayıtlı model bulunamadı, eğitim başlıyor (bu ~60 saniye sürebilir)...")
        train_df, test_df, val_df = load_data(
            os.path.join(BASE_DIR, 'train.txt'),
            os.path.join(BASE_DIR, 'test.txt'),
            os.path.join(BASE_DIR, 'val.txt'),
        )
        X_train, X_test, X_val, vectorizer = preprocess(train_df, test_df, val_df)
        y_train = train_df['label']
        y_test  = test_df['label']
        results  = train_and_evaluate(X_train, y_train, X_test, y_test)
        rf_model = results['Random Forest']['model']
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(rf_model,   MODEL_PATH)
        joblib.dump(vectorizer, VEC_PATH)
        print("Model eğitildi ve 'models/' klasörüne kaydedildi.")


def _plot_to_base64(fig):
    """matplotlib figure'ü base64 PNG stringine çevirir."""
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')


def _empty_plot_base64(emotion, confidence):
    """Sözlükte eşleşen kelime yoksa bilgi içerikli boş grafik döndürür."""
    fig, ax = plt.subplots(figsize=(7, 2))
    fig.patch.set_facecolor('#1e1e2e')
    ax.set_facecolor('#1e1e2e')
    ax.text(
        0.5, 0.5,
        f'Sözlükte eşleşen kelime bulunamadı.\nTahmin: {emotion.upper()}  ({confidence:.1%})',
        ha='center', va='center', color='#cdd6f4', fontsize=12,
        transform=ax.transAxes,
    )
    ax.axis('off')
    plt.tight_layout()
    return _plot_to_base64(fig)


def generate_waterfall_plot(vector_dense, emotion, confidence, class_idx):
    """
    Leave-one-out yöntemiyle kelime katkı grafiği oluşturur.
    Yalnızca vektörleyici sözlüğünde geçen kelimeler (nonzero) işlenir;
    en fazla 10 kelime gösterilir — barkod/okunaksız grafik önlenir.
    """
    feature_names = vectorizer.get_feature_names_out()
    nonzero_idx   = np.where(vector_dense[0] != 0)[0]

    if len(nonzero_idx) == 0:
        return _empty_plot_base64(emotion, confidence)

    # Temel olasılık
    base_prob = rf_model.predict_proba(vector_dense)[0, class_idx]

    # Her kelimeyi sıfırlayıp olasılık değişimini hesapla (LOO)
    contributions = {}
    for idx in nonzero_idx:
        modified = vector_dense.copy()
        modified[0, idx] = 0
        new_prob = rf_model.predict_proba(modified)[0, class_idx]
        contributions[feature_names[idx]] = base_prob - new_prob

    # Mutlak katkıya göre top-10 seç, sonra katkı değerine göre artan sırala
    top_items = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
    top_items = sorted(top_items, key=lambda x: x[1])
    words  = [item[0] for item in top_items]
    values = [item[1] for item in top_items]
    colors = ['#f38ba8' if v > 0 else '#89b4fa' for v in values]

    fig, ax = plt.subplots(figsize=(9, max(4, len(words) * 0.55)))
    fig.patch.set_facecolor('#1e1e2e')
    ax.set_facecolor('#1e1e2e')
    ax.barh(words, values, color=colors, edgecolor='none', height=0.65)
    ax.axvline(x=0, color='#585b70', linewidth=0.9, linestyle='--')
    ax.set_xlabel(f'P({emotion}) üzerindeki katkı', color='#a6adc8', fontsize=10)
    ax.set_title(
        f'Kelime Katkı Analizi  —  Tahmin: {emotion.upper()}  |  Güven: {confidence:.1%}',
        color='#cdd6f4', fontsize=11, pad=10,
    )
    ax.tick_params(colors='#cdd6f4', labelsize=10)
    for spine in ax.spines.values():
        spine.set_edgecolor('#45475a')
    plt.tight_layout()
    return _plot_to_base64(fig)


@app.route('/')
def index():
    """Ana sayfayı render eder."""
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    """Gelen metni analiz eder; duygu, güven ve waterfall grafiğini döndürür."""
    data = request.get_json(force=True)
    text = (data.get('text') or '').strip()
    if not text:
        return jsonify({'error': 'Metin boş olamaz.'}), 400

    cleaned      = clean_text(text)
    vector       = vectorizer.transform([cleaned])
    vector_dense = vector.toarray()

    emotion    = rf_model.predict(vector_dense)[0]
    proba      = rf_model.predict_proba(vector_dense)[0]
    class_idx  = rf_model.classes_.tolist().index(emotion)
    confidence = float(proba[class_idx])

    plot_b64 = generate_waterfall_plot(vector_dense, emotion, confidence, class_idx)

    return jsonify({
        'emotion':    emotion,
        'confidence': round(confidence, 4),
        'plot':       plot_b64,
    })


load_or_train_model()

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
