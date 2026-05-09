1. Veri Seti (Dataset): Kaggle'dan 'Emotions Dataset for NLP' (6 temel duygu sınıfı, ~20.000 örnek) kullanılacaktır.

2. Veri Ön İşleme (Preprocessing): Metinler küçük harfe çevrilecek, noktalama işaretleri/özel karakterler ve stop-words temizlenecektir. Metinler Tokenization işleminden sonra TF-IDF ile vektörlere çevrilecektir. Veri %80 Eğitim, %20 Test olarak bölünecektir.

3. Makine Öğrenmesi Mimarisi: Lojistik Regresyon ve Random Forest modelleri kullanılacaktır.

4. Açıklanabilir Yapay Zeka (XAI): SHAP algoritması entegre edilerek, kelimelerin duygu sınıfına etkisini gösteren görsel ısı haritaları üretilecektir.

5. Model Değerlendirme: Accuracy, F1-Score ve Confusion Matrix metrikleri kullanılacaktır.

6. Web Arayüzü ve API Entegrasyonu: Google Speech-to-Text API ile mikrofondan alınan ses anlık metne dönüştürülecek, modelde analiz edilecek ve sonuçlar (cümle, duygu durumu, SHAP ısı haritası) web arayüzünde gösterilecektir.
