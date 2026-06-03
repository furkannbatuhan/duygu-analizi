import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from train_model import clean_text

vectorizer = joblib.load('models/vectorizer.joblib')
rf_model   = joblib.load('models/rf_model.joblib')

test_df = pd.read_csv('test.txt', sep=';', header=None, names=['text', 'label'])
test_df['cleaned'] = test_df['text'].apply(clean_text)

X_test = vectorizer.transform(test_df['cleaned'])
y_pred = rf_model.predict(X_test)

acc = accuracy_score(test_df['label'], y_pred)
f1  = f1_score(test_df['label'], y_pred, average='weighted')

print('--- Model Sonuçları (Test Seti) ---')
print(f'Accuracy : {acc:.4f}  ({acc*100:.2f}%)')
print(f'F1-Score : {f1:.4f}  ({f1*100:.2f}%)')
