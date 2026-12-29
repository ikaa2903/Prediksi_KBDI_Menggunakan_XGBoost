# Dashboard Prediksi KBDI Kubu Raya

## Isi folder
- `app.py` : kode dashboard
- `requirements.txt` : library yang dibutuhkan
- `.streamlit/config.toml` : tema tampilan
- `data/` : tempat berkas hasil notebook

## Langkah
1. Jalankan notebook `Training_KBDI_XGBoost.ipynb` sampai selesai, lalu unduh folder `hasil_training_kbdi_xgboost`.
2. Salin semua berkas di dalamnya (kecuali gambar .png) ke folder `data/`:
   dataset_model_normalisasi.csv, scaler_minmax.joblib, konfigurasi.json, ringkasan_dataset.csv,
   hasil_evaluasi_test.csv, hasil_evaluasi_kbdi_tinggi.csv, hasil_tuning_xgboost_validation.csv,
   prediksi_test.csv, feature_importance_xgboost.csv, xgboost_y_h1.json, xgboost_y_h3.json, xgboost_y_h7.json
3. Jalankan di komputer: `pip install -r requirements.txt` lalu `streamlit run app.py`
4. Hosting: unggah seluruh folder ke GitHub, buka share.streamlit.io, pilih repository, file utama `app.py`, lalu Deploy.

## Catatan
- Fitur dinormalisasi memakai parameter `scaler_minmax.joblib`, jadi file itu wajib ada.
- Jika muncul peringatan versi scikit-learn saat deploy, samakan versinya dengan Colab (tulis `scikit-learn==versi` di requirements.txt).
