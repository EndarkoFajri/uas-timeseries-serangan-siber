
from importlib import import_module

mod1 = import_module('01_preprocessing')
mod2 = import_module('02_eksplorasi_stasioneritas')
mod3 = import_module('03_pemodelan_diagnostik')
mod4 = import_module('04_evaluasi_peramalan')


def run_all():
    # Tahap 1: Pemuatan & Validasi Data 100 Titik Waktu
    y = mod1.load_and_prepare_data(save_csv=True)

    # Tahap 2: Statistik Deskriptif, Split 80:20, Uji ADF/KPSS & Plot ACF/PACF
    train, test, _, _ = mod2.run_exploration_and_stationarity(y, show_plots=False)

    # Tahap 3: Seleksi 6 Model Holt-Winters & Uji Diagnostik Ljung-Box
    _, full_model, pred_test, _, _ = mod3.fit_and_diagnose_models(
        y, train, test, show_plots=False
    )

    # Tahap 4: Evaluasi Akurasi Data Uji & Peramalan 14 Hari ke Depan
    mod4.evaluate_and_forecast(
        train, test, pred_test, full_model, horizon=14, show_plots=False
    )

    print("=" * 72)
    print("SELURUH TAHAPAN SELESAI! Grafik tersimpan di folder 'output_grafik/'.")
    print("=" * 72)


if __name__ == '__main__':
    run_all()
