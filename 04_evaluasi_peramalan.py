

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import mean_absolute_error, mean_squared_error

from importlib import import_module
prep = import_module('01_preprocessing')
mod3 = import_module('03_pemodelan_diagnostik')

plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8


def categorize_mape(mape):
    """Kategori akurasi peramalan dari nilai MAPE (%)."""
    if mape < 10:
        return 'Kategori akurasi peramalan sangat baik (< 10%)'
    elif mape < 20:
        return 'Kategori akurasi peramalan baik (10% - 20%)'
    elif mape < 50:
        return 'Kategori akurasi peramalan cukup baik (20% - 50%)'
    else:
        return 'Kategori akurasi peramalan kurang baik (> 50%)'


def evaluate_and_forecast(train, test, pred_test, full_model, horizon=14, show_plots=True):
    """Mengevaluasi akurasi out-of-sample dan membuat peramalan 14 hari ke depan."""
    os.makedirs('output_grafik', exist_ok=True)

    print("=" * 72)
    print("MODUL 4A: EVALUASI AKURASI MODEL PADA DATA UJI (20 HARI)")
    print("=" * 72)

    mae = mean_absolute_error(test, pred_test)
    rmse = np.sqrt(mean_squared_error(test, pred_test))
    mape = np.mean(np.abs((test - pred_test) / test)) * 100

    metrics_df = pd.DataFrame({
        'Metrik Evaluasi': ['MAE (Mean Absolute Error)', 'RMSE (Root Mean Squared Error)', 'MAPE (Mean Absolute Percentage Error)'],
        'Nilai': [round(mae, 2), round(rmse, 2), f"{mape:.2f}%"],
        'Interpretasi': [
            f'Rata-rata selisih absolut prediksi ±{mae:.2f} insiden/hari',
            f'Akar rata-rata kuadrat galat sebesar {rmse:.2f} insiden/hari',
            categorize_mape(mape)
        ]
    })
    print(metrics_df.to_string(index=False))
    print()

    # Peramalan 14 hari ke depan (11 - 24 April 2023)
    print("=" * 72)
    print("MODUL 4B: PROYEKSI PERAMALAN 14 HARI KE DEPAN (11 - 24 APRIL 2023)")
    print("=" * 72)

    fc_14 = full_model.forecast(horizon)
    resid_std = np.std(full_model.resid, ddof=1)
    z_95 = 1.96

    lower_95 = np.maximum(0, fc_14.values - z_95 * resid_std)
    upper_95 = fc_14.values + z_95 * resid_std

    hari_id = {
        'Monday': 'Senin', 'Tuesday': 'Selasa', 'Wednesday': 'Rabu',
        'Thursday': 'Kamis', 'Friday': 'Jumat', 'Saturday': 'Sabtu', 'Sunday': 'Minggu'
    }

    forecast_table = pd.DataFrame({
        'Horizon (h)': range(1, horizon + 1),
        'Tanggal': fc_14.index.strftime('%Y-%m-%d'),
        'Hari': [hari_id[d] for d in fc_14.index.day_name()],
        'Prediksi (Y_hat)': np.round(fc_14.values, 2),
        'Pembulatan (Insiden)': np.round(fc_14.values).astype(int),
        'Batas Bawah 95%': np.round(lower_95, 2),
        'Batas Atas 95%': np.round(upper_95, 2)
    })
    print(forecast_table.to_string(index=False))
    print()

    # Grafik 4.4: Evaluasi Data Uji & Peramalan 14 Hari ke Depan
    fig, ax = plt.subplots(figsize=(10.5, 4.5), dpi=300)
    ax.plot(train.index[-30:], train.values[-30:], color='#1F4E78', linewidth=1.6, marker='o', markersize=3.2, label='Data Latih (30 Hari Terakhir)')
    ax.plot(test.index, test.values, color='#222222', linewidth=1.8, marker='o', markersize=4, label='Data Uji Aktual (20 Hari)')
    ax.plot(test.index, pred_test.values, color='#E67E22', linestyle='--', linewidth=2.0, marker='s', markersize=4, label='Prediksi Data Uji (Out-of-Sample)')
    ax.plot(fc_14.index, fc_14.values, color='#D9534F', linewidth=2.0, marker='^', markersize=4.5, label='Peramalan 14 Hari ke Depan (11-24 Apr 2023)')
    ax.fill_between(fc_14.index, lower_95, upper_95, color='#D9534F', alpha=0.16, label='Interval Kepercayaan 95%')

    ax.axvline(test.index[0], color='#777777', linestyle=':', linewidth=1.1)
    ax.axvline(fc_14.index[0], color='#777777', linestyle=':', linewidth=1.1)

    ax.set_title('Evaluasi Prediksi Data Uji dan Peramalan 14 Hari ke Depan (Holt-Winters Aditif)', fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel('Tanggal Pengamatan (2023)', fontsize=9.5)
    ax.set_ylabel('Jumlah Serangan Siber (Kejadian/Hari)', fontsize=9.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='upper left', fontsize=8.2, frameon=True, ncol=2)
    plt.tight_layout()
    plt.savefig('output_grafik/gambar_4_4_peramalan_14hari.png', dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close()

    return metrics_df, forecast_table


if __name__ == '__main__':
    y = prep.load_and_prepare_data()
    train, test = y.iloc[:80], y.iloc[80:]
    _, full_model, pred_test, _, _ = mod3.fit_and_diagnose_models(y, train, test, show_plots=False)
    evaluate_and_forecast(train, test, pred_test, full_model, show_plots=True)
