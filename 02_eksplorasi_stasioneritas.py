
import os
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from importlib import import_module
prep = import_module('01_preprocessing')

plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8


def run_exploration_and_stationarity(y, show_plots=True):
    """Menjalankan eksplorasi deskriptif, uji stasioneritas, dan plot ACF/PACF."""
    os.makedirs('output_grafik', exist_ok=True)

    # 1. Statistik Deskriptif
    print("=" * 72)
    print("MODUL 2A: STATISTIK DESKRIPTIF & PEMBAGIAN DATA (80:20)")
    print("=" * 72)

    stats_summary = pd.DataFrame({
        'Ukuran Statistik': [
            'Jumlah Pengamatan (N)', 'Total Insiden', 'Rata-rata (Mean)',
            'Standar Deviasi (Std. Dev.)', 'Nilai Minimum', 'Kuartil 1 (Q1)',
            'Median (Q2)', 'Kuartil 3 (Q3)', 'Nilai Maksimum'
        ],
        'Nilai': [
            len(y), int(y.sum()), round(y.mean(), 2), round(y.std(), 2),
            int(y.min()), round(y.quantile(0.25), 2), round(y.median(), 2),
            round(y.quantile(0.75), 2), int(y.max())
        ],
        'Keterangan': [
            '1 Januari 2023 - 10 April 2023',
            'Akumulasi serangan selama 100 hari',
            'Kejadian/hari',
            'Tingkat sebaran fluktuasi harian',
            f"Terjadi pada {y.idxmin().strftime('%Y-%m-%d')}",
            '25% pengamatan di bawah Q1',
            'Nilai tengah distribusi harian',
            '75% pengamatan di bawah Q3',
            f"Terjadi pada {y.idxmax().strftime('%Y-%m-%d')}"
        ]
    })
    print(stats_summary.to_string(index=False))
    print()

    # Pembagian kronologis 80% Latih, 20% Uji
    train = y.iloc[:80]
    test = y.iloc[80:]

    # Grafik 4.1: Plot Deret Waktu
    fig, ax = plt.subplots(figsize=(10, 4.3), dpi=300)
    ax.plot(train.index, train.values, color='#1F4E78', linewidth=1.8, marker='o', markersize=3.5, label='Data Latih (Training: 80 Hari)')
    ax.plot(test.index, test.values, color='#D9534F', linewidth=1.8, marker='s', markersize=3.5, label='Data Uji (Testing: 20 Hari)')
    ax.axhline(y.mean(), color='#2E7D32', linestyle='--', linewidth=1.3, label=f'Rata-rata Keseluruhan ({y.mean():.2f} serangan/hari)')
    ax.axvline(test.index[0], color='#666666', linestyle=':', linewidth=1.2)

    min_dt, min_val = y.idxmin(), y.min()
    max_dt, max_val = y.idxmax(), y.max()
    ax.annotate(
        f'Maks: {max_val} ({max_dt.strftime("%d %b")})',
        xy=(max_dt, max_val), xytext=(max_dt - pd.Timedelta(days=18), max_val - 2),
        arrowprops=dict(arrowstyle='->', color='#333333', lw=0.9), fontsize=8.5, fontweight='bold'
    )
    ax.annotate(
        f'Min: {min_val} ({min_dt.strftime("%d %b")})',
        xy=(min_dt, min_val), xytext=(min_dt + pd.Timedelta(days=4), min_val - 1.5),
        arrowprops=dict(arrowstyle='->', color='#333333', lw=0.9), fontsize=8.5, fontweight='bold'
    )

    ax.set_title('Plot Deret Waktu Frekuensi Insiden Serangan Siber Harian (100 Titik Waktu)', fontsize=11, fontweight='bold', pad=10)
    ax.set_xlabel('Tanggal Pengamatan (2023)', fontsize=9.5)
    ax.set_ylabel('Jumlah Serangan Siber (Kejadian/Hari)', fontsize=9.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=10))
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend(loc='upper left', fontsize=8.5, frameon=True)
    plt.tight_layout()
    plt.savefig('output_grafik/gambar_4_1_plot_deret_waktu.png', dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close()

    # 2. Uji Prasyarat Stasioneritas (ADF & KPSS)
    print("=" * 72)
    print("MODUL 2B: UJI STASIONERITAS (ADF & KPSS) DAN KORELOGRAM")
    print("=" * 72)

    adf_result = adfuller(y, autolag='AIC')
    kpss_result = kpss(y, regression='c', nlags='auto')

    stationarity_df = pd.DataFrame({
        'Jenis Uji': ['Uji ADF', 'Uji KPSS'],
        'Statistik Uji': [round(adf_result[0], 4), round(kpss_result[0], 4)],
        'Nilai Kritis (5%)': [round(adf_result[4]['5%'], 4), round(kpss_result[3]['5%'], 4)],
        'p-value': [round(adf_result[1], 4), round(kpss_result[1], 4)],
        'Keputusan (alpha=0.05)': [
            'Tolak H0 (p-value < 0.05)' if adf_result[1] < 0.05 else 'Gagal Tolak H0',
            'Gagal Tolak H0 (p-value > 0.05)' if kpss_result[1] > 0.05 else 'Tolak H0'
        ],
        'Kesimpulan': [
            'Data Stasioner' if adf_result[1] < 0.05 else 'Tidak Stasioner',
            'Data Stasioner' if kpss_result[1] > 0.05 else 'Tidak Stasioner'
        ]
    })
    print(stationarity_df.to_string(index=False))
    print()

    # Grafik 4.2: Korelogram ACF & PACF
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)
    plot_acf(y, lags=21, ax=axes[0], color='#1F4E78', vlines_kwargs={'colors': '#1F4E78'})
    axes[0].set_title('Autocorrelation Function (ACF)', fontsize=10.5, fontweight='bold')
    axes[0].set_xlabel('Lag (Hari)', fontsize=9.5)
    axes[0].set_ylabel('Koefisien Autokorelasi', fontsize=9.5)
    axes[0].grid(True, linestyle='--', alpha=0.35)

    plot_pacf(y, lags=21, ax=axes[1], method='ywm', color='#1F4E78', vlines_kwargs={'colors': '#1F4E78'})
    axes[1].set_title('Partial Autocorrelation Function (PACF)', fontsize=10.5, fontweight='bold')
    axes[1].set_xlabel('Lag (Hari)', fontsize=9.5)
    axes[1].set_ylabel('Koefisien Autokorelasi Parsial', fontsize=9.5)
    axes[1].grid(True, linestyle='--', alpha=0.35)

    plt.suptitle('Korelogram ACF dan PACF Data Frekuensi Serangan Siber Harian', fontsize=11.5, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('output_grafik/gambar_4_2_acf_pacf.png', dpi=300, bbox_inches='tight')
    if show_plots:
        plt.show()
    else:
        plt.close()

    return train, test, stats_summary, stationarity_df


if __name__ == '__main__':
    y = prep.load_and_prepare_data()
    run_exploration_and_stationarity(y, show_plots=True)
