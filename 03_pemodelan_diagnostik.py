
import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf
from sklearn.metrics import mean_absolute_error, mean_squared_error

from importlib import import_module
prep = import_module('01_preprocessing')

plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8


def fit_and_diagnose_models(y, train, test, show_plots=True):
    """Melatih 6 kandidat Holt-Winters, memilih model terbaik, dan uji Ljung-Box."""
    os.makedirs('output_grafik', exist_ok=True)

    print("=" * 72)
    print("MODUL 3A: PERBANDINGAN 6 KANDIDAT MODEL HOLT-WINTERS (m = 7)")
    print("=" * 72)

    candidates = [
        ("HW1: Tanpa Tren, Musiman Aditif", None, 'add', False),
        ("HW2: Tanpa Tren, Musiman Multiplikatif", None, 'mul', False),
        ("HW3: Tren Aditif, Musiman Aditif", 'add', 'add', False),
        ("HW4: Tren Aditif, Musiman Multiplikatif", 'add', 'mul', False),
        ("HW5: Tren Damped, Musiman Aditif", 'add', 'add', True),
        ("HW6: Tren Damped, Musiman Multiplikatif", 'add', 'mul', True),
    ]

    comparison_rows = []
    models_dict = {}

    for name, trend, seasonal, damped in candidates:
        mdl = ExponentialSmoothing(
            train,
            trend=trend,
            damped_trend=damped,
            seasonal=seasonal,
            seasonal_periods=7,
            initialization_method='estimated'
        ).fit(optimized=True)

        pred = mdl.forecast(len(test))
        mae = mean_absolute_error(test, pred)
        rmse = np.sqrt(mean_squared_error(test, pred))
        mape = np.mean(np.abs((test - pred) / test)) * 100
        lb = acorr_ljungbox(mdl.resid, lags=[7, 14], return_df=True)

        comparison_rows.append({
            'Kandidat Model': name,
            'AIC': round(mdl.aic, 2),
            'BIC': round(mdl.bic, 2),
            'SSE': round(mdl.sse, 2),
            'MAE (Uji)': round(mae, 2),
            'RMSE (Uji)': round(rmse, 2),
            'MAPE (Uji %)': round(mape, 2),
            'LB p-val (Lag 7)': round(lb.loc[7, 'lb_pvalue'], 4),
            'LB p-val (Lag 14)': round(lb.loc[14, 'lb_pvalue'], 4)
        })
        models_dict[name] = (mdl, pred)

    comp_df = pd.DataFrame(comparison_rows)
    print(comp_df.to_string(index=False))
    print()

    # Model terbaik berdasarkan AIC terendah (parsiminis)
    best_key = min(comparison_rows, key=lambda r: r['AIC'])
    best_model, pred_test = models_dict[best_key['Kandidat Model']]
    print("=== Ringkasan Estimasi Parameter Model Terpilih (HW1) ===")
    print(best_model.summary())
    print()

    # Uji Diagnostik Residual (Ljung-Box Test)
    print("=" * 72)
    print("MODUL 3B: UJI DIAGNOSTIK RESIDUAL (LJUNG-BOX TEST)")
    print("=" * 72)

    full_model = ExponentialSmoothing(
        y,
        trend=None,
        seasonal='add',
        seasonal_periods=7,
        initialization_method='estimated'
    ).fit(optimized=True)

    lb_full = acorr_ljungbox(full_model.resid, lags=[7, 14, 21], return_df=True)
    lb_full['Keputusan (alpha=0.05)'] = np.where(
        lb_full['lb_pvalue'] > 0.05, 'White Noise (Layak)', 'Terdapat Autokorelasi'
    )
    print(lb_full)
    print()

    # Grafik 4.3: Diagnostik Residual
    resid = best_model.resid
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)

    axes[0].plot(resid.index, resid.values, color='#1F4E78', marker='o', markersize=3, linewidth=1.2)
    axes[0].axhline(0, color='#D9534F', linestyle='--', linewidth=1.2)
    axes[0].set_title('Plot Residual Model Holt-Winters (Data Latih)', fontsize=10, fontweight='bold')
    axes[0].set_xlabel('Tanggal (2023)', fontsize=9)
    axes[0].set_ylabel('Residual (et)', fontsize=9)
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    axes[0].xaxis.set_major_locator(mdates.DayLocator(interval=15))
    axes[0].grid(True, linestyle='--', alpha=0.35)

    plot_acf(resid, lags=14, ax=axes[1], color='#2E7D32', vlines_kwargs={'colors': '#2E7D32'})
    axes[1].set_title('ACF Residual Model Holt-Winters', fontsize=10, fontweight='bold')
    axes[1].set_xlabel('Lag (Hari)', fontsize=9)
    axes[1].set_ylabel('Autokorelasi Residual', fontsize=9)
    axes[1].grid(True, linestyle='--', alpha=0.35)

    plt.tight_layout()
    plt.savefig('output_grafik/gambar_4_3_diagnostik_residual.png', dpi=300)
    if show_plots:
        plt.show()
    else:
        plt.close()

    return best_model, full_model, pred_test, comp_df, lb_full


if __name__ == '__main__':
    y = prep.load_and_prepare_data()
    train, test = y.iloc[:80], y.iloc[80:]
    fit_and_diagnose_models(y, train, test, show_plots=True)
