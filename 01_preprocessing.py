
import os
import pandas as pd


def load_and_prepare_data(save_csv=True):
    """Memuat atau mengagregasi dataset frekuensi serangan siber harian (100 hari)."""
    print("=" * 72)
    print("MODUL 1: PEMUATAN & PRA-PEMROSESAN DATA")
    print("=" * 72)

    xlsx_candidates = ['dataset_serangan_siber.xlsx']
    csv_candidates = ['dataset_serangan_siber.csv']
    raw_candidates = ['dataset_serangan_siber.csv']

    xlsx_clean = next((f for f in xlsx_candidates if os.path.exists(f)), None)
    csv_clean = next((f for f in csv_candidates if os.path.exists(f)), None)
    raw_file = next((f for f in raw_candidates if os.path.exists(f)), None)

    if xlsx_clean is not None:
        print(f"Membaca dataset siap analisis : {xlsx_clean}")
        df_raw_xl = pd.read_excel(xlsx_clean, sheet_name='Data_Harian_100_Hari', skiprows=3)
        df = df_raw_xl[df_raw_xl['No (t)'].notna()][['Date', 'Attack_Count']].copy()
    elif csv_clean is not None:
        print(f"Membaca dataset siap analisis : {csv_clean}")
        df = pd.read_csv(csv_clean)
    elif raw_file is not None:
        print(f"Mengolah langsung dari dataset mentah : {raw_file}")
        df_raw = pd.read_csv(raw_file)
        df_raw['Timestamp'] = pd.to_datetime(df_raw['Timestamp'], errors='coerce')
        df_raw = df_raw.dropna(subset=['Timestamp']).copy()
        df_raw['Date'] = df_raw['Timestamp'].dt.floor('D')

        # Agregasi jumlah serangan per hari kalender
        daily_counts = df_raw.groupby('Date').size().rename('Attack_Count')
        full_calendar = pd.date_range(
            start=daily_counts.index.min(),
            end=daily_counts.index.max(),
            freq='D'
        )
        daily_complete = daily_counts.reindex(full_calendar, fill_value=0).reset_index()
        daily_complete.columns = ['Date', 'Attack_Count']

        # Irisan 100 titik waktu berurutan (2023-01-01 s.d. 2023-04-10)
        df = daily_complete[
            (daily_complete['Date'] >= '2023-01-01') &
            (daily_complete['Date'] <= '2023-04-10')
        ].copy()
        df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')
        df = df.sort_values('Date').reset_index(drop=True)
    else:
        raise FileNotFoundError(
            "Dataset tidak ditemukan. Letakkan 'dataset_serangan_siber.xlsx' atau "
            "'dataset_serangan_siber.csv' "
            "di folder kerja proyek."
        )

    # Validasi tipe data & kelengkapan kalender harian
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    df['Attack_Count'] = df['Attack_Count'].astype(int)

    expected_dates = pd.date_range(start=df['Date'].min(), end=df['Date'].max(), freq='D')
    missing_dates = set(expected_dates) - set(df['Date'])

    if save_csv and not os.path.exists('dataset_serangan_siber.csv'):
        df_out = df.copy()
        df_out['Date'] = df_out['Date'].dt.strftime('%Y-%m-%d')
        df_out.to_csv('dataset_serangan_siber.csv', index=False)
        print("Dataset bersih disimpan ke    : dataset_serangan_siber.csv")

    print(f"Jumlah observasi              : {len(df)} titik waktu")
    print(f"Rentang tanggal               : {df['Date'].min().strftime('%Y-%m-%d')} s.d. {df['Date'].max().strftime('%Y-%m-%d')}")
    print(f"Tanggal hilang (missing)      : {len(missing_dates)} hari")
    print(f"Total insiden serangan        : {df['Attack_Count'].sum():,} kejadian\n")

    df = df.set_index('Date')
    df.index.freq = 'D'
    return df['Attack_Count']


if __name__ == '__main__':
    y = load_and_prepare_data()
