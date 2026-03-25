import numpy as np
from scipy.linalg import eigh
import pandas as pd

# Paths
excel_file = 'Corr_202602ME.xlsm'  
csv_file = 'opt_corr_HK.csv' #opt_corr_HK.csv opt_corr_US.csv 

# Load tickers from Val_Corr, Val_Corr_US
df_excel = pd.read_excel(excel_file, sheet_name='Val_Corr', header=0, index_col=0)
tickers = df_excel.columns.tolist()
num_tickers = len(tickers)
print("Mapped Tickers:", tickers)

# Load matrix
corr_matrix = np.genfromtxt(csv_file, delimiter=',')
print("Matrix shape:", corr_matrix.shape)
if corr_matrix.shape[0] != num_tickers:
    raise ValueError("Matrix size mismatch with tickers.")

# Symmetric and unit diagonal
corr_matrix = (corr_matrix + corr_matrix.T) / 2
np.fill_diagonal(corr_matrix, 1.0)

# Eigendecomposition
eigenvalues, eigenvectors = eigh(corr_matrix)
neg_indices = np.where(eigenvalues < 0)[0]

# Find contributors per negative eig
contributors = {}
for idx in neg_indices:
    eigval = eigenvalues[idx]
    vec = eigenvectors[:, idx]
    abs_vec = np.abs(vec)
    sorted_idx = np.argsort(abs_vec)[::-1]
    top_count = min(10, num_tickers)
    top_tickers = [tickers[sorted_idx[k]] for k in range(top_count)]
    contributors[idx] = set(top_tickers)
    print(f"\nNegative eig {idx+1}: {eigval}")
    print(f"Top {top_count} contributors: {top_tickers}")

# Map overlaps (intersection across all negatives)
if len(contributors) > 1:
    overlapping = set.intersection(*contributors.values())
    print("\nOverlapping main contributors across negative eigenvalues:", list(overlapping))
else:
    overlapping = set()
    print("\nOnly one negative eigenvalue—no overlaps to map.")

# Cross-check missing data in Hist_Spot for overlaps (or all if none)
if overlapping:
    check_tickers = list(overlapping)
else:
    check_tickers = tickers  # Fallback
df_hist = pd.read_excel(excel_file, sheet_name='Hist_Spot') #Hist_Spot, Hist_Spot_US
dates = df_hist['Dates'].dropna().unique()
total_days = len(dates)
missing_by_ticker = {}
for ticker in check_tickers:
    # Map ticker to Inst_Code (e.g., '700 HK Equity' -> 'Stk_00700.HK')
    inst_code = next((code for code in df_hist['Inst_Code'].unique() if ticker in code), None)
    if inst_code:
        ticker_data = df_hist[df_hist['Inst_Code'] == inst_code]
        missing_days = total_days - len(ticker_data.dropna(subset=['PX_LAST']))
        missing_by_ticker[ticker] = missing_days
print("\nMissing data days (potential cause) for overlapped/checked tickers:", missing_by_ticker)
if any(v > 0 for v in missing_by_ticker.values()):
    print("Recommendation: Fill gaps in Hist_Spot for these—missing data likely causing negatives per paper.")