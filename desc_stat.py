import pandas as pd
import config as cfg
import os
from tabulate import tabulate
# Load data
file_path = os.path.join(cfg.OUTPUT, 'data_shift.csv')
df = pd.read_csv(file_path)

# Generate descriptive statistical matrix with two decimal places retained
desc_stats = df.describe().T.round(4)

print(desc_stats)

perf_metrics_str = tabulate(desc_stats, headers='keys', tablefmt='pretty', showindex=True)
print(perf_metrics_str)

desc_stats.to_csv(os.path.join(cfg.OUTPUT, 'desc_stats_2dec.csv'))