""" config.py

Project directory and stock content configuration file
"""

import os
import pandas as pd

PRJDIR = r'E:\Data\留学\UNSW\FINS5568\project_files\LMV_factors'
DATADIR = os.path.join(PRJDIR, 'original_data')
OUTPUT = os.path.join(PRJDIR, 'structured_data')

tickers = pd.read_excel(os.path.join(DATADIR, 'elected_stocks.xlsx'),dtype={'ticker':str})
tickers['ticker'] = tickers['ticker'].str.split('.').str[0]
TICMAP = dict(zip(tickers.iloc[:,0],tickers.iloc[:,1]))
TICKERS = sorted(TICMAP.keys())
missing_stocks = ['002226', '002268', '002273', '002292', '002315', '300002', '300009', '300012', '601139']
TICKERS2 = [item for item in TICKERS if item not in missing_stocks]


