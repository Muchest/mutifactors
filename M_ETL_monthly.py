"""ETL.py

This script contains the functions required for the entire ETL (Extract, Transform, Load) process of structured data
download_prc_to_csv() used to download historical stock price data
download_fa_indicator_to_csv() used to download financial indicator data required for stocks
"""

import akshare as ak
import pandas as pd
import numpy as np
import os
import config as cfg
from datetime import datetime,timedelta
import time
import random

# Download historical market data required for stocks
def download_prc_to_csv(start,end,tickers = cfg.TICKERS2):
    for i in tickers:
        print(f"Processing historical market data：{i}")
        pth = os.path.join(cfg.DATADIR,f'{i}_prc.csv')
        df = ak.stock_zh_a_hist(symbol=i, period="daily", start_date=start, end_date=end, adjust="")
        df.to_csv(pth)

# Download financial indicator data required for stocks
def download_fa_indicator_to_csv(start_year,tickers = cfg.TICKERS2):
    for i in tickers:
        try:
            print(f"Processing financial indicator data：{i}")
            pth = os.path.join(cfg.DATADIR, f'{i}_fa_ind.csv')
            df = ak.stock_financial_analysis_indicator(symbol=i, start_year=start_year)
            if df is None or df.empty:
                print(f"{i} No data returned, skip")
                continue
            df.to_csv(pth)
            delay = random.uniform(2, 4)
            print(f"Wait for {delay:.2f} seconds...")
            time.sleep(delay)
        except Exception as e:
            print(f"Process {i} error：{e}")

#  Calculate the 'return', 'vol', 'momentum', 'amihud' indicators for all stocks in the historical price file and combine them in a table
def get_tick_indicators(start, end, tickers=cfg.TICKERS2):
    all_data = {}
    indicators = ['return', 'vol', 'momentum', 'amihud','换手率']

    for ticker in tickers:
        try:
            pth = os.path.join(cfg.DATADIR, f'{ticker}_prc.csv')
            df = pd.read_csv(pth, index_col=0)

            df['日期'] = pd.to_datetime(df['日期'])
            df.set_index('日期', inplace=True)

            # Advance the momentum indicator by 1 day
            df_mom = df.loc[(pd.to_datetime(start) - timedelta(days=1)):end]
            df = df.loc[start:end]

            result = pd.DataFrame(index=pd.date_range(start=start, end=end, freq='ME'))
            result.index.name = '日期'
            result['ticker'] = ticker

            # return
            if 'return' in indicators:
                df['return'] = df['收盘'].pct_change()
                monthly_return = df['return'].resample('ME').mean()
                monthly_return = monthly_return.fillna(monthly_return.mean())
                result['return'] = monthly_return

            # vol
            if 'vol' in indicators:
                df['log_return'] = np.log(df['收盘'] / df['收盘'].shift(1))
                monthly_vol = df['log_return'].resample('ME').std()
                monthly_vol = monthly_vol.fillna(monthly_vol.mean())
                result['vol'] = monthly_vol

            # momentum
            if 'momentum' in indicators:
                monthly_close = df_mom['收盘'].resample('ME').last()
                momentum = monthly_close.pct_change(fill_method=None, periods=1)
                momentum = momentum.fillna(momentum.mean())
                result['momentum'] = momentum

            # amihud
            if 'amihud' in indicators:
                df['abs_log_return'] = np.log(df['收盘'] / df['收盘'].shift(1)).abs()
                df['成交额'] = df['成交额'].replace(0, np.nan)
                df['amihud'] = df['abs_log_return'] / df['成交额']
                df['amihud'] = df['amihud'].replace([np.inf, -np.inf], np.nan)
                monthly_amihud = df['amihud'].resample('ME').mean()
                monthly_amihud = monthly_amihud.fillna(monthly_amihud.mean())
                result['amihud'] = monthly_amihud

            # turnover rate
            if'换手率' in indicators:
                mothly_turnover = df['换手率'].resample('ME').mean().bfill().ffill()
                result['turnover'] = mothly_turnover

            result = result.reset_index()
            all_data[ticker] = result

        except Exception as e:
            print(f'[{ticker}] error: {e}')

    # Merge all stock data
    df_all = pd.concat(all_data.values(), ignore_index=True)
    df_all = df_all.rename(columns={'日期':'date'})
    df_all = df_all.sort_values('date')
    return df_all

# Organize the Debt to Asset Ratio (DAR) and return on equity (ROE) of each stock
def get_tick_DAR_ROE(start,end,tickers=cfg.TICKERS2):
    all_data = []
    for ticker in tickers:
        try:
            pth = os.path.join(cfg.DATADIR,f'{ticker}_fa_ind.csv')
            df = pd.read_csv(pth, index_col=[0])
            df['日期'] = pd.to_datetime(df['日期'])
            df.set_index('日期', inplace=True)
            df = df.loc[start:end, ['净资产报酬率(%)','资产负债率(%)']]
            df = df.rename(columns={
                '资产负债率(%)': 'DAR',
                '净资产报酬率(%)': 'ROE'
            })
            df['ticker'] = ticker
            df = df.reset_index()[['日期', 'ticker', 'ROE', 'DAR']]
            all_data.append(df)

        except Exception as e:
            print(f"[{ticker}] error: {e}")
    df_all = pd.concat(all_data, ignore_index=True)
    df_all = df_all.rename(columns={'日期': 'date'})
    # df_all = df_all.sort_values(['ticker', 'date'])
    df_all = df_all.sort_values('date')
    return df_all   #返回的是dataframe

# Sort out dividend yield (DY) and earnings per share to stock ratio (EP)
def get_tick_DY_EP(start,end):
    df = pd.read_excel(os.path.join(cfg.DATADIR,'cap1005002.xlsx'), dtype={'time': str})
    df['time']= pd.to_datetime(df['time'])
    df = df.rename(columns={'time':'date'})
    df['代码'] = df['代码'].str.split('.').str[0]
    df = df[df['代码'].isin(cfg.TICKERS2)]
    df = df.drop(columns=['名称', '上市日期', '最新市值 亿元'], errors='ignore')
    df['EP'] = 1 / df['市盈率'].replace(0, np.nan)
    df.set_index('date', inplace=True)
    df = df.sort_index()
    df = df.loc[start:end]
    df = df.rename(columns={'代码': 'ticker', '股息率%': 'DY'})
    df = df.reset_index()[['date', 'ticker', 'DY', 'EP']]
    df.sort_values(by='date', inplace=True)
    return df   #return dataframe

# Save the indicator data of each stock as a separate file
def save_tick_data(start,end, tickers=cfg.TICKERS2):
    df_ind = get_tick_indicators(start, end, tickers=cfg.TICKERS2)
    df_dar_roe = get_tick_DAR_ROE(start, end, tickers=cfg.TICKERS2)
    df_dy_ep = get_tick_DY_EP(start, end)
    data = {'prc_ind':df_ind, 'dar_roe':df_dar_roe, 'dy_ep':df_dy_ep}
    for name,df in data.items():
        df.to_csv(os.path.join(cfg.OUTPUT,f'{name}.csv'), index=False)
    print('All files saved.')

# Merge data
def concat_all_data():
    df_ind = pd.read_csv(os.path.join(cfg.OUTPUT,'prc_ind.csv'))
    df_dar_roe = pd.read_csv(os.path.join(cfg.OUTPUT,'dar_roe.csv'))
    df_dy_ep = pd.read_csv(os.path.join(cfg.OUTPUT,'dy_ep.csv'))
    for df in [df_ind, df_dar_roe, df_dy_ep]:
        df['date'] = pd.to_datetime(df['date'])
        df['ticker'] = df['ticker'].astype(str)

    df_merged = pd.merge(df_ind, df_dar_roe, on=['date','ticker'], how='left')
    df_merged = pd.merge(df_merged, df_dy_ep, on=['date','ticker'], how='left')

    df_merged['quarter'] = df_merged['date'].dt.to_period('Q')

    quarterly_cols = ['ROE', 'DAR', 'DY', 'EP']
    df_merged = df_merged.sort_values(['ticker', 'date'])
    df_merged[quarterly_cols] = (
        df_merged.groupby(['ticker', 'quarter'])[quarterly_cols].bfill().ffill()
    )

    df_merged.drop(columns='quarter', inplace=True)

    df_merged[['return', 'vol', 'momentum', 'amihud','turnover', 'ROE', 'DAR', 'DY', 'EP']] = (
        df_merged[['return', 'vol', 'momentum', 'amihud','turnover', 'ROE', 'DAR', 'DY', 'EP']]
        .bfill().ffill()
    )

    df_merged.to_csv(os.path.join(cfg.OUTPUT,'data_all.csv'), index=False)

    df_shift = df_merged.copy()
    df_shift = df_shift.sort_values(["ticker", "date"])
    df_shift["return_next"] = df_shift.groupby("ticker")["return"].shift(-1)
    df_shift = df_shift.dropna(subset=["return_next"])

    df_shift.to_csv(os.path.join(cfg.OUTPUT,'data_shift.csv'), index=False)

    print('All data has been saved to one CSV file.')

# Main program
if __name__ == "__main__":
    start = '20100101'
    end = '20250331'
    start_year = '2015'
    # download_prc_to_csv(start, end, tickers=cfg.TICKERS2)
    # download_fa_indicator_to_csv(start_year=start_year,tickers=cfg.TICKERS2)
    save_tick_data(start, end, tickers=cfg.TICKERS2)
    concat_all_data()


