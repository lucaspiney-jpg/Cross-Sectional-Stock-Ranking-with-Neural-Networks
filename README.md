# Cross-Sectional-Stock-Ranking-with-Neural-Networks

# Cross-Sectional Stock Ranking with Neural Networks

**Can a neural network pick stocks, or does it just pick up market exposure?**

A walk-forward machine-learning study that ranks 113 US large-cap stocks by next-month return using PyTorch, then decomposes the resulting long-short strategy to test whether its returns come from genuine stock-picking skill or from hidden factor exposure.

**Tools:** Python · PyTorch · pandas · yfinance · scikit-learn · statsmodels · matplotlib

---

## Key finding

The MLP long-short portfolio returned **10.1% a year after costs (Sharpe 0.47)**, but a factor regression shows the return is **fully explained by market and momentum exposure, with zero alpha**.

| Out-of-sample, 2018–2026 (105 months) | MLP | Linear | Momentum |
|---|---|---|---|
| Mean Information Coefficient | 0.016 | 0.010 | −0.001 |
| IC t-statistic | 0.80 | 0.44 | −0.05 |
| Net annual return | 10.1% | 11.4% | 3.2% |
| Net Sharpe ratio | 0.47 | 0.45 | 0.11 |
| Max drawdown | −23.1% | −25.5% | −61.5% |
| Avg monthly turnover | 2.59× | 2.82× | 1.09× |
| Avg portfolio beta | 0.74 | 0.82 | 0.20 |

**Factor regression of MLP net returns** (Newey–West standard errors):

| | Coefficient | t-stat |
|---|---|---|
| Alpha (annualised) | −0.98% | −0.20 |
| Market (SPY) | 0.68 | 6.70 |
| Momentum | 0.32 | 3.83 |

### Why this happened
The model was trained on 2010–2021, a long bull market in which **high-beta stocks beat low-beta stocks** simply by amplifying the market's gains. Ranking the target removed the *level* of the market from the target, but not each stock's *sensitivity* to it, so the network learned to favour high-beta stocks. The result:

- A "dollar-neutral" portfolio with an **average beta of 0.74**, rising to about **2.0 by 2026**
- A **36% net long position in Tech**, net short Healthcare, Consumer and Utilities
- **78% of total returns from just two years** (2023 and 2025), both strong years for high-beta tech
- Skill concentrated only in the top decile; deciles 1–8 are indistinguishable

## Method

### 1. Data
- Daily adjusted prices and volume from Yahoo Finance, January 2009 to November 2026
- 115 large-cap US stocks across 10 sectors, plus SPY as the market benchmark
- Quality filter: data from January 2010 and fewer than 2% missing days, which leaves **113 stocks**

### 2. Features
Seven signals from the asset-pricing literature, computed daily and sampled at each month-end using only past data:

| Feature | Definition |
|---|---|
| 12-1 momentum | Return from $t-252$ to $t-21$ trading days |
| 3-month momentum | Return over the last 63 trading days |
| 1-month reversal | Return over the last 21 trading days |
| Volatility | 60-day realised volatility, annualised |
| Beta | 252-day beta to SPY |
| Volume trend | 20-day / 120-day average volume |
| Distance from 52-week high | $P_t / \max_{252\text{d}} P$ |

### 3. Target and normalisation
- All features are **rank-normalised within each month** to $[-1, 1]$, which removes market-wide effects and outliers
- Target: the **cross-sectional rank of the next-month return**

### 4. Model and training
- **MLP:** $7 \rightarrow 32 \rightarrow 16 \rightarrow 1$ with ReLU and 20% dropout (801 parameters)
- **Loss:** MSE on ranked targets; **optimiser:** AdamW ($\text{lr} = 10^{-3}$, weight decay $10^{-4}$)
- **Walk-forward validation:** for each test year $Y$ from 2018 to 2026, train on 2010 to $Y-2$, early-stop on $Y-1$, test on $Y$, with a 1-month embargo between blocks
- **Ensemble:** 5 random seeds per fold, with predictions averaged
- **Baselines:** linear regression on the same features, and 12-1 momentum alone

### 5. Evaluation
- **Information Coefficient:** monthly Spearman correlation between predicted and realised ranks, with ICIR and t-statistics
- **Paired t-tests** on monthly IC differences between models

### 6. Backtest
- Long the top 10%, short the bottom 10%, equal-weighted, rebalanced monthly
- 10 bps transaction cost per unit of turnover

### 7. Robustness
- Year-by-year performance
- Factor regression on market and momentum returns (Newey–West standard errors)
- Net sector exposure
- Ex-ante portfolio beta, $\beta^P_t = \sum_i w_{i,t}\,\beta_{i,t}$

---

## Limitations

- **Survivorship bias:** the universe is today's large caps, not point-in-time index membership
- **Small universe:** about 11 stocks per side, so ICs and returns are noisy (an IC of 0.016 would need roughly 57 years of data to reach $t = 2$)
- **Simplified execution:** trades at the signal-day close, flat costs, no short-borrowing fees, monthly weight drift ignored
- **Price-only features:** no fundamental, sentiment or alternative data
