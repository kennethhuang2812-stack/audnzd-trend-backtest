# Does a moving-average trend rule work on AUD/NZD?

**Short answer:** No. From 2010 to 2023 every one of 14 window pairs lost money after costs.
All 14 then made money from 2024 to 2026, but only because AUD/NZD went into a strong trend.

![Chart](download.png)
## Method
- Daily AUD/NZD closes from Yahoo Finance, 2010 to Dec 2026
- Long when the fast moving average is above the slow one, otherwise in cash
- Trades the next day (no look-ahead), 2 bp cost each time the position changes
- Windows chosen on 2010 to 2023, tested on 2024 onward

## Results (20/100 rule, full period)
| | Strategy | Buy & hold |
|---|---|---|
| CAGR | -0.6% | -0.2% |
| Volatility | 4.1% | 6.1% |
| Sharpe | -0.13 | 0.00 |
| Max drawdown | -22.6% | -27.1% |

## What I learned
- A cross that ranges for years punishes trend rules.
- Good out-of-sample numbers can reflect the market regime rather than skill.

## Limitations
- Spot prices only. The AUD-NZD interest-rate difference (carry) is not included.
- Long-or-cash only, with no shorting or position sizing.
