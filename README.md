# Quant projects in FX and equities

Three small, honest projects by a Monash Banking and Finance student. Each one asks a plain question, tests it without look-ahead, and says what the result does and doesn't show. The shared code in `quant/` is covered by tests that run on every push.

| # | Project | Question | Notebook |
|---|---|---|---|
| 1 | Moving-average trend rule | Does a 20/100 day trend rule make money on AUD/NZD? | `Project_1_AUD_NZD_moving_average_backtest.ipynb` |
| 1b | The same rule with interest carry | Does earning the AU–NZ interest gap change the verdict? | `notebooks/01b_ma_crossover_with_carry.ipynb` |
| 2 | Monte Carlo Value at Risk | How much could a 60/40 ASX 200 / S&P 500 portfolio lose on a bad day, and can we trust that number? | `notebooks/02_monte_carlo_var.ipynb` |
| 3 | Pairs trading | Are AUD/USD and NZD/USD tied closely enough to trade the gap? | `notebooks/03_pairs_trading.ipynb` |

Open any notebook in Google Colab and choose **Runtime → Run all**. It downloads prices with `yfinance` and pulls in the helpers from this repo.

## Project 1: Does a moving-average trend rule work on AUD/NZD?

**Short answer:** No. From 2010 to 2023 every one of 14 window pairs lost money after costs.
All 14 then made money from 2024 to 2026, but only because AUD/NZD went into a strong trend.

![Chart](download.png)

### Method
- Daily AUD/NZD closes from Yahoo Finance, 2010 to Dec 2026
- Long when the fast moving average is above the slow one, otherwise in cash
- Trades the next day (no look-ahead), 2 bp cost each time the position changes
- Windows chosen on 2010 to 2023, tested on 2024 onward

### Results (20/100 rule, full period)
| | Strategy | Buy & hold |
|---|---|---|
| CAGR | -0.6% | -0.2% |
| Volatility | 4.1% | 6.1% |
| Sharpe | -0.13 | 0.00 |
| Max drawdown | -22.6% | -27.1% |

### What I learned
- A cross that ranges for years punishes trend rules.
- Good out-of-sample numbers can reflect the market regime rather than skill.

## Project 1b: Adding interest carry

Holding AUD/NZD earns the Australian cash rate and gives up the New Zealand OCR. Project 1 ignored this. Project 1b adds it day by day, using the policy rate changes in `data/policy_rates.csv`, including weekends, and compares the rule with and without carry on the same windows.

*Results: to be added after the first full run.*

## Project 2: Monte Carlo Value at Risk

A 60/40 portfolio of the ASX 200 and the S&P 500 held in Australian dollars, measured three ways:

- **Historical VaR:** the loss not exceeded on 99% of past days.
- **Parametric VaR:** assumes returns are normal.
- **Monte Carlo VaR:** simulates 20,000 one-day and ten-day outcomes, either by resampling real past days (keeps fat tails) or from a normal distribution.
- **Expected Shortfall:** the average loss on the worst 1% of days.
- **Kupiec backtest:** forecasts each day's VaR from the previous 500 days only, counts how often losses broke through, and tests whether that matches the 1% the model promised.

*Results: to be added after the first full run.*

## Project 3: Pairs trading AUD/USD and NZD/USD

- Estimates the hedge ratio on 2010–2019 only and runs an Engle-Granger cointegration test on that period.
- Checks stability with rolling three-year windows and the spread's half-life.
- Trades the spread from 2020 with a z-score rule (enter at ±2, exit at ±0.5), acting the next day, after 2 bp costs.
- Tests whether the result holds across other entry thresholds, so a lucky setting isn't mistaken for an edge.

*Results: to be added after the first full run.*

## Code

- `quant/backtest.py`: trend rule, carry and performance statistics
- `quant/var.py`: VaR three ways, Expected Shortfall, rolling forecasts and the Kupiec test
- `quant/pairs.py`: hedge ratio, ADF and Engle-Granger tests, half-life, z-score positions and the pair backtest
- `tests/`: 18 tests on toy data where the right answer is known (for example, 99% VaR of a normal with 1% volatility is about 2.33%)

Run the tests locally with `pip install -r requirements.txt` then `pytest`.

## Data and limitations
- Prices are Yahoo Finance daily closes (mid prices, no bid-ask spread beyond the stated cost).
- `data/policy_rates.csv`: RBA cash rate target changes from the RBA's cash rate table. RBNZ OCR changes from public announcement records; the July 2026 RBNZ date is approximate. Policy rates stand in for what a broker would pay or charge on a position.
- These are learning projects, not investment advice.
