# Index tracker for corporate bonds

Builds a portfolio that follows a global corporate bond index (about 18,000 bonds
from more than 2,000 issuers) with 1,000 to 2,000 bonds, buying only from a list
of buyable bonds. It also rebalances an existing portfolio to a new index and lists
the trades. You select the Excel files in the app, change any limit, press **Build
portfolio** or **Rebalance**, look at the result in the app and download it as Excel.

## Start

In a terminal (on Windows: the Anaconda Prompt), in the folder with `app.py`:

```
conda env create -f environment.yml
conda activate bondtracker
streamlit run app.py
```

The first line is needed only once. The app opens in the browser at
http://localhost:8501. To stop it, press Ctrl+C in the terminal. After replacing
the program files with a newer version, stop the app and start it again.

Switch on **Use example data** to try the app without your own files. The example
files can be downloaded there and show the expected format.

## Files

Excel (`.xlsx`, `.xlsm`, `.xls`, `.xlsb`) or `.csv`, one row per bond. The app
suggests which column holds what and shows it; you can change every choice.

**Index file**: all bonds of the index, including those that cannot be bought.

| Column | Needed | Notes |
| --- | --- | --- |
| Bond ID | yes | ISIN, CUSIP or any other ID used in all files |
| Index weight | yes | in percent, as a fraction or in basis points |
| Ticker | yes | defines the issuer |
| Duration | yes | |
| Maturity | yes | date or years |
| Currency, rating, sector (Level 3), seniority | no | without the column, that limit is not applied |

**Buyable list** (optional): the bonds that can be bought. Only the bond ID is
needed. For nominals, also the dirty price in base currency, the minimum amount
and the minimum increment. Instead of a second file, the index file can have a
yes/no column for buyable bonds and the price columns.

**Current portfolio** (only to rebalance): the bonds held now.

| Column | Needed | Notes |
| --- | --- | --- |
| Bond ID | yes | the same kind of ID as in the index file |
| Nominal, market value or weight | one of them | with nominals, the trades are nominals |
| Dirty price or market value in base currency | for some bonds | for held bonds without a price in the other two files |
| Minimum amount, minimum increment | no | without them in any file, a held bond is kept or sold completely |

The Excel file from this app can be used as the current portfolio as it is. Totals
are ignored. Cash lines are ignored too, but the app points them out.

If the index weights do not add up to 100%, the app asks why. It never rescales
them silently.

## Limits

All limits are hard, and each can be changed or switched off on the left side of
the app.

| Limit | Default | Meaning |
| --- | --- | --- |
| Issuer overweight | 0.20% | per ticker, all currencies together |
| Duration | ±0.02 years | portfolio minus index |
| Maturity bucket weight | ±0.10% | buckets 1-3, 3-5, 5-7, 7-10, 10-15, 15-20, 20-30 and over 30 years, changeable |
| Currency weight | ±0.10% | |
| Currency duration | ±0.02 years | weight times duration of the bonds in each currency |
| Rating weight | ±0.50% | AAA, AA+, AA, ... BBB- |
| Sector weight | ±0.50% | |
| Seniority weight | ±0.50% | Senior, Subordinated |
| Maximum number of bonds | 2,000 | |
| Smallest position or trade | 0.01% | when rebalancing, a complete position can always be sold |
| Largest position | off | |
| Maximum turnover | off | only when rebalancing: purchases plus sales, divided by two |

Within the limits, the portfolio is kept as close to the index as possible, and
overweights are spread over many issuers instead of a few at the limit.

If the limits cannot all be met, the app says so, names the limits that are
missed and explains why. The issuer limit, the maximum number of bonds, the lot
sizes and the money available still hold in that case.

### How the issuer limit is measured

Portfolio weight of the ticker minus its index weight, over all currencies. The
index weight is the sum of the weights in your index file, including bonds that
cannot be bought. You can see it per issuer under **Index weight per issuer, as
read from the file** and in the column **Index %** of the Excel sheet *Issuers*.

- Tickers of one issuer that only differ in a country or currency ending (`BAC US`,
  `BAC LN`, `BAC_EUR`) are combined. The limit holds for each of them and for the
  issuer as a whole.
- Bonds without a ticker are not bought. If one is held, rebalancing sells it.
- Weights are shares of the whole portfolio including cash. If the portfolio is
  fully invested (at most 0.05% cash), the limit also holds for shares of the
  invested amount.

## Rebalancing

Select the new index file, the new buyable list and the current portfolio, and
press **Rebalance**. The result is two lists, in the app and in the Excel file:

- **Trades**: what to buy (positive) and to sell (negative) of each bond.
- **Target portfolio**: the current portfolio plus the trades.

The target portfolio has to meet the same limits as a new portfolio, measured
against the new index. The check shows every limit before and after the trades. The
app looks for a small number of trades of a sensible size, so it leaves small
deviations within the limits alone if removing them is not worth the trades.

- Bonds that are no longer in the index are sold completely, unless **Allow buyable
  bonds that are not in the index** is ticked.
- Only bonds of the buyable list are bought. Held bonds that are not on the list are
  kept or sold.
- A trade is at least the minimum amount, then whole increments. A position can also
  be sold completely, otherwise at least the minimum amount of it is left.
- The portfolio is valued at the dirty prices of the new files. **Cash to invest (+) or
  pay out (-)** is added to that value, and the trades invest or raise this amount.
- With a **Maximum turnover**, the app gets as close to the limits as this allows and
  says what is missed. It goes above the maximum only if the issuer limit, the largest
  position, the maximum number of bonds, a payout or bonds that have to be sold leave
  no other way.

## Weights or nominals

Without a portfolio value the result has weights. With a portfolio value, and with
price, minimum amount and minimum increment in the files, it has nominals that can
be traded: at least the minimum amount, then whole increments. All limits are
applied to these rounded nominals. If one of the columns is missing, the app says
so and shows weights.

When rebalancing, the value comes from the current portfolio. The trades are
nominals if the current portfolio has nominals and the files have the three columns,
otherwise weights.

Large lots can make a limit impossible for a small portfolio. JPY bonds, for
example, often trade in lots of 100 million yen.

## The check after every run

After every run the app reads the finished Excel file again and compares it with
your input files, without using any number from the optimizer. Only this check
decides whether a limit is shown as met.

## Tests

```
pytest
```

takes a few minutes. The tests build portfolios with many different settings and
calculate the issuer overweights separately from the program.

## Program files

| File | Content |
| --- | --- |
| `app.py` | the app |
| `fi_optimizer/settings.py` | all limits and settings with their defaults |
| `fi_optimizer/data.py` | reads the files, finds the columns, checks the data |
| `fi_optimizer/optimizer.py` | chooses the bonds and rounds to lots (HiGHS solver in SciPy) |
| `fi_optimizer/rebalance.py` | finds the trades for an existing portfolio |
| `fi_optimizer/run.py` | from the files to the checked result |
| `fi_optimizer/audit.py` | the check after every run |
| `fi_optimizer/report.py` | result tables and Excel file |
| `fi_optimizer/charts.py` | charts |
| `fi_optimizer/demo.py` | example data, entirely invented |
