# U.S. population fixture provenance

Each CSV uses `year,population`; population is in people. The loader reads only
these local files. The official sources below were checked on 2026-12-13 (UTC).

| File | Role | Source |
| --- | --- | --- |
| `population.csv` | Textbook training history: 1910–2000 by decade | [Lab task §2, problem VI.9.29](../lab4_agent_task_updated.md#2-исходные-данные), transcribed unchanged |
| `population_control.csv` | Textbook holdout: 2010, **308,745,538** | Same task; never a textbook training point |
| `population_modern_census.csv` | Modern training extension: 2010, **308,745,538**; 2020, **331,449,281** | U.S. Census Bureau [2020 Census results release CB21-CN.30](https://www.census.gov/newsroom/press-releases/2021/2020-census-apportionment-results.html), which reports both decennial resident totals; see also [2010 results, Table 2](https://www.census.gov/data/tables/2010/dec/2010-apportionment-data.html) |
| `population_modern_control.csv` | Modern holdout: 2025, **341,784,857** | U.S. Census Bureau [Vintage 2025 annual resident estimates](https://www.census.gov/data/tables/time-series/demo/popest/2020s-national-total.html), [NST-EST2025-ALLDATA.csv](https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/state/totals/NST-EST2025-ALLDATA.csv), `SUMLEV=010`, `NAME=United States`, `POPESTIMATE2025`; [released January 27, 2026](https://www.census.gov/newsroom/press-releases/2026/population-growth-slows.html) |

The modern history combines the ten unchanged textbook observations with the
two independently sourced census observations, giving 12 decennial nodes from
1910 to 2020. The official 2010 count happens to equal the textbook control;
its copies have different roles in the two experiments.

The 2010 and 2020 census values are April 1 **counts**. The July 1, 2025
value is the Bureau's annual national **estimate** for the same modern
resident geography: the 50 states and the District of Columbia, excluding
Puerto Rico and other territories. These are resident totals, not congressional
apportionment totals, which include certain overseas personnel and dependents
and exclude D.C. The 2025 benchmark is three months later than an April-to-April
five-year horizon. It is calculated from births, deaths and migration and may
be revised in later vintages. A residual against it is a difference from the
published estimate, not an error against an exact 2025 census count. The
year-only model does not correct for this timing difference. The older textbook
values are retained as given; no attempt is made to harmonize historical census
dates or geographic coverage with the modern data.

## If a comparable 2025 value is unavailable

Manually source a published U.S. Census Bureau resident population count or
estimate for a year strictly after the last modern training year (2020).
Replace the single data row in `population_modern_control.csv`. Record here
why the 2025 value was replaced, the control year and population, the official
source URL and release or vintage, the retrieval and reference dates, the
population definition and geography, and any limits to comparability with the
training counts. The loader works offline and does not choose, fetch, or
generate a replacement. The control affects only the final modern forecast
and its errors; historical degree selection still uses only data through 2020.

If no suitable control is available, omit `population_modern_control.csv`.
With the modern census extension present, modern historical validation still
runs, but there is no final modern forecast table. Without the extension,
omit both modern CSVs to run just the textbook study.
