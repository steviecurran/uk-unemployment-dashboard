# UK Unemployment Trends Dashboard (2013–2022)

An interactive Plotly Dash dashboard analysing UK unemployment claims across regions and local councils, built from official DWP (Department for Work and Pensions) data.

![Dashboard](assets/images/dashboard_comparison.png)

## Overview

This project analyses unemployment claimant data published by the [Department for Work and Pensions](https://www.gov.uk/government/organisations/department-for-work-pensions/about/statistics), covering January 2013 to August 2022 — the final release of this statistical series before claimants migrated to Universal Credit. Despite the limited window, the data captures the sharp impact of the Covid-19 pandemic on unemployment claims, along with stark and statistically significant differences in unemployment rates between neighbouring councils.

## Dashboard Features

The dashboard has three pages:

- **By Region** — Claimant counts across UK regions, filterable by year and month (2013–2022). Clearly shows the pandemic-driven spike from 1.4 to 2.6 million claimants, March–May 2020.
- **By Council** — Choropleth map of all 374 UK councils (excluding Northern Ireland, which was not included in the source data; council-level data begins in 2017), broken down by age group (16–24 vs. other). Includes a summary table showing each council's contribution to the UK total, along with lowest, highest and median values.
- **Comparisons** — Combines claimant data with population estimates (England, Wales and Scotland) to calculate normalised unemployment rates per council, enabling fair comparisons between councils of different sizes.

## Data Processing

The source spreadsheets arrived in inconsistent formats and required a Python cleaning pipeline to:

- Standardise inconsistent council naming conventions across datasets

- Handle council boundary changes over the time period (e.g. several Cumbrian councils were later amalgamated into Cumberland) — rather than averaging these in a way that could mislead, they are shown as a comparison plot alongside the highlighted council

- Merge claimant and population data to enable per-capita normalisation

## Key Insights

**Pandemic impact is clearly visible**
UK claimant counts spiked from 1.4 to 2.6 million between March and May 2020.

**Neighbouring councils can differ sharply — and the differences are statistically real**
Using Wilson score confidence intervals, several striking comparisons hold up under statistical scrutiny:

- Redcar & Cleveland (0.57%) vs. Middlesbrough (4.5%, averaged 2017–2022) — different at >99.99% confidence, despite being neighbouring North East England councils

- The City of London shows the lowest headline unemployment rate in the country, but this is driven by a small sample size; its confidence-adjusted rate (2.1% ± 0.3%, 95% confidence) is a more honest picture than the raw figure suggests

- Birmingham has the highest rate (5.8% ± 0.1%, 95% confidence) over the period, though it overlaps with Hartlepool and Middlesbrough (2017–2019) and later Hackney, Haringey and Newham within confidence bounds

## Technologies Used

- Python
- Plotly Dash
- Pandas
- GeoJSON / Choropleth mapping
- Statistical inference (Wilson score confidence intervals)

## Skills Demonstrated

- Statistical Inference & Confidence Intervals
- Geospatial Data Visualisation
- Data Cleaning & Reconciliation
- Government/Public Sector Data Analysis
- Interactive Dashboard Development
- Exploratory Data Analysis

## Data Source

[Statistics at DWP](https://www.gov.uk/government/organisations/department-for-work-pensions/about/statistics) — alternative claimant count data, January 2013 to August 2022.

## Live Demo

Accessible at [steviecurran.pythonanywhere.com](http://steviecurran.pythonanywhere.com) — note this runs on free-tier hosting and may be slow to load or require a page reload.

## Author

**Steve Curran, PhD**
Data Scientist | Astrophysicist Pivoting to ML & Analytics | Python

*This project uses publicly available government data for portfolio and educational purposes.*

