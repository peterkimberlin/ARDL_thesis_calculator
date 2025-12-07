# ARDL Thesis Calculator

A comprehensive Python toolkit for performing ARDL (Autoregressive Distributed Lag) and NARDL (Nonlinear ARDL) analysis for thesis research, specifically designed for analyzing the relationship between air transport, oil prices, exchange rates, and GDP in South Asian countries.

## Features

- **ARDL Analysis**: Linear ARDL model estimation with automatic lag selection
- **NARDL Analysis**: Nonlinear ARDL model with asymmetric effects for oil prices and exchange rates
- **Multi-Country Support**: Analyze all countries simultaneously or individually
- **Automatic Model Selection**: Uses AIC/BIC criteria for optimal lag selection
- **Comprehensive Output**: Generates Excel reports and publication-quality graphs
- **Data Processing**: Handles log transformations and missing data

## Installation

### Requirements

```bash
pip install pandas numpy matplotlib seaborn statsmodels scipy openpyxl
```

### Required Packages

- pandas
- numpy
- matplotlib
- seaborn
- statsmodels
- scipy
- openpyxl

## Usage

### Single Country Analysis

```python
python ardl_nardl_analysis.py
```

Edit the settings in the script:
- `COUNTRY`: Choose country (e.g., "Bangladesh", "India")
- `DEP_VAR`: Choose dependent variable ("ln_AP" for Air Passenger or "ln_AF" for Air Freight)

### All Countries Analysis

```python
python ardl_nardl_analysis_all_countries.py
```

This will analyze all countries and generate:
- Summary Excel file with model comparison
- Individual graphs for each country
- Detailed coefficient tables

## Data Format

The dataset should be an Excel file (`ardl_nardl_dataset.xlsx`) with the following columns:

- `Country`: Country name
- `Year`: Year of observation
- `Air_Freight`: Air freight volume
- `Air_Passenger`: Air passenger volume (actual numbers)
- `GDP_per_Capita`: GDP per capita
- `Exchange_Rate`: Exchange rate
- `Oil_Price`: Oil price
- `ln_AP`: Log of Air Passenger
- `ln_AF`: Log of Air Freight
- `ln_Y`: Log of GDP per capita
- `ln_P`: Log of Oil Price
- `ln_Q`: Log of Exchange Rate
- `P_pos`, `P_neg`: Positive and negative components of oil price changes
- `Q_pos`, `Q_neg`: Positive and negative components of exchange rate changes

## Output

### Excel Files

- `ARDL_NARDL_Results_All_Countries_{DEP_VAR}.xlsx`: Contains
  - Summary sheet: Model comparison statistics
  - Detailed Coefficients: All estimated coefficients
  - Model Comparison: Side-by-side comparison

### Graphs

For each country, the following graphs are generated:
- Time series plot
- Scatter plots (vs oil price and exchange rate)
- ARDL fitted vs actual values
- NARDL fitted vs actual values

## Model Specifications

### ARDL Model

The linear ARDL model estimates:
```
ln(Transport) = f(ln(GDP), ln(Oil_Price), ln(Exchange_Rate))
```

### NARDL Model

The nonlinear ARDL model captures asymmetric effects:
```
ln(Transport) = f(ln(GDP), Oil_Pos, Oil_Neg, FX_Pos, FX_Neg)
```

Where:
- `Oil_Pos`/`Oil_Neg`: Positive/negative oil price changes
- `FX_Pos`/`FX_Neg`: Positive/negative exchange rate changes

## Results Interpretation

- **AIC/BIC**: Lower values indicate better model fit
- **R²**: Proportion of variance explained
- **Coefficients**: Long-run and short-run effects
- **Significance**: Check p-values for statistical significance

## Countries Analyzed

- Bangladesh
- Bhutan
- India
- Maldives
- Myanmar
- Nepal
- Pakistan
- Sri Lanka

## File Structure

```
ARDL_thesis_calculator/
├── README.md
├── ardl_nardl_analysis.py              # Single country analysis
├── ardl_nardl_analysis_all_countries.py # All countries analysis
├── ardl_nardl_dataset.xlsx              # Input data
├── requirements.txt                     # Python dependencies
├── .gitignore                           # Git ignore rules
└── ardl_nardl_results/                  # Output directory
    ├── all_countries/                   # Country-specific graphs
    └── ARDL_NARDL_Results_*.xlsx        # Summary results
```

## Citation

If you use this code in your research, please cite appropriately.

## License

This project is for academic research purposes.

## Author

Created for thesis research on the impact of oil prices and exchange rates on air transport in South Asian countries.

## Contact

For questions or issues, please open an issue on GitHub.

