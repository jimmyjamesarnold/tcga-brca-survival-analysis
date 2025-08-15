# TCGA-BRCA Survival Analysis

A comprehensive breast cancer genomics analysis pipeline using TCGA-BRCA data to identify clinically relevant genes and molecular subtypes with emphasis on survival prediction models.

## Features

- **Survival Analysis**: Using lifelines (Cox regression, Kaplan-Meier, etc.)
- **Machine Learning**: XGBoost, LightGBM, and neural networks for survival prediction
- **Data Source**: TCGA-BRCA dataset from Google BigQuery
- **Molecular Subtyping**: PAM50-based classification
- **Clinical Integration**: ER/PR/HER2 status and clinical outcomes

## Quick Start

1. **Setup environment:**
   ```bash
   # Activate virtual environment
   source .venv/bin/activate
   
   # Configure Google Cloud credentials
   cp .env.template .env
   # Edit .env with your Google Cloud credentials
   ```

2. **Install Jupyter kernel:**
   ```bash
   uv run python -m ipykernel install --user --name tcga-brca --display-name "TCGA-BRCA Analysis"
   ```

3. **Start Jupyter Lab:**
   ```bash
   uv run jupyter lab
   ```

## Project Structure

```
tcga-brca-survival-analysis/
├── data/                     # Data directory (gitignored)
├── notebooks/                # Jupyter notebooks  
├── src/tcga_brca/           # Main Python package
├── results/                  # Analysis outputs
├── tests/                    # Unit tests
├── docs/                     # Documentation
└── pyproject.toml           # Project configuration
```

## Survival Analysis Approach

Since scikit-survival can have compilation issues, this project uses:

1. **lifelines**: Primary survival analysis library (Cox models, Kaplan-Meier)
2. **XGBoost/LightGBM**: Gradient boosting for survival prediction
3. **TensorFlow/Keras**: Neural network survival models
4. **Custom implementations**: For specialized survival methods

## Development

```bash
# Run tests
uv run pytest

# Format code
uv run black src/ tests/
uv run isort src/ tests/

# Type checking
uv run mypy src/
```

## Note on Dependencies

This project avoids `scikit-survival` due to Cython compilation issues on some systems. Instead, we use a combination of:
- `lifelines` for classical survival analysis
- `xgboost`/`lightgbm` with survival objectives
- Custom neural network implementations for advanced methods
