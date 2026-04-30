# C5 Strategic Voyage Hub

A Streamlit-based voyage economics simulator for Capesize bulk shipping scenarios. The app supports both the shipowner/vessel operator and cargo owner/charterer (CIF) perspectives, including advanced laytime settlement, Monte Carlo risk analysis, break-even dashboards, and ESG/carbon proxies.

## Features

- Shipowner and charterer viewpoints with separate economic models
- Advanced laytime handling: separate or reversible laytime, weather exclusion, and turn time
- Monte Carlo simulation for owner and charterer risk analysis
- Tornado and stress matrix sensitivity tools
- Speed optimization curves and carbon-intensity proxy
- Scenario save/load, JSON import/export, and comparison tables
- Executive memo export in Markdown

## Requirements

- Python 3.12+
- `streamlit`
- `numpy`, `pandas`, `plotly`
- `pytest` for tests

## Setup

From the project root:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If the repository already contains a `venv` directory instead of `.venv`, activate that one instead:

```bash
venv\Scripts\activate
```

## Run the app

```bash
streamlit run app.py
```

If your Python environment is not the active one, use the absolute interpreter path:

```bash
.venv\Scripts\python.exe -m streamlit run app.py
```

## Run tests

```bash
.venv\Scripts\python.exe -m pytest -q
```

Or, if using the existing `venv` folder:

```bash
venv\Scripts\python.exe -m pytest -q
```

## Project structure

- `app.py` — main Streamlit application
- `model.py` — core voyage and economics calculations
- `risk.py` — sensitivity analysis, stress testing, Monte Carlo simulations
- `reporting.py` — formatted metrics, summaries, and export helpers
- `tests/` — unit tests for model and risk functions
- `requirements.txt` — Python package dependencies

## Notes

- The app stores scenarios in Streamlit session state and provides JSON export/import for persistence.
- The carbon intensity output is a simplified decision-support proxy and not an IMO regulatory CII metric.
- Existing dependencies may include packages not required for a minimal Streamlit deployment; review `requirements.txt` if you want to trim the environment.
