# CMP7005 Hypertension Risk Analysis – st20350628

Exploratory analysis of 5,000 anonymised patient records to understand which factors are linked to hypertension, plus a Streamlit app that helps practice nurses and GPs explore these patterns. The app is an educational, decision-support tool and does **not** diagnose or predict hypertension for individual patients.

## Repository structure
- `data/` – original dataset (`hypertension_dataset_5000.csv`) and cleaned dataset (`hypertension_clean.csv`)
- `notebooks/` – `hypertension_analysis.ipynb`: research questions, data understanding, preprocessing, analysis and conclusion (Tasks 1–4)
- `app/` – `app.py`: Streamlit application (Data Overview, Key Findings, Explore Patterns, About & Limitations)
- `requirements.txt` – Python libraries needed

## How to run
1. Install the libraries:
   `pip install -r requirements.txt`
2. Open and run the notebook (Restart and Run All) to reproduce the analysis and the cleaned data.
3. Start the app from the project folder:
   `streamlit run app/app.py`