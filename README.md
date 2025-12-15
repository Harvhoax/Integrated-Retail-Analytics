# Integrated Retail Analytics for Store Optimization

## Project Objective
Optimize store performance and forecast demand using machine learning.

## Deployment on Streamlit Cloud
1. Fork/Push this repository to GitHub.
2. Login to [Streamlit Cloud](https://streamlit.io/cloud).
3. Create a **New App**.
4. Select your repository.
5. Set **Main file path** to `app.py`.
6. Click **Deploy**.

## Local Setup
1. Clone the repo.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the dashboard:
   ```bash
   streamlit run app.py
   ```

## Structure
- `src/`: Source code.
- `data/`: Dataset (Note: Large CSVs are gitignored, you may need to upload them or use an external source for cloud deployment).
- `notebooks/`: analysis notebooks.
