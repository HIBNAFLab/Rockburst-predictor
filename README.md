# Rockburst Predictor
Use Python 3.12. Extract the archive and keep all files together.
From that folder run

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

For Streamlit Community Cloud, put the extracted files in a GitHub repository, select the repository and branch at https://share.streamlit.io/ and set app.py as the entry point. Choose Python 3.12 in advanced settings and deploy. A private repository can keep the model files out of public source control. Load only trusted joblib files.

Choose Load example and then Predict. The illustrative inputs 60, 0.45, 18 and 4.2 yielded Strong at 75.48% in local testing.

