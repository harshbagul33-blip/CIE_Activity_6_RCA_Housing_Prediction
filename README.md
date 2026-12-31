# California Housing Price Prediction – RCA CIE Activity-6

## Project overview
A Streamlit web application using Multiple Linear Regression to estimate median house value from eight features in the California Housing dataset.

## Features
- Loads the California Housing dataset
- Trains a Multiple Linear Regression model
- Displays MAE, RMSE and R² score
- Shows dataset visualizations
- Accepts user inputs and predicts estimated house value
- Compares actual and predicted values

## Run locally
1. Install Python 3.10 or later.
2. Open a terminal in this project folder.
3. Create an environment (recommended): `python -m venv .venv`
4. Activate it:
   - Windows: `.venv\Scripts\activate`
5. Install dependencies: `pip install -r requirements.txt`
6. Run: `python -m streamlit run app.py`

The first run downloads the California Housing dataset through scikit-learn, so internet access is required.

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and `README.md`.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Select **Create app** and choose your repository, branch, and `app.py`.
4. Select **Deploy**.
5. Wait for the app to build, then open the generated public URL.
6. Test the app and copy the live URL into your report.

## Student details
- Student: Harsh Bagul
- College: Zeal College of Engineering and Research, Pune
- Subject: RCA
- Activity: CIE Activity-6 – Project Deployment
