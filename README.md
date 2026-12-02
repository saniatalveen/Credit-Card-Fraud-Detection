# Credit Card Fraud Detection Using Classification Techniques

A Streamlit website that explains the project and predicts whether a credit card transaction is
legitimate or potentially fraudulent. Two models are trained (Logistic Regression and Random Forest)
and the one with the better F1-score is used in the website.

## Files

- `train_model.py` trains and evaluates both models and saves the better one
- `app.py` the Streamlit website
- `requirements.txt` required libraries
- `.streamlit/config.toml` blue and white theme (keep this folder next to `app.py`)

## How to run

1. Download the dataset from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and
   put `creditcard.csv` in this folder.

2. Install the libraries:

   ```
   pip install -r requirements.txt
   ```

3. Train the models (takes a few minutes). This creates `model.pkl`, `metrics.json`
   and `sample_transactions.csv`:

   ```
   python train_model.py
   ```

4. Start the website:

   ```
   streamlit run app.py
   ```

If you train again later, stop the website (Ctrl + C) and start it again so it loads the new model.

## Website sections (tabs at the top)

- **Home**: project overview and key facts
- **Dataset**: what the data is, class imbalance, and what each column means
- **How It Works**: the six project steps, the two algorithms and the tools used
- **Test a Transaction**: try the model with an example, a CSV file, or manual values
- **Model Performance**: accuracy, precision, recall, F1-score and confusion matrices from your training run
- **About**: objective, tools, dataset source and limitations

## Test a Transaction

- **Option A**: click *Load Legitimate Example* or *Load Fraud Example*, then *Predict Transaction*.
- **Option B**: upload a CSV with the 30 columns (Time, V1 to V28, Amount). A sample CSV can be downloaded
  on the page. Click *Predict Uploaded Transactions* to see a table of predictions.
- **Option C**: type Time and Amount, open *Advanced Features* to edit V1 to V28, then click *Predict Transaction*.
- **Reset** clears all values, the uploaded file and the results.
