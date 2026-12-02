import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.header {background: linear-gradient(120deg, #0b2447, #1f4e9c); padding: 34px 38px; border-radius: 16px; margin-bottom: 20px; box-shadow: 0 6px 18px rgba(11,36,71,0.25);}
.header h1 {color: white; margin: 0; padding: 0; font-size: 2rem; line-height: 1.3; letter-spacing: 0.5px;}
.header p {color: #d5e1f7; margin: 10px 0 0 0; font-size: 1.1rem;}
button[data-baseweb="tab"] {font-size: 1.05rem; font-weight: 600;}
.card {background: white; border: 1px solid #dbe4f3; border-radius: 14px; padding: 18px 20px; margin-bottom: 14px; box-shadow: 0 2px 8px rgba(11,36,71,0.06); height: 100%;}
.card .icon {font-size: 1.8rem;}
.card h4 {margin: 6px 0 6px 0; padding: 0; color: #0b2447; font-size: 1.05rem;}
.card p {margin: 0; color: #3b4d6b; font-size: 0.95rem; line-height: 1.5;}
.stat {background: #eef3fb; border-radius: 12px; padding: 16px; text-align: center; margin-bottom: 10px;}
.stat .value {font-size: 1.6rem; font-weight: 700; color: #0b2447;}
.stat .label {font-size: 0.85rem; color: #5a6b86; margin-top: 2px;}
.flow {display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 10px 0 24px 0;}
.flow-step {flex: 1 1 140px; background: #0b2447; color: white; border-radius: 12px; padding: 16px 10px; text-align: center; font-weight: 600;}
.flow-step span {display: block; font-size: 1.5rem; margin-bottom: 4px;}
.flow-arrow {color: #1f4e9c; font-size: 1.5rem; font-weight: 700;}
.split {display: flex; height: 36px; border-radius: 8px; overflow: hidden; margin: 8px 0 6px 0;}
.split .legit-part {background: #1f4e9c; flex-basis: 99%;}
.split .fraud-part {background: #c62828; flex: 1; min-width: 6px;}
.result {text-align: center; padding: 24px 16px; border-radius: 14px; margin-bottom: 14px;}
.result h3 {margin: 0; padding: 0; color: inherit; font-size: 1.6rem;}
.result p {margin: 8px 0 0 0; font-size: 1.05rem;}
.legit {background: #eaf7f0; color: #0f5132; border: 2px solid #1b8a4b;}
.fraud {background: #fdeeee; color: #7f1d1d; border: 2px solid #c62828;}
.bar {position: relative; height: 18px; background: #e3eaf6; border-radius: 9px; margin-top: 14px;}
.bar-fill {height: 100%; border-radius: 9px;}
.bar-tick {position: absolute; left: 50%; top: -4px; bottom: -4px; width: 2px; background: #0b2447;}
.bar-labels {display: flex; justify-content: space-between; font-size: 0.8rem; color: #5a6b86; margin: 4px 0 12px 0;}
.empty {text-align: center; padding: 40px 16px; border: 2px dashed #c9d6ee; border-radius: 14px; color: #5a6b86;}
.empty b {display: block; font-size: 1.1rem; color: #0b2447; margin-top: 6px;}
.stButton > button {border-radius: 10px; font-weight: 600; height: 2.8rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_files():
    model = joblib.load("model.pkl")
    sample = pd.read_csv("sample_transactions.csv")
    info = json.load(open("metrics.json"))
    return model, sample, info


try:
    model, sample, info = load_files()
except FileNotFoundError:
    st.error("Model files not found. Please run `python train_model.py` first.")
    st.stop()

columns = list(model.feature_names_in_)
v_columns = [c for c in columns if c.startswith("V")]
model_name = info["best_model"]
total = info["total_rows"]
frauds = info["frauds"]
legit = total - frauds

for c in columns:
    st.session_state.setdefault(c, 0.0)
for key in ["result", "error", "loaded", "csv_result"]:
    st.session_state.setdefault(key, None)
st.session_state.setdefault("upload_id", 0)


def predict():
    st.session_state["error"] = None
    if all(st.session_state[c] == 0 for c in v_columns):
        st.session_state["result"] = None
        st.session_state["error"] = ("All Advanced Features (V1 to V28) are 0. "
                                     "Please load an example or enter real values first.")
        return
    x = pd.DataFrame([[st.session_state[c] for c in columns]], columns=columns)
    st.session_state["result"] = (model.predict(x)[0], model.predict_proba(x)[0][1])


def reset():
    for c in columns:
        st.session_state[c] = 0.0
    for key in ["result", "error", "loaded", "csv_result"]:
        st.session_state[key] = None
    st.session_state["upload_id"] += 1
    st.toast("Everything has been reset", icon="🔄")


def load_example(label, name):
    row = sample[sample["Class"] == label].sample(1).iloc[0]
    for c in columns:
        st.session_state[c] = float(row[c])
    st.session_state["result"] = None
    st.session_state["error"] = None
    st.session_state["loaded"] = name
    st.toast(f"{name} example loaded", icon="📥")


def clear_csv_result():
    st.session_state["csv_result"] = None


def card(icon, title, text):
    return f'<div class="card"><div class="icon">{icon}</div><h4>{title}</h4><p>{text}</p></div>'


def stat(value, label):
    return f'<div class="stat"><div class="value">{value}</div><div class="label">{label}</div></div>'


st.markdown("""
<div class="header">
<h1>CREDIT CARD FRAUD DETECTION USING CLASSIFICATION TECHNIQUES</h1>
<p>An intelligent machine learning system that identifies potentially fraudulent credit card transactions.</p>
</div>
""", unsafe_allow_html=True)

home, dataset_tab, how_tab, test_tab, perf_tab, about_tab = st.tabs(
    ["🏠 Home", "📊 Dataset", "⚙️ How It Works", "🔍 Test a Transaction", "📈 Model Performance", "ℹ️ About"]
)

# ---------------- Home ----------------
with home:
    st.header("Project Overview")
    c1, c2, c3 = st.columns(3)
    c1.markdown(card("💳", "What is credit card fraud?",
                     "Credit card fraud happens when someone uses a card or its details to make a payment "
                     "without the owner's permission."), unsafe_allow_html=True)
    c2.markdown(card("⚠️", "Why is detecting it important?",
                     "Fraud causes money loss for customers and banks. Millions of transactions happen "
                     "every day, so they cannot all be checked by hand."), unsafe_allow_html=True)
    c3.markdown(card("🤖", "How does machine learning help?",
                     "A model studies past transactions that are already labelled as legitimate or fraud, "
                     "learns the patterns that separate them, and then gives a fraud probability for a new transaction."),
                unsafe_allow_html=True)

    st.subheader("Project at a glance")
    i1, i2, i3, i4 = st.columns(4)
    i1.markdown(card("🧠", "Project Type", "Machine Learning"), unsafe_allow_html=True)
    i2.markdown(card("🎯", "Problem Type", "Binary Classification (legitimate or fraud)"), unsafe_allow_html=True)
    i3.markdown(card("🌲", "Algorithms", "Logistic Regression and Random Forest"), unsafe_allow_html=True)
    i4.markdown(card("🗂️", "Dataset", "Kaggle Credit Card Fraud Detection"), unsafe_allow_html=True)

    st.subheader("How to use this website")
    st.markdown("""
- **Dataset**: learn what data the model was trained on.
- **How It Works**: see the steps of the project and the algorithms used.
- **Test a Transaction**: try the model yourself. This is the main demo.
- **Model Performance**: see how well the models performed on test data.
- **About**: objective, tools and limitations of the project.
""")

# ---------------- Dataset ----------------
with dataset_tab:
    st.header("Understanding the Dataset")
    st.write("The dataset contains credit card transactions made by European cardholders over two days "
             "in September 2013. Each row is one transaction. It is real historical data, but personal "
             "details were removed to protect privacy.")

    d1, d2, d3, d4 = st.columns(4)
    d1.markdown(stat(f"{total:,}", "Total transactions"), unsafe_allow_html=True)
    d2.markdown(stat(f"{legit:,}", "Legitimate transactions"), unsafe_allow_html=True)
    d3.markdown(stat(f"{frauds:,}", "Fraudulent transactions"), unsafe_allow_html=True)
    d4.markdown(stat(len(columns), "Total input features"), unsafe_allow_html=True)

    st.subheader("Legitimate vs Fraudulent")
    st.markdown(f"""
<div class="split"><div class="legit-part"></div><div class="fraud-part"></div></div>
<span style="color:#1f4e9c">■</span> Legitimate: <b>{legit / total * 100:.2f}%</b> &nbsp;&nbsp;
<span style="color:#c62828">■</span> Fraudulent: <b>{frauds / total * 100:.2f}%</b>
""", unsafe_allow_html=True)
    st.write("")
    st.warning("The dataset is **highly imbalanced**: fraud is extremely rare. This makes the problem hard, "
               "because a model can ignore fraud and still look correct most of the time. "
               "To handle this, the project uses class weights during training.")

    st.subheader("What do the columns mean?")
    column_table = pd.DataFrame({
        "Column": ["Time", "Amount", "V1 to V28", "Class"],
        "Meaning": ["Time elapsed (in seconds) since the first transaction in the dataset",
                    "Transaction amount",
                    "Anonymized features created using PCA",
                    "Target column: 0 = Legitimate, 1 = Fraudulent"],
        "Used as": ["Input", "Input", "Input (28 features)", "Output the model predicts (not an input)"],
    }).set_index("Column")
    st.table(column_table)
    st.info("**V1 to V28 are anonymized.** The bank hid the original details (such as merchant or location) "
            "for privacy, so the real-world meaning of these features is not available.")

# ---------------- How it works ----------------
with how_tab:
    st.header("How the System Works")
    steps = [
        ("📥", "Dataset Collection", f"The Kaggle file creditcard.csv with {total:,} transactions is loaded using Pandas."),
        ("🧹", "Data Preprocessing", "The Class column is separated from the 30 input features. For Logistic Regression, "
                                    "values are scaled so that large numbers such as Amount do not dominate."),
        ("✂️", "Train-Test Split", "80% of the data is used for training and 20% for testing. Both parts keep the same "
                                   "share of fraud cases."),
        ("🏋️", "Model Training", "Logistic Regression and Random Forest learn from the training data. "
                                 "Class weights give fraud cases more importance."),
        ("📏", "Model Evaluation", "Both models are tested on the unseen test data using precision, recall, F1-score "
                                   "and a confusion matrix. The model with the better F1-score is saved."),
        ("🔍", "Fraud Prediction", "This website loads the saved model and uses it to predict the class and "
                                   "fraud probability of a transaction."),
    ]
    flow = ""
    for i, (icon, title, text) in enumerate(steps):
        flow += f'<div class="flow-step"><span>{icon}</span>{i + 1}. {title}</div>'
        if i < len(steps) - 1:
            flow += '<div class="flow-arrow">➜</div>'
    st.markdown(f'<div class="flow">{flow}</div>', unsafe_allow_html=True)

    cols = st.columns(3)
    for i, (icon, title, text) in enumerate(steps):
        cols[i % 3].markdown(card(icon, f"{i + 1}. {title}", text), unsafe_allow_html=True)

    st.subheader("Classification algorithms")
    a1, a2 = st.columns(2)
    a1.markdown(card("📈", "Logistic Regression",
                     "A simple and fast algorithm. It combines all the input values into one score and turns it "
                     "into a probability between 0 and 1. If the probability is 50% or more, the transaction is "
                     "classified as fraud."), unsafe_allow_html=True)
    a2.markdown(card("🌲", "Random Forest",
                     "A group of many decision trees. Each tree looks at the transaction and votes for legitimate "
                     "or fraud. The final answer comes from combining all the votes, which makes it good at "
                     "finding complex patterns."), unsafe_allow_html=True)
    st.info(f"The model used by this website is **{model_name}**, because it had the better F1-score on the test data.")

    st.subheader("Technologies used")
    tools = [("🐍", "Python", "The programming language of the whole project"),
             ("🐼", "Pandas", "Reads the dataset and works with tables"),
             ("🔢", "NumPy", "Handles number arrays, such as the confusion matrix"),
             ("🧪", "Scikit-learn", "Trains and evaluates the machine learning models"),
             ("🌐", "Streamlit", "Builds this website"),
             ("📉", "Matplotlib", "Draws the confusion matrix charts")]
    cols = st.columns(3)
    for i, (icon, title, text) in enumerate(tools):
        cols[i % 3].markdown(card(icon, title, text), unsafe_allow_html=True)

# ---------------- Test a transaction ----------------
with test_tab:
    st.header("Test a Transaction")
    st.info("Choose a sample transaction to see how the model works, upload a transaction CSV file, "
            "or enter transaction details manually.")

    st.subheader("Step 1: Choose how to provide a transaction")
    tab_a, tab_b, tab_c = st.tabs(["Option A: Try an Example", "Option B: Upload Transaction CSV",
                                   "Option C: Enter Transaction Manually"])

    with tab_a:
        st.write("These are **examples** of real transactions taken from the test data, which the model did not "
                 "learn from. Click a button to fill in the transaction, then click **Predict Transaction** in Step 2.")
        a1, a2 = st.columns(2)
        a1.button("Load Legitimate Example", on_click=load_example, args=(0, "Legitimate"), width="stretch")
        a2.button("Load Fraud Example", on_click=load_example, args=(1, "Fraudulent"), width="stretch")
        if st.session_state["loaded"]:
            st.success(f"A {st.session_state['loaded']} example from the dataset is loaded. "
                       "Now click **Predict Transaction** in Step 2.")
        st.caption("The examples are test transactions that the model classifies correctly, to give a clear demo. "
                   "The model does not catch every fraud, see the Model Performance tab.")

    with tab_b:
        st.write("Upload a CSV file where **each row is one transaction**. The file must contain these "
                 f"{len(columns)} columns (a Class column is allowed but will be ignored):")
        st.code(", ".join(columns))
        st.download_button("Download a sample CSV (10 real test transactions)",
                           data=sample[columns].to_csv(index=False), file_name="sample_transactions.csv",
                           mime="text/csv", on_click="ignore")
        uploaded = st.file_uploader("Choose a CSV file", type="csv", on_change=clear_csv_result,
                                    key=f"upload_{st.session_state['upload_id']}")
        if uploaded is not None:
            try:
                data = pd.read_csv(uploaded)
            except Exception:
                data = None
                st.error("This file could not be read. Please upload a valid CSV file.")
            if data is not None:
                missing = [c for c in columns if c not in data.columns]
                if missing:
                    st.error(f"Your file is missing {len(missing)} required column(s): {', '.join(missing)}")
                else:
                    features = data[columns].apply(pd.to_numeric, errors="coerce")
                    if len(features) == 0:
                        st.error("The file has no transactions (no rows).")
                    elif features.isnull().any().any():
                        st.error("Some values are empty or are not numbers. Please check the file and upload it again.")
                    else:
                        st.success(f"File accepted: {len(features):,} transaction(s) found.")
                        if st.button("Predict Uploaded Transactions", type="primary"):
                            result = pd.DataFrame({
                                "Row": range(1, len(features) + 1),
                                "Time": features["Time"],
                                "Amount": features["Amount"],
                                "Predicted Class": model.predict(features),
                                "Fraud Probability (%)": model.predict_proba(features)[:, 1] * 100,
                            })
                            result["Result"] = np.where(result["Predicted Class"] == 1,
                                                        "Potentially Fraudulent", "Legitimate")
                            st.session_state["csv_result"] = result

        csv_result = st.session_state["csv_result"]
        if csv_result is not None:
            flagged = int((csv_result["Predicted Class"] == 1).sum())
            m1, m2, m3 = st.columns(3)
            m1.markdown(stat(f"{len(csv_result):,}", "Transactions checked"), unsafe_allow_html=True)
            m2.markdown(stat(f"{len(csv_result) - flagged:,}", "Predicted legitimate"), unsafe_allow_html=True)
            m3.markdown(stat(f"{flagged:,}", "Potentially fraudulent"), unsafe_allow_html=True)
            st.dataframe(csv_result.head(500), hide_index=True, width="stretch",
                         column_config={"Fraud Probability (%)": st.column_config.ProgressColumn(
                             "Fraud Probability (%)", format="%.2f%%", min_value=0, max_value=100)})
            if len(csv_result) > 500:
                st.caption("Only the first 500 rows are shown.")
            st.caption("A prediction is not proof of fraud. It only shows which transactions may need a review.")

    with tab_c:
        st.write("Enter the details of one transaction. Tip: the easiest way to start is to load an example in "
                 "Option A and then change the values.")
        f1, f2 = st.columns(2)
        f1.number_input("Time (seconds)", key="Time", min_value=0.0, step=1.0, format="%.0f",
                        help="Seconds since the first transaction in the dataset. The dataset covers about 172,800 seconds (2 days).")
        f2.number_input("Amount", key="Amount", min_value=0.0, step=1.0, format="%.2f",
                        help="The transaction amount. Use 0 or more.")
        with st.expander("Advanced Features (V1 to V28)"):
            st.write("V1 to V28 are **anonymized machine learning features** (created using PCA), so they do not "
                     "have a real-world meaning. Most values are small numbers close to 0, and they can be "
                     "positive or negative. Entering random values will not give a meaningful result, so it is "
                     "best to start from an example.")
            cols = st.columns(4)
            for i, name in enumerate(v_columns):
                cols[i % 4].number_input(name, key=name, step=0.1, format="%.4f")

    st.subheader("Step 2: Click Predict")
    st.caption("**Predict Transaction** works for Option A and Option C. For Option B, use the button inside the upload tab. "
               "**Reset** clears everything.")
    b1, b2 = st.columns([2, 1])
    b1.button("Predict Transaction", type="primary", on_click=predict, width="stretch")
    b2.button("Reset", on_click=reset, width="stretch")

    st.subheader("Step 3: Prediction Result")
    result = st.session_state["result"]
    if st.session_state["error"]:
        st.warning(st.session_state["error"])
    elif result is None:
        st.markdown('<div class="empty">🔍<b>No prediction yet</b>Choose an option above and click '
                    '<b style="display:inline">Predict Transaction</b>.</div>', unsafe_allow_html=True)
    else:
        predicted_class, probability = result
        percent = probability * 100
        if predicted_class == 1:
            style, color = "fraud", "#c62828"
            title = "⚠️ POTENTIALLY FRAUDULENT TRANSACTION"
            note = "The model has identified suspicious patterns. This transaction may require further review."
            class_text = "1 (Fraudulent)"
        else:
            style, color = "legit", "#1b8a4b"
            title = "✅ LEGITIMATE TRANSACTION"
            note = "The model classifies this transaction as legitimate."
            class_text = "0 (Legitimate)"
        st.markdown(f'<div class="result {style}"><h3>{title}</h3><p>{note}</p></div>', unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        r1.markdown(stat(class_text, "Predicted class"), unsafe_allow_html=True)
        r2.markdown(stat(f"{percent:.2f}%", "Fraud probability"), unsafe_allow_html=True)
        r3.markdown(stat(model_name, "Model used"), unsafe_allow_html=True)
        st.markdown(f"""
<div class="bar"><div class="bar-fill" style="width:{percent:.2f}%; background:{color};"></div><div class="bar-tick"></div></div>
<div class="bar-labels"><span>0% (very unlikely fraud)</span><span>50% (decision point)</span><span>100% (very likely fraud)</span></div>
""", unsafe_allow_html=True)
        st.caption("The model predicts fraud when the probability is 50% or higher. "
                   "**A prediction is not proof of fraud.** It only shows that a transaction looks similar to past fraud cases.")

# ---------------- Model performance ----------------
with perf_tab:
    st.header("Model Performance")
    best_cm = np.array(info["results"][model_name]["confusion_matrix"])
    st.write(f"Both models were tested on **{info['test_rows']:,} transactions** that they never saw during "
             f"training. {int(best_cm[1].sum())} of them were real frauds. Precision, recall and F1-score are "
             "calculated for the **fraud class**.")

    for col, (name, r) in zip(st.columns(2), info["results"].items()):
        with col:
            cm = np.array(r["confusion_matrix"])
            tn, fp, fn, tp = cm.ravel()
            accuracy = (tn + tp) / cm.sum()
            st.subheader(name)
            if name == model_name:
                st.success("Used in this website (better F1-score)")
            else:
                st.caption("Not used in this website")
            m1, m2 = st.columns(2)
            m1.markdown(stat(f"{accuracy * 100:.2f}%", "Accuracy"), unsafe_allow_html=True)
            m2.markdown(stat(f"{r['precision'] * 100:.2f}%", "Precision"), unsafe_allow_html=True)
            m3, m4 = st.columns(2)
            m3.markdown(stat(f"{r['recall'] * 100:.2f}%", "Recall"), unsafe_allow_html=True)
            m4.markdown(stat(f"{r['f1'] * 100:.2f}%", "F1-score"), unsafe_allow_html=True)

            fig, ax = plt.subplots(figsize=(4.5, 3.8))
            ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    shade = "white" if cm[i][j] / cm[i].sum() > 0.5 else "#0b2447"
                    ax.text(j, i, f"{cm[i][j]:,}", ha="center", va="center", color=shade, fontsize=14, fontweight="bold")
            ax.set_xticks([0, 1], ["Legitimate", "Fraud"])
            ax.set_yticks([0, 1], ["Legitimate", "Fraud"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Confusion Matrix")
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Darker colour = larger share of that actual class.")
            st.write(f"- Legitimate correctly identified: **{tn:,}**\n"
                     f"- Legitimate wrongly flagged as fraud: **{fp:,}**\n"
                     f"- Fraud missed by the model: **{fn:,}**\n"
                     f"- Fraud correctly caught: **{tp:,}**")

    st.subheader("What do these metrics mean?")
    e1, e2, e3, e4 = st.columns(4)
    e1.markdown(card("🎯", "Accuracy", "Out of all transactions, how many were classified correctly."), unsafe_allow_html=True)
    e2.markdown(card("🔎", "Precision", "Out of the transactions flagged as fraud, how many were really fraud. "
                     "High precision means few false alarms."), unsafe_allow_html=True)
    e3.markdown(card("🪤", "Recall", "Out of all real frauds, how many the model caught. "
                     "High recall means few missed frauds."), unsafe_allow_html=True)
    e4.markdown(card("⚖️", "F1-score", "A single score that balances precision and recall. "
                     "It is used to choose the better model."), unsafe_allow_html=True)

    st.subheader("Why is accuracy alone not enough?")
    all_legit_accuracy = best_cm[0].sum() / best_cm.sum() * 100
    st.warning(f"Only {frauds / total * 100:.2f}% of the transactions are fraud. A useless model that says "
               f"\"legitimate\" for every transaction would still be **{all_legit_accuracy:.2f}% accurate** on this "
               "test data, but it would catch **no fraud at all**. That is why precision, recall and F1-score "
               "for the fraud class matter more in this project.")

# ---------------- About ----------------
with about_tab:
    st.header("About the Project")
    ab1, ab2 = st.columns(2)
    ab1.markdown(card("🎯", "Project Objective",
                      "To build a machine learning system that classifies a credit card transaction as legitimate "
                      "or potentially fraudulent, and to compare two classification algorithms."), unsafe_allow_html=True)
    ab2.markdown(card("🌲", "Algorithms Used", "Logistic Regression and Random Forest, both trained with class weights "
                      "to handle the imbalanced data."), unsafe_allow_html=True)
    ab3, ab4 = st.columns(2)
    ab3.markdown(card("🛠️", "Tools and Technologies", "Python, Pandas, NumPy, Scikit-learn, Streamlit and Matplotlib."),
                 unsafe_allow_html=True)
    ab4.markdown(card("🗂️", "Dataset Source", "Kaggle: Credit Card Fraud Detection (ULB Machine Learning Group), "
                      "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"), unsafe_allow_html=True)

    st.subheader("Limitations")
    st.markdown("""
- The dataset has very few fraud cases, so the models can miss some frauds and wrongly flag some legitimate transactions.
- V1 to V28 are anonymized, so the model's decisions cannot be explained in real-world terms.
- The data covers only two days in 2013 from European cardholders. Fraud patterns change over time.
- The model uses a fixed 50% probability limit and has not been tested on live transactions.
""")
    st.info("This project is an **academic demonstration** using historical anonymized transaction data. "
            "It is **not** a real banking fraud detection system.")
