# Streamlit app - Tourism package purchase prediction
# The model and its metadata are downloaded from the Hugging Face Hub, so the app always uses the latest registered model.
import json
import os
from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st
from huggingface_hub import hf_hub_download

MODEL_FILE = "best_tourism_model_v1.joblib"
METADATA_FILE = "model_metadata.json"

# How every input is shown to the user (anything not listed here is shown with a generic widget)
WIDGETS = {
    "Age": {"kind": "int", "min": 18, "max": 90, "label": "Age (years)"},
    "Gender": {"kind": "category", "label": "Gender"},
    "MaritalStatus": {"kind": "category", "label": "Marital status"},
    "Occupation": {"kind": "category", "label": "Occupation"},
    "MonthlyIncome": {"kind": "int", "min": 1000, "max": 200000, "step": 500, "label": "Gross monthly income"},
    "CityTier": {"kind": "select", "options": [1, 2, 3], "label": "City tier (1 = most developed)"},
    "Passport": {"kind": "yesno", "label": "Holds a valid passport"},
    "OwnCar": {"kind": "yesno", "label": "Owns a car"},
    "NumberOfTrips": {"kind": "int", "min": 0, "max": 30, "label": "Average number of trips per year"},
    "NumberOfPersonVisiting": {"kind": "int", "min": 1, "max": 10, "label": "Number of people travelling"},
    "NumberOfChildrenVisiting": {"kind": "int", "min": 0, "max": 5, "label": "Children below 5 travelling"},
    "PreferredPropertyStar": {"kind": "select", "options": [3, 4, 5], "label": "Preferred hotel rating (stars)"},
    "TypeofContact": {"kind": "category", "label": "How the customer was contacted"},
    "ProductPitched": {"kind": "category", "label": "Product pitched"},
    "DurationOfPitch": {"kind": "int", "min": 1, "max": 130, "label": "Duration of the sales pitch (minutes)"},
    "NumberOfFollowups": {"kind": "int", "min": 0, "max": 10, "label": "Number of follow-ups by the salesperson"},
    "PitchSatisfactionScore": {"kind": "select", "options": [1, 2, 3, 4, 5], "label": "Pitch satisfaction score (1 = low, 5 = high)"},
}
GROUPS = {
    "Customer details": ["Age", "Gender", "MaritalStatus", "Occupation", "MonthlyIncome", "CityTier", "Passport", "OwnCar", "NumberOfTrips"],
    "Trip details": ["NumberOfPersonVisiting", "NumberOfChildrenVisiting", "PreferredPropertyStar"],
    "Sales interaction": ["TypeofContact", "ProductPitched", "DurationOfPitch", "NumberOfFollowups", "PitchSatisfactionScore"],
}


def get_model_repo_id():
    """The model repository comes from the environment variable MODEL_REPO_ID, from the secrets of the hosting
    platform, or from the file model_repo.txt stored next to this script."""
    repo_id = os.getenv("MODEL_REPO_ID", "")
    if not repo_id:
        try:
            repo_id = st.secrets["MODEL_REPO_ID"]
        except Exception:
            repo_id = ""
    if not repo_id:
        config = Path(__file__).resolve().parent / "model_repo.txt"
        repo_id = config.read_text().strip() if config.exists() else ""
    return repo_id


@st.cache_resource(ttl=3600, show_spinner="Loading the model from the Hugging Face Hub ...")   # reloaded hourly, so a newly registered model is picked up
def load_artifacts():
    """Download and load the registered model pipeline and its metadata."""
    repo_id = get_model_repo_id()
    if not repo_id:
        raise RuntimeError("MODEL_REPO_ID is not set (add it as an environment variable or as a Streamlit secret).")
    model = joblib.load(hf_hub_download(repo_id, MODEL_FILE))
    with open(hf_hub_download(repo_id, METADATA_FILE)) as f:
        metadata = json.load(f)
    return model, metadata


def nearest(options, value):
    return min(range(len(options)), key=lambda i: abs(options[i] - value))


def render_input(col, metadata):
    """Create the widget for one model input and return the value entered by the user."""
    cfg = WIDGETS.get(col, {})
    label = cfg.get("label", col)
    kind = cfg.get("kind")
    summary = metadata["numeric_summary"].get(col)
    if col in metadata["categorical_columns"]:
        return st.selectbox(label, metadata["categorical_options"][col], key=col)
    default = summary["median"] if summary else 0
    if kind == "select":
        options = cfg["options"]
        return st.selectbox(label, options, index=nearest(options, default), key=col)
    if kind == "yesno":
        return 1 if st.selectbox(label, ["Yes", "No"], index=0 if default >= 0.5 else 1, key=col) == "Yes" else 0
    if kind == "int":
        return st.number_input(label, min_value=cfg["min"], max_value=cfg["max"], step=cfg.get("step", 1),
                               value=int(min(max(default, cfg["min"]), cfg["max"])), key=col)
    # generic numeric input for a column the app does not know yet
    return st.number_input(label, min_value=summary["min"] if summary else None, max_value=summary["max"] if summary else None,
                           value=default, key=col)


def build_frame(values, feature_columns):
    """One-row dataframe with the columns in the order the model was trained on."""
    return pd.DataFrame([values])[feature_columns]


def decide(probability, threshold):
    return "likely" if probability >= threshold else "unlikely"


def main():
    st.set_page_config(page_title="Tourism Package Prediction", page_icon="✈️", layout="wide")
    st.title("✈️ Wellness Tourism Package - Purchase Prediction")
    st.write("Enter the details of a customer to estimate how likely they are to buy the **Wellness Tourism Package**, "
             "so that the sales team can prioritise whom to contact.")

    try:
        model, metadata = load_artifacts()
    except Exception as err:
        st.error("The prediction model could not be loaded.")
        st.write(f"Details: `{type(err).__name__}: {err}`")
        st.info("If the message mentions scikit-learn, pandas or numpy, the model was trained with different library versions "
                "than this app uses. Re-running the training pipeline (GitHub Actions) registers a compatible model.")
        return

    trained_with = metadata.get("library_versions", {}).get("scikit-learn")
    with st.sidebar:
        st.header("About the model")
        st.write(f"Algorithm: **{metadata['algorithm'].replace('_', ' ')}**")
        st.write(f"Decision threshold: **{metadata['threshold']:.2f}**")
        m = metadata["test_metrics"]
        st.write(f"Performance on unseen customers: precision **{m['precision']:.2f}**, recall **{m['recall']:.2f}**, "
                 f"F1 **{m['f1']:.2f}**, ROC-AUC **{m['roc_auc']:.2f}**")
        st.caption("Pitch details (duration, follow-ups, satisfaction, product) are only known after a customer has been "
                   "contacted, so use this tool on customers who already had a first conversation.")
        if trained_with and trained_with != sklearn.__version__:
            st.warning(f"The model was trained with scikit-learn {trained_with}, this app runs {sklearn.__version__}.")

    values = {}
    with st.form("customer_form"):
        columns = st.columns(len(GROUPS) + 1)
        shown = set()
        for box, (title, cols) in zip(columns, GROUPS.items()):
            with box:
                st.subheader(title)
                for col in cols:
                    if col in metadata["feature_columns"]:
                        values[col] = render_input(col, metadata)
                        shown.add(col)
        other = [c for c in metadata["feature_columns"] if c not in shown]
        with columns[-1]:
            if other:
                st.subheader("Other details")
                for col in other:
                    values[col] = render_input(col, metadata)
        submitted = st.form_submit_button("Predict purchase likelihood", type="primary")

    if submitted:
        probability = float(model.predict_proba(build_frame(values, metadata["feature_columns"]))[0, 1])
        st.subheader("Prediction")
        left, right = st.columns([1, 2])
        left.metric("Probability of buying the package", f"{probability:.1%}")
        right.progress(min(max(probability, 0.0), 1.0))
        if decide(probability, metadata["threshold"]) == "likely":
            right.success(f"Likely buyer (probability is above the decision threshold of {metadata['threshold']:.0%}): "
                          "worth prioritising for the Wellness Tourism Package campaign.")
        else:
            right.info(f"Unlikely buyer at the decision threshold of {metadata['threshold']:.0%}: lower priority for this campaign.")
        with st.expander("Details sent to the model"):
            st.dataframe(build_frame(values, metadata["feature_columns"]))


main()
