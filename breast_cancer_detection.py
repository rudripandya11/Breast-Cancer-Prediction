import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, roc_auc_score, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt
import joblib
import seaborn as sns

# CSS for theme and large sidebar radio buttons etc
st.markdown("""
<style>
body {
  background: linear-gradient(135deg, #FFDEE9 0%, #B5FFFC 100%);
}
header, .main-head {
  background: linear-gradient(90deg, #43cea2 0%, #185a9d 100%);
  color: #fff !important;
  border-radius: 28px;
  padding: 18px 0 8px 0;
  margin-bottom: 2.2em;
  border: none;
  box-shadow: 0 5px 24px #92F2FF44;
  font-family: 'Poppins', 'Segoe UI', arial, sans-serif;
  letter-spacing: 1px;
  animation: slideinH 1.5s cubic-bezier(0.23,1,0.32,1);
}
.main-head {
  font-size: 3.6em; font-weight: 900; text-align: center;
  margin-bottom: 0.2em !important;
  text-shadow: 0 2px 15px #2ADDE3cc;
}
.sect-head {
  font-size: 2.1em;
  font-weight: 700;
  color: #fff;
  margin-bottom:22px;
  background: linear-gradient(90deg, #F7797D 0%, #FBD786 51%, #C6FFDD 100%);
  border-radius: 15px;
  padding: 7px 24px;
  box-shadow:0 2px 16px #eee8;
  letter-spacing:0.5px;
  animation: fadeinS 0.9s 0.2s both;
}
.big-section {
  padding: 64px 32px 42px 32px; 
  margin-top:30px; margin-bottom:30px;
  box-shadow:0 7px 48px #43cea299;
  border-radius: 32px;
  background: linear-gradient(120deg, #f1fcff 0%, #fdd9ff 100%);
  animation: fadein 0.9s cubic-bezier(0.23,1,0.32,1);
  border:1.5px solid #c6ffdd44;
}
.dataset-preview td, .dataset-preview th {font-size:1.12em;}
div.stButton > button {
  font-size: 1.22em;
  border-radius: 18px;
  transition: all 0.29s cubic-bezier(0.23,1,0.32,1);
  background: linear-gradient(90deg, #43cea2 0%, #185a9d 100%);
  color: #fff !important; font-weight: 700;
  box-shadow: 0 2px 10px #c6ffdd55;
  border: none;
}
div.stButton > button:hover {
  background: linear-gradient(90deg, #fc6076, #ff9a44); color: #fff !important;
  scale: 1.065;
  box-shadow: 0 5px 20px #F7797D77;
  transition: all 0.23s cubic-bezier(0.23,1,0.32,1);
}
.prediction-card {
  animation: fadeinS 1.1s cubic-bezier(0.23,1,0.32,1);
  transition: box-shadow 0.9s cubic-bezier(0.23,1,0.32,1);
  box-shadow: 0 4px 35px #185a9d55;
  border: 1.5px solid #43cea250;
  background: linear-gradient(120deg, #B2FEFA 0%, #E0C3FC 100%);
  border-radius:50px;
}
@keyframes fadeinS {0%{opacity:0;transform:scale(0.97);}100%{opacity:1;transform:scale(1);}}
@keyframes fadein {0%{opacity:0;transform:translateY(6vh);}100%{opacity:1;transform:translateY(0);}}
@keyframes slideinH {from{opacity:0;transform:translateY(-3em);}to{opacity:1;transform:translateY(0);}}

/* Large sidebar radio buttons */
[data-baseweb="radio"] {
    font-size: 2rem !important;
    font-weight: 900 !important;
    padding: 1rem 1rem 1rem 0.5rem !important;
    margin-bottom: 1.2rem !important;
    line-height: 2.4rem !important;
    user-select: none;
}
[data-baseweb="radio"] label {
    padding-left: 0.5rem !important;
}
</style>
""", unsafe_allow_html=True)

st.set_page_config(page_title="Breast Cancer Predictor", layout="wide")

def make_pred_card(label, proba, classes):
    color = "#d72323" if label == 1 else "#258e3f"
    emoji = "🔴" if label == 1 else "🟢"
    classtext = f"**{emoji} {classes[label]}**"
    percent = f"<span style='color:{color};font-size:3em;font-weight:700'>{proba:.1f}%</span>"
    message = f"""
    <div class='prediction-card' style='text-align:center;padding:38px 18px 42px 18px;margin:24px 0;'>
        <h1 style="font-size:3.2em;margin-bottom:8px;font-weight:900">Model Prediction</h1>
        <div style="font-size:2.3em;margin-bottom:10px;">{classtext}</div>
        <div style="margin-bottom:16px">{percent}</div>
    </div>"""
    st.markdown(message, unsafe_allow_html=True)

# Load demo dataset automatically once to use
def load_demo_data():
    df = pd.read_csv("breast_cancer_dataset.csv")
    return df

def preprocess_data(df):
    df = df.loc[:, ~df.columns.str.contains("Unnamed")]
    df = df.drop(columns=[c for c in ["id"] if c in df.columns], errors='ignore')
    le = LabelEncoder()
    df["diagnosis"] = le.fit_transform(df["diagnosis"])
    return df, le

def scale_sets(X_train, X_test):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler

def info_screen():
    st.markdown("<div class='main-head' style='text-align:center;color:#164867;'>About Breast Cancer</div>", unsafe_allow_html=True)
    st.markdown("<div class='big-section'>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <h2>Benign Breast Tumors</h2>
        <p>Benign breast tumors are non-cancerous lumps which usually do not invade surrounding tissues or spread.
        Examples include cysts and fibroadenomas. Monitoring or minor surgery are typical treatments.</p>
        """, unsafe_allow_html=True)
        
    with col2:
        st.markdown("""
        <h2>Malignant Breast Tumors</h2>
        <p>Malignant breast tumors are cancerous and can invade or metastasize to other parts of the body.
        Early detection and treatment (surgery, chemo, radiation) improve outcomes.</p>
        """, unsafe_allow_html=True)
        
    st.image("https://www.researchgate.net/profile/Ghassan-Husnain/publication/377720655/figure/fig3/AS:11431281220095995@1706277957694/Benign-and-Malignant-Breast-tumor-C-Pectoral-muscle-deletion-The-pectoral-muscles-are.png",
                 caption="Benign Breast Tumor VS Malignant Breast Tumor", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

def main_app():
    df = load_demo_data()

    st.markdown("<div class='main-head' style='text-align:center;color:#164867;'>🦾 Breast Cancer Predictor</div>", unsafe_allow_html=True)
    st.markdown("<div style='text-align:center;font-size:1.4em;color:#5179a2;line-height:1.35em;margin-bottom:36px'>Predict Benign or Malignant Breast tumor with ease.</div>", unsafe_allow_html=True)

    # Data preview
    with st.container():
        st.markdown("<div class='sect-head'>Step 1 — Data Preview</div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size:1.1em;margin-bottom:8px;'>First 8 rows of data:</div>", unsafe_allow_html=True)
        st.dataframe(df.head(8), use_container_width=True, hide_index=True)
        st.markdown(f"<div style='color:#466;font-size:1.05em'>Dataset shape: {df.shape[0]} samples, {df.shape[1]} features</div>", unsafe_allow_html=True)

        st.markdown("#### Diagnosis Countplot")
        fig, ax = plt.subplots(figsize=(6,4))
        if "diagnosis" in df.columns and (df['diagnosis'].dtype == object or df['diagnosis'].max() <= 1):
            vals = df['diagnosis']
            if vals.dtype != object:
                vals = vals.map({0: 'Benign', 1: 'Malignant'})
            sns.countplot(x=vals, palette='coolwarm', ax=ax)
        else:
            sns.countplot(x='diagnosis', data=df, palette='coolwarm', ax=ax)
        plt.title("Diagnosis Counts")
        st.pyplot(fig)

    df, le = preprocess_data(df)
    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_train_s, X_test_s, scaler = scale_sets(X_train, X_test)
    
    # Model training panel
    with st.container():
        st.markdown("<div class='big-section'>", unsafe_allow_html=True)
        st.markdown("<div class='sect-head'>Step 2 — Train Model</div>", unsafe_allow_html=True)
        st.markdown("Logistic Regression with auto scaling and label encoding. Click to train.")
        
        if st.button("Train Model Now!", type="primary"):
            model = LogisticRegression(max_iter=1000, solver='liblinear', C=1.0, random_state=42)
            model.fit(X_train_s, y_train)
            y_pred = model.predict(X_test_s)
            y_proba = model.predict_proba(X_test_s)[:, 1]
            acc = accuracy_score(y_test, y_pred)
            aucv = roc_auc_score(y_test, y_proba)
            st.success(f"Accuracy: {acc:.2%}   |   ROC AUC: {aucv:.3f}")

            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.imshow(cm, cmap='Blues')
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(le.inverse_transform([0, 1]))
            ax.set_yticklabels(le.inverse_transform([0, 1]))
            plt.xlabel('Predicted')
            plt.ylabel('Actual')
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16)
            plt.title('Confusion Matrix')
            st.pyplot(fig)
            st.markdown("#### Classification Report")
            st.code(classification_report(y_test, y_pred, target_names=le.classes_))

            # ROC Curve
            st.markdown("#### ROC Curve + AUC")
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_fig, roc_ax = plt.subplots(figsize=(6,6))
            roc_ax.plot(fpr, tpr, label=f'ROC Curve (AUC = {aucv:.2f})', color='blue', linewidth=2)
            roc_ax.plot([0, 1], [0, 1], linestyle='--', color='gray')
            roc_ax.set_xlabel('False Positive Rate')
            roc_ax.set_ylabel('True Positive Rate')
            roc_ax.set_title('ROC Curve - Logistic Regression')
            roc_ax.legend(loc='lower right')
            st.pyplot(roc_fig)

            # Precision Recall Curve
            st.markdown("#### Precision-Recall Curve + AP")
            precision, recall, _ = precision_recall_curve(y_test, y_proba)
            ap_score = average_precision_score(y_test, y_proba)
            pr_fig, pr_ax = plt.subplots(figsize=(6,6))
            pr_ax.plot(recall, precision, label=f'PR Curve (AP = {ap_score:.2f})', color='green', linewidth=2)
            pr_ax.set_xlabel('Recall')
            pr_ax.set_ylabel('Precision')
            pr_ax.set_title('Precision-Recall Curve - Logistic Regression')
            pr_ax.legend(loc='lower left')
            st.pyplot(pr_fig)

            # Save model and encoders
            joblib.dump(model, "trained_model.pkl")
            joblib.dump(scaler, "scaler.pkl")
            joblib.dump(le, "labelencoder.pkl")
            st.success("Model & encoders saved! Ready for predictions.")
        
        st.markdown("</div>", unsafe_allow_html=True)

    B_EXAMPLE = {
        'radius_mean': 13.54, 'texture_mean': 14.36, 'perimeter_mean': 87.46, 'area_mean': 566.3, 'smoothness_mean': 0.09779, 'compactness_mean': 0.08129, 'concavity_mean': 0.06664, 'concave points_mean': 0.04781,
        'symmetry_mean': 0.1885, 'fractal_dimension_mean': 0.05766, 'radius_se': 0.2699, 'texture_se': 0.7886, 'perimeter_se': 2.058, 'area_se': 23.56, 'smoothness_se': 0.007149, 'compactness_se': 0.01436,
        'concavity_se': 0.01565, 'concave points_se': 0.009043, 'symmetry_se': 0.01689, 'fractal_dimension_se': 0.002326, 'radius_worst': 15.11, 'texture_worst': 19.26, 'perimeter_worst': 99.70, 'area_worst': 711.2,
        'smoothness_worst': 0.1440, 'compactness_worst': 0.1773, 'concavity_worst': 0.2390, 'concave points_worst': 0.1288, 'symmetry_worst': 0.2977, 'fractal_dimension_worst': 0.07259
    }

    M_EXAMPLE = {
        'radius_mean': 20.29, 'texture_mean': 14.34, 'perimeter_mean': 135.10, 'area_mean': 1297.0, 'smoothness_mean': 0.1003, 'compactness_mean': 0.1328, 'concavity_mean': 0.1980, 'concave points_mean': 0.1043,
        'symmetry_mean': 0.1809, 'fractal_dimension_mean': 0.05883, 'radius_se': 0.7572, 'texture_se': 0.7813, 'perimeter_se': 4.583, 'area_se': 94.03, 'smoothness_se': 0.005225, 'compactness_se': 0.01308,
        'concavity_se': 0.0186, 'concave points_se': 0.0134, 'symmetry_se': 0.01389, 'fractal_dimension_se': 0.003532, 'radius_worst': 24.54, 'texture_worst': 21.62, 'perimeter_worst': 152.2, 'area_worst': 1819.0,
        'smoothness_worst': 0.1620, 'compactness_worst': 0.2534, 'concavity_worst': 0.3109, 'concave points_worst': 0.1639, 'symmetry_worst': 0.3179, 'fractal_dimension_worst': 0.07662
    }

    with st.container():
        st.markdown("<div class='big-section'>", unsafe_allow_html=True)
        st.markdown("<div class='sect-head'>Step 3 — Predict New Patient</div>", unsafe_allow_html=True)
        st.markdown("Enter or autofill feature values below, and see vivid prediction — instantly.")
        
        if 'preset_vals' not in st.session_state:
            st.session_state['preset_vals'] = [float(df[f].mean()) for f in X.columns]

        def set_preset(preset):
            st.session_state['preset_vals'] = [preset[f] for f in X.columns]

        cols = st.columns(4)
        if st.button("Fill Benign Example"):
            set_preset(B_EXAMPLE)
        if st.button("Fill Malignant Example"):
            set_preset(M_EXAMPLE)

        patient_features = []
        for i, feat in enumerate(X.columns):
            with cols[i % 4]:
                val = st.number_input(feat, value=st.session_state['preset_vals'][i], key=feat)
                patient_features.append(val)

        if st.button("Make Prediction!", type="primary"):
            loaded_model = joblib.load("trained_model.pkl")
            loaded_scaler = joblib.load("scaler.pkl")
            loaded_le = joblib.load("labelencoder.pkl")
            arr = np.array(patient_features).reshape(1, -1)
            arr_s = loaded_scaler.transform(arr)
            label = loaded_model.predict(arr_s)[0]
            proba = 100 * loaded_model.predict_proba(arr_s)[0][label]
            make_pred_card(label, proba, loaded_le.classes_)
        st.markdown("</div>", unsafe_allow_html=True)

if __name__ == "__main__":
    page = st.sidebar.radio("Navigate:", ["Info", "Main App"])
    if page == "Info":
        info_screen()
    else:
        main_app()

    st.markdown("<div style='text-align:center;font-size:1.15em;color:#888;margin:30px'>Made with ❤ by <br> Dhairya Chavda (IU2241230350)<br> Rudri Pandya (IU2241230358) <br>Tanishq Patil (IU2241230359)</div>", unsafe_allow_html=True)
