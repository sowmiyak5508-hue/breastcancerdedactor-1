import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer

# -----------------------------
# Load Dataset
# -----------------------------
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target  # 0 = malignant, 1 = benign

# -----------------------------
# Train Model
# -----------------------------
X = df[data.feature_names]
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)

# -----------------------------
# Streamlit Inputs
# -----------------------------
st.title("Breast Cancer Prediction with Graph")

st.subheader("Enter Patient Details:")
patient_data = {}
for feature in data.feature_names[:5]:  # Example: only first 5 features for simplicity
    patient_data[feature] = st.number_input(f"{feature}", min_value=0.0, max_value=50.0, value=float(df[feature].mean()))

patient_df = pd.DataFrame([patient_data])

# -----------------------------
# Prediction
# -----------------------------
prediction = model.predict(patient_df)[0]
prediction_prob = model.predict_proba(patient_df)[0]

if prediction == 0:
    st.warning("Prediction: Malignant")
else:
    st.success("Prediction: Benign")

# -----------------------------
# Plot Feature Ranges & Prediction
# -----------------------------
fig = go.Figure()

# Add patient's feature values
fig.add_trace(go.Bar(
    x=list(patient_data.keys()),
    y=list(patient_data.values()),
    name="Patient Values",
    marker_color='indianred'
))

# Add average feature value for benign
fig.add_trace(go.Bar(
    x=list(patient_data.keys()),
    y=[df[df['target']==1][f].mean() for f in patient_data.keys()],
    name="Average Benign",
    marker_color='lightgreen'
))

# Add average feature value for malignant
fig.add_trace(go.Bar(
    x=list(patient_data.keys()),
    y=[df[df['target']==0][f].mean() for f in patient_data.keys()],
    name="Average Malignant",
    marker_color='orange'
))

fig.update_layout(
    title="Patient Features vs Average Benign/Malignant",
    barmode='group',
    yaxis_title="Feature Value"
)

st.plotly_chart(fig)

# -----------------------------
# Display Prediction Probabilities
# -----------------------------
st.subheader("Prediction Probabilities:")
st.write(f"Benign: {prediction_prob[1]*100:.2f}%")
st.write(f"Malignant: {prediction_prob[0]*100:.2f}%")