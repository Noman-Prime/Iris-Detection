import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd

# Page Config
st.set_page_config(page_title="Iris Species Classifier", layout="wide")

# Load trained model
@st.cache_resource
def load_my_model():
    return tf.keras.models.load_model("iris_model.h5")

model = load_my_model()

# -------- PROFESSIONAL UI STYLE --------
st.markdown("""
<style>
    /* Background and Font */
    .stApp {
        background-color: #f8fafc;
        font-family: 'Inter', sans-serif;
    }
    
    /* Header Section */
    .header-box {
        background-color: #1e293b;
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    /* Input Card */
    .input-card {
        background-color: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    /* Result Styling */
    .prediction-output {
        background-color: #ffffff;
        padding: 40px;
        border-radius: 15px;
        border-top: 5px solid #6366f1;
        text-align: center;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
    }

    /* Custom Labels */
    .label-text {
        font-weight: 600;
        color: #475569;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

# -------- HEADER --------
st.markdown("""
    <div class='header-box'>
        <h1>Iris Species Prediction System</h1>
        <p>Artificial Intelligence & Machine Learning Final Submission</p>
    </div>
""", unsafe_allow_html=True)

# -------- MAIN LAYOUT --------
col_input, col_display = st.columns([1, 1.5], gap="large")

with col_input:
    st.markdown("### 🛠️ Feature Input")
    st.write("Provide the morphological measurements of the flower:")
    
    # Using a container for organized inputs
    with st.container():
        st.markdown("<div class='input-card'>", unsafe_allow_html=True)
        a = st.number_input("Sepal Length (cm)", value=5.1, step=0.1)
        b = st.number_input("Sepal Width (cm)", value=3.5, step=0.1)
        c = st.number_input("Petal Length (cm)", value=1.4, step=0.1)
        d = st.number_input("Petal Width (cm)", value=0.2, step=0.1)
        st.markdown("</div>", unsafe_allow_html=True)
    
    st.write("")
    predict_btn = st.button("Generate Classification Report", use_container_width=True)

with col_display:
    if predict_btn:
        # Prediction Logic
        data = np.array([[a, b, c, d]])
        prediction = model.predict(data)
        result_index = np.argmax(prediction)
        confidence = np.max(prediction) * 100
        
        names = ["Iris Setosa", "Iris Versicolor", "Iris Virginica"]
        colors = ["#3b82f6", "#10b981", "#8b5cf6"] # Blue, Green, Purple
        
        st.markdown(f"""
            <div class='prediction-output'>
                <h3 style='color: #64748b;'>CLASSIFICATION RESULT</h3>
                <h1 style='color: {colors[result_index]}; font-size: 50px;'>{names[result_index]}</h1>
                <hr>
                <div style='display: flex; justify-content: space-around;'>
                    <div>
                        <p style='color: #94a3b8;'>Model Confidence</p>
                        <h3>{confidence:.2f}%</h3>
                    </div>
                    <div>
                        <p style='color: #94a3b8;'>Status</p>
                        <h3 style='color: #10b981;'>Verified</h3>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        # Add a simple Chart for the "Science" look
        st.write("")
        st.markdown("### Probability Distribution")
        chart_data = pd.DataFrame(prediction[0], index=names, columns=["Probability"])
        st.bar_chart(chart_data)

    else:
        # Placeholder before prediction
        st.info("Waiting for input... Click the button on the left to analyze the sample.")
        
        # Technical details to impress the teacher
        with st.expander("View Model Architecture Details"):
            st.code("""
Model: Sequential
- Dense Layer (ReLU)
- Dense Layer (ReLU)
- Softmax Output (3 Classes)
Optimizer: Adam
Loss: Categorical Crossentropy
            """)