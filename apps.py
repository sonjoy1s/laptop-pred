import numpy as np
import gradio as gr 
import pandas as pd 
import pickle


# Load model
with open("skrg.pkl", "rb") as file:
    model = pickle.load(file)


def predict_price(
    brand, name, spec_rating, processor, CPU, Ram, Ram_type,
    ROM, ROM_type, GPU, display_size, resolution_width,
    resolution_height, OS, warranty
):
    # ✅ Correct DataFrame (values, not strings)
    input_df = pd.DataFrame([{
        "brand": brand,
        "name": name,
        "spec_rating": spec_rating,
        "processor": processor,
        "CPU": CPU,
        "Ram": Ram,
        "Ram_type": Ram_type,
        "ROM": ROM,
        "ROM_type": ROM_type,
        "GPU": GPU,
        "display_size": display_size,
        "resolution_width": resolution_width,
        "resolution_height": resolution_height,
        "OS": OS,
        "warranty": warranty
    }])

    prediction = model.predict(input_df)[0]

    # If you used log(price) during training
    return float(np.expm1(prediction))


# ================= UI ================= #

custom_css = """
body {
    background: linear-gradient(135deg, #1a2a6c, #b21f1f, #fdbb2d);
    min-height: 100vh;
}

.gradio-container {
    max-width: 1000px !important;
    margin: auto;
    background: rgba(255, 255, 255, 0.10);
    backdrop-filter: blur(12px);
    border-radius: 24px;
    padding: 35px;
    box-shadow: 0 25px 60px rgba(0, 0, 0, 0.35);
}

h1 {
    text-align: center;
    color: #ffffff;
    font-size: 36px;
}

p {
    text-align: center;
    color: #e5e7eb;
    margin-bottom: 25px;
}

label {
    font-weight: 600;
    color: #f9fafb !important;
}

input, textarea {
    border-radius: 14px !important;
}

button {
    border-radius: 16px !important;
    font-size: 18px !important;
    font-weight: 600 !important;
    background: linear-gradient(90deg, #00c6ff, #0072ff) !important;
    color: white !important;
}
"""

interface_inputs = [
    gr.Textbox(label="Brand"),
    gr.Textbox(label="Name / Model"),
    gr.Number(label="Spec Rating ⭐"),
    gr.Textbox(label="Processor"),
    gr.Textbox(label="CPU"),
    gr.Number(label="RAM (GB)"),
    gr.Textbox(label="RAM Type"),
    gr.Number(label="ROM / Storage (GB)"),
    gr.Textbox(label="ROM Type (SSD / HDD)"),
    gr.Textbox(label="GPU"),
    gr.Number(label="Display Size (inches)"),
    gr.Number(label="Resolution Width"),
    gr.Number(label="Resolution Height"),
    gr.Textbox(label="Operating System"),
    gr.Number(label="Warranty (Years)")
]

app = gr.Interface(
    fn=predict_price,
    inputs=interface_inputs,
    outputs=gr.Number(label="💰 Predicted Laptop Price"),
    title="💻 Laptop Price Prediction",
    description="AI-based prediction of laptop price using detailed hardware specifications.",
    theme=gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="cyan",
        neutral_hue="slate"
    ),
    css=custom_css
)

app.launch()
