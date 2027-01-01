import gradio as gr
import cv2
import numpy as np
from PIL import Image

from vision import FacePipeline, annotate

pipeline = FacePipeline()


def predict_emotion(image):
    if image is None:
        return None, "No image provided"
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
    rgb = np.asarray(image)
    if rgb.ndim == 2:
        rgb = cv2.cvtColor(rgb, cv2.COLOR_GRAY2RGB)
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    face = pipeline.detect(frame)
    if face is None:
        return rgb, "No face detected"
    annotate(frame, face)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), f"Detected emotion: {face[-1]}"


# Create Gradio interface
with gr.Blocks(title="Smilo😃 - Real-Time Emotion Detection") as demo:
    gr.HTML("""
    <div style="background: linear-gradient(90deg, #FF9933 0%, #D0B264 50%, #469F93 100%); 
                padding: 40px; 
                border-radius: 12px; 
                text-align: center; 
                color: white; 
                font-family: 'Helvetica Neue', Arial, sans-serif;
                margin-bottom: 20px;">
        <h1 style="color: white; margin: 0; margin-bottom: 10px; font-weight: 900; font-size: 3.5em; display: flex; align-items: center; justify-content: center; gap: 10px;">
            Smilo <span style="font-size: 0.9em;">😃</span>
        </h1>
        <p style="color: #f0f0f0; font-size: 1.2em; margin: 0; font-weight: 400; letter-spacing: 0.5px;">Real-Time Emotion Detection powered by PyTorch</p>
    </div>
    """)
    
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(
                label="Input Image",
                type="pil",
                sources=["upload", "webcam"]
            )
            submit_btn = gr.Button("Predict Emotion", variant="primary")
        
        with gr.Column():
            image_output = gr.Image(label="Annotated Image")
            emotion_output = gr.Textbox(label="Prediction Result", interactive=False)
    
    # Connect the function to the button
    submit_btn.click(
        fn=predict_emotion,
        inputs=[image_input],
        outputs=[image_output, emotion_output]
    )
    
    # Also run prediction when image is uploaded
    image_input.change(
        fn=predict_emotion,
        inputs=[image_input],
        outputs=[image_output, emotion_output]
    )


if __name__ == "__main__":
    demo.launch()