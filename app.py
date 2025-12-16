import gradio as gr
import torch
import clip
from PIL import Image
import numpy as np

print("🔄 Loading AnomalyCLIP...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using: {device}")

model, preprocess = clip.load("ViT-B/32", device=device)

text_inputs = clip.tokenize(["a normal image", "an image with defects"]).to(device)
with torch.no_grad():
    text_features = model.encode_text(text_inputs)
    text_features /= text_features.norm(dim=-1, keepdim=True)
normal_feat = text_features[0]
abnormal_feat = text_features[1]

def detect(image):
    if image is None:
        return "❌ Upload an image first"
    
    image = Image.fromarray(image.astype('uint8')).convert("RGB") if isinstance(image, np.ndarray) else image.convert("RGB")
    img_tensor = preprocess(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        img_feat = model.encode_image(img_tensor)
        img_feat /= img_feat.norm(dim=-1, keepdim=True)
    
    sim_normal = (img_feat @ normal_feat.T).item()
    sim_abnormal = (img_feat @ abnormal_feat.T).item()
    score = max(0, min(1, (sim_abnormal - sim_normal + 1) / 2))
    
    if score > 0.5:
        color = "#ff4444"
        decision = f"🚨 DEFECT ({score:.0%})"
    else:
        color = "#44ff44"
        decision = f"✅ GOOD ({(1-score):.0%})"
    
    return f"""
    <div style="background:{color};color:white;padding:25px;border-radius:15px;text-align:center;font-size:22px;font-weight:bold">
        {decision}
        <br><br>
        <div style="font-size:16px;background:rgba(0,0,0,0.3);padding:15px;border-radius:10px">
            Score: {score:.1%}<br>
            Normal: {sim_normal:.3f}<br>
            Defect: {sim_abnormal:.3f}
        </div>
    </div>
    """

with gr.Blocks(title="AnomalyCLIP") as demo:
    gr.Markdown("# 🔍 AnomalyCLIP - Industrial Defect Detector")
    gr.Markdown("**Zero-shot detection - No training needed!**")
    
    image_input = gr.Image(label="📸 Upload Image", type="numpy")
    result = gr.HTML(label="Results")
    
    gr.Button("🚀 Detect Defects", size="lg").click(detect, image_input, result)

demo.launch(share=False)
