import gradio as gr
import torch
import clip
from PIL import Image
import numpy as np

# ====== SETUP ======
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🔄 Using device: {device}")

# Load model (handles ViT-L/14 fallback automatically)
#model, preprocess = clip.load("ViT-B/32", device=device, jit=False)
model, preprocess = clip.load("ViT-L/14@336px", device=device, jit=False)

# Stronger, multi-prompt design (normal vs defect)
normal_prompts = [
    "a normal industrial product with a uniform surface",
    "a clean product with no visible defects or damage",
    "an intact object with smooth texture and consistent structure",
    "a product in good condition with no cracks, scratches, or anomalies",
    "a well-manufactured object with regular shape and appearance",
]

defect_prompts = [
    "an industrial product with visible surface defects",
    "a damaged object with cracks, scratches, or broken parts",
    "a product showing abnormal texture or irregular structure",
    "an object with contamination, deformation, or missing material",
    "a defective industrial product with visible anomalies",
]

# Encode multiple normal & defect prompts
with torch.no_grad():
    normal_tokens = clip.tokenize(normal_prompts).to(device)
    defect_tokens = clip.tokenize(defect_prompts).to(device)

    normal_feats = model.encode_text(normal_tokens)
    defect_feats = model.encode_text(defect_tokens)

    # L2-normalize each embedding
    normal_feats = normal_feats / normal_feats.norm(dim=-1, keepdim=True)
    defect_feats = defect_feats / defect_feats.norm(dim=-1, keepdim=True)

print("✅ Model & prompts loaded!")

# ====== FIXED DETECTION FUNCTION ======
def detect_anomaly(image_input):
    if image_input is None:
        return "<div style='color:red;font-size:20px'>❌ Please upload an image</div>"
    
    # Convert to PIL
    if isinstance(image_input, np.ndarray):
        image = Image.fromarray(image_input.astype('uint8')).convert("RGB")
    else:
        image = image_input.convert("RGB")
    
    # Process image
    image_tensor = preprocess(image).unsqueeze(0).to(device)
    
    # Extract features
    with torch.no_grad():
        image_features = model.encode_image(image_tensor)
        image_features /= image_features.norm(dim=-1, keepdim=True)
    
    # Pool if multi-dimensional (ViT-L/14 case)
    if image_features.dim() > 2:
        image_features = image_features.mean(dim=1)  # (1, D)

    # Compute similarity to each prompt and average
    # image_features: (1, D), normal_feats/defect_feats: (N, D)
    sim_normal_all = image_features @ normal_feats.T       # (1, N_normal)
    sim_defect_all = image_features @ defect_feats.T       # (1, N_defect)

    sim_normal = sim_normal_all.mean().item()
    sim_defect = sim_defect_all.mean().item()

    # Anomaly score: how much closer to defect than normal
    raw_score = sim_defect - sim_normal
    # Map to [0,1] range (roughly)
    anomaly_score = max(0.0, min(1.0, (raw_score + 1.0) / 2.0))

    # Stricter threshold for MVTec-style defects
    threshold = 0.3  # lower threshold → more images flagged as DEFECT

    if anomaly_score > threshold:
        decision = f"🚨 DEFECT ({anomaly_score:.0%})"
        color = "#ff4444"
    else:
        decision = f"✅ GOOD ({(1-anomaly_score):.0%})"
        color = "#44ff44"
    
    return f"""
    <div style="background:{color};color:white;padding:25px;border-radius:15px;
                text-align:center;font-size:22px;font-weight:bold">
        {decision}
        <br><br>
        <div style="font-size:16px;background:rgba(0,0,0,0.3);padding:15px;
                    border-radius:10px;margin-top:15px">
            <strong>📊 Anomaly Score:</strong> {anomaly_score:.1%}<br>
            <strong>✅ Normal Match:</strong> {sim_normal:.3f}<br>
            <strong>❌ Defect Match:</strong> {sim_defect:.3f}
        </div>
    </div>
    """

# ====== WEB INTERFACE ======
with gr.Blocks(title="AnomalyCLIP - Defect Detector") as demo:
    gr.Markdown("# 🔍 **AnomalyCLIP** - Industrial Defect Detection")
    gr.Markdown("**Zero-shot detection • No training needed • Works on any product**")
    
    with gr.Row():
        image_input = gr.Image(label="📸 Upload Image (JPG/PNG)", type="pil")
        result_output = gr.HTML(label="📊 Detection Results")
    
    gr.Button("🚀 **DETECT DEFECTS**", variant="primary", size="lg").click(
        detect_anomaly, image_input, result_output
    )
    
    gr.Markdown("""
    ### 🎯 **Works on:**
    - Bottles • PCBs • Metal parts • Textiles • Capsules • Pills
    - **Any industrial product** (zero-shot learning)

    ### ⚡ **How it works:**
    CLIP Vision-Language Model compares your image to "normal" vs "defect" concepts
    """)

demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
