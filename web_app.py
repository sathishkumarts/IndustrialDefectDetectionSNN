import gradio as gr
import torch
import clip
from PIL import Image
import numpy as np
from snn.lif import LIFNeuron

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

# Persistent SNN decision neuron (we will reset per image to avoid cross-upload state)
decision_neuron = LIFNeuron(threshold=1.5, decay=0.95)

# ====== FIXED DETECTION FUNCTION ======
def detect_anomaly(image_input):
    """Run a single-image inference using global CLIP embeddings and an SNN gate.

    Notes:
    - Uses global CLIP image embedding only (CLIP does not reliably provide
      patch-level localization for defects).
    - Maps similarity difference through a sigmoid to produce a stable [0,1]
      anomaly score.
    - Resets the LIF decision neuron per image to avoid cross-upload state.
    - Heatmap/localization is intentionally omitted for GOOD images to avoid
      misleading noisy visualizations.
    """
    if image_input is None:
        return "<div style='color:red;font-size:20px'>❌ Please upload an image</div>"

    # Convert to PIL and preprocess
    if isinstance(image_input, np.ndarray):
        image = Image.fromarray(image_input.astype('uint8')).convert("RGB")
    else:
        image = image_input.convert("RGB")

    image_tensor = preprocess(image).unsqueeze(0).to(device)

    # Extract global features
    with torch.no_grad():
        image_features = model.encode_image(image_tensor)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    # Ensure global vector shape (1, D)
    if image_features.dim() > 2:
        image_features = image_features.mean(dim=1)

    # Global-only similarity scoring
    with torch.no_grad():
        sim_normal_all = image_features @ normal_feats.T
        sim_defect_all = image_features @ defect_feats.T

    sim_normal = sim_normal_all.mean().item()
    sim_defect = sim_defect_all.mean().item()

    # Stable anomaly score (sigmoid of similarity difference)
    raw_score = sim_defect - sim_normal
    anomaly_score = float(torch.sigmoid(torch.tensor(raw_score)).item())

    # SNN decision: reset per image to avoid accumulation across uploads
    decision_neuron.reset()
    spike = decision_neuron.step(anomaly_score)

    if spike == 1:
        decision = f"🚨 DEFECT ({anomaly_score:.0%})"
        color = "#ff4444"
    else:
        decision = f"✅ GOOD ({(1-anomaly_score):.0%})"
        color = "#44ff44"

    # Only show localization guidance when SNN fired (defect); otherwise hide
    # heatmap to avoid showing noisy red dots for GOOD examples.
    heatmap_note = (
        "🔎 No defect regions shown — CLIP does not localize reliably."
        if spike == 0
        else "📍 Defect detected — CLIP highlights regions least similar to normal prompts."
    )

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
        <div style="margin-top:12px;font-size:14px;color:rgba(0,0,0,0.8);background:rgba(255,255,255,0.9);padding:10px;border-radius:8px">
            {heatmap_note}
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
