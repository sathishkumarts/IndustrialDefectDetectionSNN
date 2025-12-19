import snntorch as snn
from snntorch import surrogate


import os
import io
import traceback
from types import SimpleNamespace

import torch
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

import gradio as gr

from utils import get_transform, normalize
import AnomalyCLIP_lib
from prompt_ensemble import AnomalyCLIP_PromptLearner


# --------- Configuration (change variables here if needed) ---------
DEFAULT_CHECKPOINT = os.path.join("checkpoints", "9_12_4_multiscale", "epoch_15.pth")
IMAGE_SIZE = 518
FEATURES_LIST = [24]
DEPTH = 9
N_CTX = 12
T_N_CTX = 4
FEATURE_MAP_LAYER = [0]
SIGMA = 4
ANOMALY_THRESHOLD_DEFAULT = 0.15
# ------------------------------------------------------------------


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------- SNN Decision Layer ----------------
class SNNDecision:
    def __init__(self, threshold=1.0):
        self.beta = 0.9  # membrane leak
        self.lif = snn.Leaky(
            beta=self.beta,
            spike_grad=surrogate.fast_sigmoid(),
            threshold=threshold
        )
        self.mem = None

    def reset(self):
        self.mem = None

    def step(self, x):
        # x: scalar anomaly evidence
        x = torch.tensor([x])
        spk, self.mem = self.lif(x, self.mem)
        return int(spk.item())



class AnomalyCLIPInference:
    def __init__(self, checkpoint_path=DEFAULT_CHECKPOINT):
        self.checkpoint_path = checkpoint_path
        self.device = _device()
        self.model = None
        self.prompt_learner = None
        self.text_features = None
        self.preprocess = None
        self._load_model()

        self.snn_decision = SNNDecision(threshold=0.15)


    def _load_model(self):
        if not os.path.isfile(self.checkpoint_path):
            # Leave model as None; caller should handle this gracefully
            return

        try:
            params = {"Prompt_length": N_CTX, "learnabel_text_embedding_depth": DEPTH, "learnabel_text_embedding_length": T_N_CTX}
            model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=self.device, design_details=params)
            model.eval()

            # Prepare transforms using get_transform helper
            args = SimpleNamespace(image_size=IMAGE_SIZE)
            preprocess, _ = get_transform(args)

            # load prompt learner weights
            prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), params)
            checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
            prompt_learner.load_state_dict(checkpoint["prompt_learner"]) if "prompt_learner" in checkpoint else prompt_learner.load_state_dict(checkpoint)
            prompt_learner.to(self.device)
            model.to(self.device)
            model.visual.DAPM_replace(DPAM_layer=20)

            prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None)
            text_features = model.encode_text_learn(prompts, tokenized_prompts, compound_prompts_text).float()
            text_features = torch.stack(torch.chunk(text_features, dim=0, chunks=2), dim=1)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            self.model = model
            self.prompt_learner = prompt_learner
            self.text_features = text_features
            self.preprocess = preprocess
        except Exception:
            # keep it silent here; Gradio will present errors
            self.model = None

    def is_ready(self):
        return self.model is not None

    def infer(self, pil_image, threshold=ANOMALY_THRESHOLD_DEFAULT):
        # Returns: status(str), score(float), heatmap(PIL), overlay(PIL)
        if not self.is_ready():
            return "ERROR: checkpoint not found or model failed to load.", None, None, None

        try:
            device = self.device
            model = self.model
            text_features = self.text_features

            # preprocess image
            if isinstance(pil_image, np.ndarray):
                pil_image = Image.fromarray(pil_image)
            img_t = self.preprocess(pil_image)
            image = img_t.reshape(1, 3, IMAGE_SIZE, IMAGE_SIZE).to(device)

            with torch.no_grad():
                image_features, patch_features = model.encode_image(image, FEATURES_LIST, DPAM_layer=20)
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)

                text_probs = image_features @ text_features.permute(0, 2, 1)
                text_probs = (text_probs / 0.07).softmax(-1)
                text_probs = text_probs[:, 0, 1]
                anomaly_map_list = []
                for idx, patch_feature in enumerate(patch_features):
                    if idx >= FEATURE_MAP_LAYER[0]:
                        patch_feature = patch_feature / patch_feature.norm(dim=-1, keepdim=True)
                        similarity, _ = AnomalyCLIP_lib.compute_similarity(patch_feature, text_features[0])
                        similarity_map = AnomalyCLIP_lib.get_similarity_map(similarity[:, 1:, :], IMAGE_SIZE)
                        anomaly_map = (similarity_map[..., 1] + 1 - similarity_map[..., 0]) / 2.0
                        anomaly_map_list.append(anomaly_map)

                #anomaly_map = torch.stack(anomaly_map_list).sum(dim=0)
                #anomaly_map = torch.stack([torch.from_numpy(gaussian_filter(i, sigma=SIGMA)) for i in anomaly_map.detach().cpu()], dim=0)

                anomaly_map = torch.stack(anomaly_map_list).sum(dim=0)
                anomaly_map = torch.stack([
                    torch.from_numpy(gaussian_filter(i, sigma=SIGMA))
                    for i in anomaly_map.detach().cpu()
                ], dim=0)

                # ===============================
                # 🔥 SNN-INSPIRED HEATMAP FILTER
                # ===============================
                mean_val = anomaly_map.mean()
                std_val = anomaly_map.std()

                anomaly_map[anomaly_map < (mean_val + 1.5 * std_val)] = 0


                # anomaly score (image-level)
                score = float(text_probs.detach().cpu().numpy().ravel()[0])

            # prepare heatmap and overlay images (no file saving)
            heatmap_img = _make_heatmap_image(anomaly_map.detach().cpu().numpy(), IMAGE_SIZE)
            overlay_img = _make_overlay(pil_image, anomaly_map.detach().cpu().numpy(), IMAGE_SIZE)

            #status = "DEFECTIVE" if score > threshold else "GOOD"
            # -------- SNN-based decision --------
            self.snn_decision.reset()

            input_current = max(0.0, score - threshold)
            spike = self.snn_decision.step(input_current)

            status = "DEFECTIVE" if spike == 1 else "GOOD"

            return status, float(score), heatmap_img, overlay_img

        except Exception as e:
            tb = traceback.format_exc()
            return f"ERROR during inference: {str(e)}\n{tb}", None, None, None


def _make_heatmap_array(anomaly_map_np, img_size):
    # anomaly_map_np shape: (n_samples=1, H, W) or (H, W)
    # We will reduce to single HxW by summing along 0 if needed
    arr = anomaly_map_np
    if arr.ndim == 3:
        arr = arr.sum(axis=0)
    arr = normalize(arr)
    arr = (arr * 255).astype(np.uint8)
    # apply colormap using OpenCV
    import cv2
    cmap = cv2.applyColorMap(arr, cv2.COLORMAP_JET)
    cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cmap)


def _make_heatmap_image(anomaly_map_np, img_size):
    return _make_heatmap_array(anomaly_map_np, img_size)


def _make_overlay(original_pil, anomaly_map_np, img_size, alpha=0.5):
    heatmap = _make_heatmap_array(anomaly_map_np, img_size)
    # resize original to img_size
    orig = original_pil.convert("RGB").resize((img_size, img_size))
    orig_arr = np.asarray(orig, dtype=float)
    heat_arr = np.asarray(heatmap, dtype=float)
    blended = (alpha * orig_arr + (1 - alpha) * heat_arr).astype(np.uint8)
    return Image.fromarray(blended)


# ----------------------------------------------------------------------------
# Instantiate model once for the app
MODEL = AnomalyCLIPInference(checkpoint_path=DEFAULT_CHECKPOINT)


def run_detection(image, threshold):
    # Gradio wrapper: returns (status_text, score_text, heatmap_img, overlay_img, original_img)
    if image is None:
        return "ERROR: No image provided.", "", None, None, None

    status, score, heatmap, overlay = MODEL.infer(image, threshold=threshold)
    if status is None:
        return "ERROR: unknown failure.", "", None, None, None

    if status.startswith("ERROR"):
        return status, "", None, None, None

    score_text = f"{score:.4f}"
    return status, score_text, heatmap, overlay, Image.fromarray(np.asarray(image).astype(np.uint8))


def main():

    # Custom CSS for dark industrial theme and layout
    css = '''
    /* Background gradient */
    body { background: linear-gradient(180deg, #071122 0%, #0b1016 50%, #000000 100%); }
    .gradio-container { background: transparent; }
    /* Title styling */
    #title { text-align: center; color: #e6f7ff; font-weight: 700; }
    #title h1 { font-size: 1.9rem; text-shadow: 0 0 12px rgba(0,200,255,0.08); }
    #title p { color: #bfeeff; opacity: 0.9; margin-top: -8px; }

    /* Card style */
    .card { background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01)); border-radius: 12px; padding: 14px; box-shadow: 0 6px 20px rgba(2,12,27,0.6); border: 1px solid rgba(255,255,255,0.03); }

    /* Small preview */
    .preview img { width: 160px !important; height: 160px !important; object-fit: cover; border-radius: 8px; }

    /* Heatmap & overlay large */
    .large-image img { width: 100% !important; height: auto !important; border-radius: 8px; box-shadow: 0 8px 30px rgba(0,0,0,0.6); }

    /* Controls */
    .controls .gr-button { background: linear-gradient(90deg,#05f0ff,#00c78a) !important; color: #032226 !important; font-weight: 700; padding: 12px 18px; border-radius: 10px; }
    .controls .gr-slider { accent-color: #00e5ff; }

    /* Decision box */
    .decision-card { display:flex; flex-direction:column; align-items:center; justify-content:center; padding:18px; }
    .decision { font-size:2.2rem; font-weight:800; letter-spacing:0.02em; }
    .decision.good { color:#00ff9c; text-shadow: 0 6px 24px rgba(0,255,156,0.06); }
    .decision.defective { color:#ff4d6d; text-shadow: 0 6px 24px rgba(255,77,109,0.06); }
    .score { margin-top:6px; color:#cfeff3; opacity:0.95; }

    /* Footer */
    .footer { color:#cfeff3; opacity:0.95; font-size:0.95rem; }

    /* Responsive tweaks */
    @media (max-width: 900px) { .preview img { width:120px; height:120px } }
    '''

    # Build Gradio UI with Blocks
    with gr.Blocks(title="SNN - Industrial Defect Detection") as demo:
        gr.Markdown("""
        # Smart Industrial Defect Detection with SNN-Based Decision Making
        
        <p style='text-align:center; font-size:0.95rem; margin-top:-8px; color:#bfeeff'>Bio-Inspired Spiking Neural Network enhanced visual inspection system</p>
        """, elem_id="title")

        # Bento grid: top row (preview | heatmap)
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=200):
                with gr.Group(elem_classes="card preview"):
                    gr.Markdown("**Upload Preview**", elem_id="preview_label")
                    inp = gr.Image(type="pil", label=None, interactive=True)
            with gr.Column(scale=3, min_width=420):
                with gr.Group(elem_classes="card large-image"):
                    gr.Markdown("**Anomaly Heatmap**")
                    heatmap_out = gr.Image(label=None, interactive=False)

        # Second row: controls | overlay + decision
        with gr.Row():
            with gr.Column(scale=1, min_width=300):
                with gr.Group(elem_classes="card controls"):
                    gr.Markdown("**Controls**")
                    threshold = gr.Slider(minimum=0.0, maximum=1.0, value=ANOMALY_THRESHOLD_DEFAULT, label=None)
                    run_btn = gr.Button("Run Detection")
                    # keep original returned image hidden to satisfy backend outputs
                    orig_out = gr.Image(visible=False)
            with gr.Column(scale=3, min_width=420):
                with gr.Group(elem_classes="card large-image"):
                    gr.Markdown("**Overlay Result**")
                    overlay_out = gr.Image(label=None, interactive=False)
                    with gr.Row():
                        with gr.Column(scale=1):
                            with gr.Group(elem_classes="card decision-card"):
                                status_out = gr.HTML("<div class='decision'>-</div>")
                                score_out = gr.HTML("<div class='score'>Anomaly score: -</div>")

        # Footer
        with gr.Row():
            with gr.Column():
                with gr.Group(elem_classes="card footer"):
                    gr.Markdown("**Final Year Project – CSE**")
                    gr.Markdown("""
                    **Name** : Akshaya J  
                    **Department** : Computer Science and Engineering  
                    **Project Type** : Final Year Project  

                    This project uses a Spiking Neural Network (SNN) inspired decision layer to improve industrial defect detection by reducing false positives and making decisions more robust and biologically inspired.
                    """)

        # UI wrapper to format outputs without touching backend logic
        def ui_run(image, threshold_val):
            status, score_text, heatmap_img, overlay_img, orig_img = run_detection(image, threshold_val)
            # format status HTML with color classes
            if isinstance(status, str) and status.startswith("ERROR"):
                status_html = f"<div class='decision' style='color:#ffb86b'>{status}</div>"
                score_html = "<div class='score'></div>"
            else:
                cls = 'good' if status == 'GOOD' else 'defective'
                status_html = f"<div class='decision {cls}'>{status}</div>"
                score_html = f"<div class='score'>Anomaly score: {score_text}</div>"

            return status_html, score_html, heatmap_img, overlay_img, orig_img

        # Wire the button: outputs map to our UI components (keep orig_out hidden)
        run_btn.click(fn=ui_run, inputs=[inp, threshold], outputs=[status_out, score_out, heatmap_out, overlay_out, orig_out])

    demo.launch(css=css)


if __name__ == '__main__':
    main()
