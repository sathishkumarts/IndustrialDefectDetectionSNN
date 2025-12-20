import os
from types import SimpleNamespace

import torch
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from utils import get_transform, normalize
import AnomalyCLIP_lib
from prompt_ensemble import AnomalyCLIP_PromptLearner

# --------- Same config as in perp.py ---------
DEFAULT_CHECKPOINT = os.path.join("checkpoints", "9_12_4_multiscale", "epoch_15.pth")
IMAGE_SIZE = 336
FEATURES_LIST = [24]
DEPTH = 9
N_CTX = 12
T_N_CTX = 4
FEATURE_MAP_LAYER = [0]
SIGMA = 4
ALPHA = 0.7        # must match self.alpha in main code
K_RATIO = 0.01     # must match self.k_ratio in main code
DATA_ROOT = os.path.join("data", "mvtec")  # adjust if your path is different
PERCENTILE = 99
# ------------------------------------------------


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def topk_mean_map(anomaly_map_np, k_ratio=0.005):
    arr = anomaly_map_np
    if arr.ndim == 3:
        arr = arr.sum(axis=0)
    flat = arr.flatten()
    k = max(1, int(len(flat) * k_ratio))
    flat_sorted = np.sort(flat)
    return float(flat_sorted[-k:].mean())


def main():
    device = _device()
    print("Using device:", device)

    if not os.path.isfile(DEFAULT_CHECKPOINT):
        print("Checkpoint not found:", DEFAULT_CHECKPOINT)
        return

    # ---- Load model & prompts (same as in _load_model) ----
    print("Loading AnomalyCLIP...")
    params = {"Prompt_length": N_CTX,
              "learnabel_text_embedding_depth": DEPTH,
              "learnabel_text_embedding_length": T_N_CTX}
    model, _ = AnomalyCLIP_lib.load("ViT-L/14@336px", device=device, design_details=params)
    model.eval()

    args = SimpleNamespace(image_size=IMAGE_SIZE)
    preprocess, _ = get_transform(args)

    prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), params)
    checkpoint = torch.load(DEFAULT_CHECKPOINT, map_location="cpu")
    if "prompt_learner" in checkpoint:
        prompt_learner.load_state_dict(checkpoint["prompt_learner"])
    else:
        prompt_learner.load_state_dict(checkpoint)
    prompt_learner.to(device)
    model.to(device)
    model.visual.DAPM_replace(DPAM_layer=20)

    prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None)
    text_features = model.encode_text_learn(
        prompts, tokenized_prompts, compound_prompts_text
    ).float()
    text_features = torch.stack(torch.chunk(text_features, dim=0, chunks=2), dim=1)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    # ---- Walk GOOD train images and compute scores ----
    if not os.path.isdir(DATA_ROOT):
        print("MVTec root not found:", DATA_ROOT)
        return

    scores = []
    print("Starting adaptive threshold computation over GOOD images...")
    print("DATA_ROOT:", DATA_ROOT)

    for category in sorted(os.listdir(DATA_ROOT)):
        cat_train = os.path.join(DATA_ROOT, category, "train")
        good_dir = os.path.join(cat_train, "good")
        if not os.path.isdir(good_dir):
            continue

        print(f"Category: {category} - good dir: {good_dir}")
        for root, _, files in os.walk(good_dir):
            for f in files:
                if not f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    continue
                p = os.path.join(root, f)
                try:
                    pil = Image.open(p).convert("RGB")
                    img_t = preprocess(pil).reshape(1, 3, IMAGE_SIZE, IMAGE_SIZE).to(device)

                    with torch.no_grad():
                        image_features, patch_features = model.encode_image(
                            img_t, FEATURES_LIST, DPAM_layer=20
                        )
                        image_features = image_features / image_features.norm(
                            dim=-1, keepdim=True
                        )

                        text_probs = image_features @ text_features.permute(0, 2, 1)
                        text_probs = (text_probs / 0.07).softmax(-1)
                        text_prob = float(
                            text_probs[:, 0, 1].detach().cpu().numpy().ravel()[0]
                        )

                        # anomaly maps
                        anomaly_map_list = []
                        for idx, patch_feature in enumerate(patch_features):
                            if idx >= FEATURE_MAP_LAYER[0]:
                                patch_feature = patch_feature / patch_feature.norm(
                                    dim=-1, keepdim=True
                                )
                                similarity, _ = AnomalyCLIP_lib.compute_similarity(
                                    patch_feature, text_features[0]
                                )
                                similarity_map = AnomalyCLIP_lib.get_similarity_map(
                                    similarity[:, 1:, :], IMAGE_SIZE
                                )
                                anomaly_map = (
                                    similarity_map[..., 1]
                                    + 1
                                    - similarity_map[..., 0]
                                ) / 2.0
                                anomaly_map_list.append(anomaly_map)
                        if len(anomaly_map_list) == 0:
                            continue

                        anomaly_map = torch.stack(anomaly_map_list).sum(dim=0)
                        # simple blur
                        anomaly_np = anomaly_map.detach().cpu().numpy()
                        if anomaly_np.ndim == 3:
                            anomaly_np = anomaly_np.sum(axis=0)
                        anomaly_np = gaussian_filter(anomaly_np, sigma=SIGMA)
                        anomaly_map = torch.from_numpy(anomaly_np).unsqueeze(0)

                        heatmap_np = anomaly_map.detach().cpu().numpy()
                        heatmap_stat = topk_mean_map(heatmap_np, k_ratio=K_RATIO)
                        image_score = ALPHA * text_prob + (1.0 - ALPHA) * heatmap_stat
                        scores.append(image_score)

                    if len(scores) % 50 == 0:
                        print(f"Processed {len(scores)} GOOD images so far...")

                except Exception as e:
                    print("Error on", p, ":", e)
                    continue

    if not scores:
        print("No GOOD scores computed; check DATA_ROOT path.")
        return

    scores_np = np.array(scores)
    thr = float(np.percentile(scores_np, PERCENTILE))
    print("\n========================================")
    print(f"Computed adaptive threshold (P{PERCENTILE}): {thr:.4f}")
    print("Use this as ANOMALY_THRESHOLD_DEFAULT in your main code.")
    print("========================================\n")


if __name__ == "__main__":
    main()
