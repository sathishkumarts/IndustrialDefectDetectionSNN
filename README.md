# Industrial Defect Detection Using Spiking Neural Network–Based Decision System

## 📌 Project Type

Final Year Project – Computer Science and Engineering  
Author: **Akshaya J**

---

## 🏭 Project Overview

This project presents an intelligent industrial defect detection system that combines deep visual feature analysis with a Spiking Neural Network (SNN)–based decision layer.  
The goal is to accurately identify defective products in real-world industrial environments while minimizing false alarms, a common limitation of traditional vision-based inspection systems.  

The system is trained and evaluated on the **MVTec Industrial Defect Detection Dataset**, which contains images of industrial objects with various defect types as well as normal samples.  
The main innovation is the use of an SNN as the final decision maker, making the system more robust, biologically inspired, and suitable for deployment in smart factories.  

---

## 🧠 Why Spiking Neural Networks (SNN)?

Spiking Neural Networks are third-generation neural networks inspired by the way the human brain processes information using discrete spikes over time.  

**Key benefits of using SNN in this project:**

- Noise-resistant decision making through temporal evidence accumulation  
- Event-driven processing that reacts only when needed  
- Reduced false positives compared to fixed global thresholds  
- More stable decisions for borderline anomaly scores  
- Biologically inspired and potentially more energy-efficient

These properties make SNNs well suited for industrial quality inspection, where decision reliability is critical.  

---

## 🧩 Role of the SNN in the System

In the proposed pipeline, the SNN is used as the final decision layer on top of a deep visual anomaly detector:

1. The visual inspection backbone produces an anomaly confidence score based on feature similarity between test images and learned normal patterns.  
2. This scalar anomaly score is fed into the SNN as input current over time.  
3. The SNN integrates evidence in its membrane potential and fires a spike only when the accumulated evidence exceeds a threshold.  
4. A spike indicates a **DEFECTIVE** decision, while absence of a spike corresponds to **GOOD** or optionally **UNCERTAIN**.

By using temporal integration instead of a single fixed cutoff, the SNN greatly reduces false alarms caused by noise or minor variations.  

---

## 🗂 Dataset

**MVTec Industrial Defect Detection Dataset**

- Real industrial products from multiple categories  
- Contains both defective and normal samples  
- Includes different defect types such as scratches, contamination, missing parts, and structural anomalies  
- Widely used benchmark for research in industrial anomaly detection  

The model primarily learns the distribution of normal samples and detects deviations from this distribution as potential defects.  

---

## ⚙️ System Workflow

1. **Image Preprocessing**  
   - Resize and normalize input images to the required resolution  
   - Apply dataset-specific transformations for stable inference  

2. **Deep Feature Extraction**  
   - Use a CLIP-based or similar visual backbone to encode the image into feature representations  

3. **Local Anomaly Heatmap Generation**  
   - Compute similarity between image patches and learned prompts or prototypes  
   - Aggregate patch-wise anomaly scores into a spatial heatmap highlighting suspicious regions  

4. **Anomaly Score Computation**  
   - Combine global similarity scores and heatmap statistics into a single anomaly confidence value  

5. **SNN-Based Decision Making (Final Stage)**  
   - Feed the anomaly confidence into the SNN decision layer  
   - Integrate evidence over time and fire a spike when the membrane potential crosses the threshold  
   - Output a discrete decision: **GOOD** / **DEFECTIVE** (and optionally **UNCERTAIN**)  

6. **Defect Visualization**  
   - Overlay the anomaly heatmap on the original image to visually highlight defect locations  
   - Display the numerical anomaly score and SNN-based decision on the web UI  

---

## 🚀 How to Run the Project

### Prerequisites

- Python 3.8 or higher  
- Virtual environment (recommended)  
- GPU with CUDA support (optional but helpful)  
- Required libraries installed from `requirements.txt`  

### Setup

### Run the Web Interface
- python newui.py


After launching, open the printed local URL in your browser (for example `http://127.0.0.1:7860`).  

You can then:

- Upload industrial product images  
- View generated anomaly heatmaps  
- See the SNN-based decision (**GOOD / DEFECTIVE**)  
- Inspect the anomaly confidence score used for decision making  

---

## ⭐ Advantages of This Approach

- Bio-inspired decision layer using Spiking Neural Networks  
- Reduced false positives compared to static thresholding  
- Stable and consistent defect decisions  
- Suitable for real-time industrial inspection pipelines  
- Strong academic and research relevance in explainable anomaly detection  

---

## 🏭 Potential Applications

- Manufacturing quality inspection  
- Smart factory automation  
- Visual defect detection systems  
- Industrial AI-based monitoring and predictive maintenance  

---

## 👩‍🎓 Author

**Name:** Akshaya J  
**Department:** Computer Science and Engineering  
**Project Type:** Final Year Project  
