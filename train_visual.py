import cv2, os, numpy as np

def extract_visual_features(img_path):
    img = cv2.imread(img_path, 0)
    if img is None: return [0, 0]
    
    # 1. Edge Detection
    edges = cv2.Canny(img, 50, 150)
    
    # 2. Feature 1: Edge Density (0.0 to 1.0)
    edge_density = np.sum(edges > 0) / edges.size
    
    # 3. Feature 2: Log-Scaled Contours
    # We use log1p (log(1+x)) to keep the values small and comparable to density
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    log_contours = np.log1p(len(contours)) 
    
    # We multiply density by 10 to give it more 'weight' against the log_contours
    return [edge_density * 10, log_contours]

os.makedirs("trained", exist_ok=True)

for label in ["phishing", "legitimate"]:
    features = []
    folder = f"dataset/{label}"
    if not os.path.exists(folder):
        print(f"⚠️ Folder {folder} not found. Skipping...")
        continue
        
    for f in os.listdir(folder):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            feat = extract_visual_features(os.path.join(folder, f))
            features.append(feat)
            
    if features:
        np.save(f"trained/{label}_visual.npy", np.array(features))
        print(f"✅ Saved {len(features)} samples for {label}")

print("🚀 Visual model re-trained with normalized scaling!")