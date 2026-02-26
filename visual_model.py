import cv2, numpy as np

# Load references
phish_ref = np.load("trained/phishing_visual.npy")
legit_ref = np.load("trained/legitimate_visual.npy")

def visual_score(img_path):
    img = cv2.imread(img_path, 0)
    if img is None: return 0.0, 0.0
    
    # 1. Feature Extraction (Matches your training)
    edges = cv2.Canny(img, 50, 150)
    density = np.sum(edges > 0) / edges.size
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 2. Vectorization (Density * 10 and Log of Contours)
    feat = np.array([density * 10, np.log1p(len(contours))])
    
    # 3. Calculate Distance to all reference points
    p_dist = np.min(np.linalg.norm(phish_ref - feat, axis=1))
    l_dist = np.min(np.linalg.norm(legit_ref - feat, axis=1))
    
    # 4. Convert Distance to Score (Inverse Relationship)
    # Higher score = Closer match
    p_score = 1.0 / (1.0 + p_dist)
    l_score = 1.0 / (1.0 + l_dist)
    
    return p_score, l_score