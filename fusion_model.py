import numpy as np

def fuse_scores(vp, vl, tp, tl):
    # Averages from the two models
    p_final = (vp + tp) / 2
    l_final = (vl + tl) / 2
    
    # Competition logic (Softmax)
    # We use e^x to make the winner clear
    exp_p = np.exp(p_final * 5)
    exp_l = np.exp(l_final * 5)
    
    p_prob = exp_p / (exp_p + exp_l)
    l_prob = exp_l / (exp_p + exp_l)
    
    if p_prob > l_prob:
        return "Phishing", p_prob, l_prob, p_prob
    else:
        return "Legitimate", p_prob, l_prob, l_prob