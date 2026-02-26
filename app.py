from flask import Flask, render_template, request
import os
from visual_model import visual_score
from text_model import text_score
from fusion_model import fuse_scores
from werkzeug.utils import secure_filename

app = Flask(__name__)
UPLOAD = "static/uploads"
os.makedirs(UPLOAD, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]
        filename = secure_filename(file.filename)
        path = os.path.join(UPLOAD, filename)
        file.save(path)

        # Get values from your models
        vp, vl = visual_score(path)
        tp, tl = text_score(path)
        
        # Determine verdict and probabilities
        result, p_prob, l_prob, final_conf = fuse_scores(vp, vl, tp, tl)

        # Show the winning probability for each category in UI
        if result == "Phishing":
            v_display = (vp / (vp + vl)) * 100
            t_display = (tp / (tp + tl)) * 100
        else:
            v_display = (vl / (vp + vl)) * 100
            t_display = (tl / (tp + tl)) * 100

        return render_template(
            "index.html",
            result=result,
            visual_score=round(v_display, 1),
            ocr_score=round(t_display, 1),
            confidence=round(final_conf * 100, 1),
            image_url=path
        )

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)