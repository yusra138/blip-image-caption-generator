# ============================================================
# Image Caption Generator - GUI
# ============================================================
# Requirements:
#   pip install gradio transformers torch pillow
# ============================================================

import torch
import gradio as gr
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

# ---- PATHS (update these) ----------------------------------
MODEL_DIR        = r"G:\Projects\dl-proj\fine_tuned_blip\merged_model"
PROCESSOR_SOURCE = "Salesforce/blip-image-captioning-base"
# ------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---- Load model and processor ------------------------------
print("Loading processor...")
processor = BlipProcessor.from_pretrained(PROCESSOR_SOURCE)

print("Loading model...")
model = BlipForConditionalGeneration.from_pretrained(
    MODEL_DIR,
    torch_dtype = torch.float32
)
model = model.to(DEVICE)
model.eval()
print(f"Model ready on {DEVICE}.")


# ---- Caption generation with beam scores -------------------
def generate_captions(image: Image.Image):
    """
    Generate top 5 captions with confidence scores.

    Uses beam search with num_beams=5 and returns the score
    for each beam as a pseudo-confidence percentage.
    """
    if image is None:
        return []

    inputs = processor(
        images         = image.convert("RGB"),
        return_tensors = "pt"
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            num_beams          = 5,
            num_return_sequences = 5,
            max_new_tokens     = 50,
            early_stopping     = True,
            output_scores      = True,
            return_dict_in_generate = True
        )

    sequences = outputs.sequences          # (5, seq_len)
    seq_scores = outputs.sequences_scores  # (5,) log probs

    # Convert log probs to positive confidence percentages.
    # Softmax over the 5 beam scores gives relative confidence.
    probs = torch.softmax(seq_scores, dim=0).tolist()

    captions = processor.batch_decode(
        sequences,
        skip_special_tokens = True
    )

    # Build result list sorted by confidence descending
    results = sorted(
        zip(captions, probs),
        key    = lambda x: x[1],
        reverse = True
    )

    return results


# ---- Gradio predict function -------------------------------
def predict(image):
    if image is None:
        return "Please upload an image.", ""

    results = generate_captions(image)

    if not results:
        return "Could not generate captions.", ""

    # Build styled HTML output
    html = """
    <div style='font-family: sans-serif; padding: 8px;'>
        <h3 style='margin-bottom: 16px; color: #1f2937;'>
            Top 5 Generated Captions
        </h3>
    """

    colors = ["#2563eb", "#7c3aed", "#059669", "#d97706", "#dc2626"]
    medals = ["1st", "2nd", "3rd", "4th", "5th"]

    for i, (caption, conf) in enumerate(results):
        pct      = round(conf * 100, 2)
        color    = colors[i]
        bar_width = max(pct, 3)

        html += f"""
        <div style='
            margin-bottom: 18px;
            background: #f9fafb;
            border-radius: 10px;
            padding: 14px 18px;
            border-left: 5px solid {color};
            box-shadow: 0 1px 3px rgba(0,0,0,0.07);
        '>
            <div style='
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 8px;
            '>
                <span style='
                    font-size: 13px;
                    font-weight: 700;
                    color: {color};
                    text-transform: uppercase;
                    letter-spacing: 0.05em;
                '>{medals[i]}</span>
                <span style='
                    font-size: 13px;
                    font-weight: 600;
                    color: #374151;
                '>{pct}% confidence</span>
            </div>

            <p style='
                margin: 0 0 10px 0;
                font-size: 15px;
                color: #111827;
                line-height: 1.5;
            '>{caption}</p>

            <div style='
                background: #e5e7eb;
                border-radius: 999px;
                height: 8px;
                width: 100%;
            '>
                <div style='
                    background: {color};
                    width: {bar_width}%;
                    height: 8px;
                    border-radius: 999px;
                    transition: width 0.4s ease;
                '></div>
            </div>
        </div>
        """

    html += "</div>"

    # Best caption as plain text for the top label
    best_caption = results[0][0]
    return best_caption, html


# ---- Gradio UI ---------------------------------------------
css = """
#title {
    text-align: center;
    font-size: 28px;
    font-weight: 700;
    color: #1f2937;
    margin-bottom: 4px;
}
#subtitle {
    text-align: center;
    font-size: 15px;
    color: #6b7280;
    margin-bottom: 20px;
}
#upload-box {
    border-radius: 14px;
}
#best-caption {
    font-size: 16px;
    font-weight: 600;
    color: #1f2937;
    background: #eff6ff;
    border-radius: 8px;
    padding: 10px 14px;
    border: 1px solid #bfdbfe;
}
footer { display: none !important; }
"""

with gr.Blocks(css=css, theme=gr.themes.Soft()) as demo:

    gr.HTML("<div id='title'>Image Caption Generator</div>")
    gr.HTML("<div id='subtitle'>Upload an image to generate the top 5 captions with confidence scores</div>")

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                type            = "pil",
                label           = "Upload Image",
                elem_id         = "upload-box",
                height          = 380
            )
            predict_btn = gr.Button(
                "Generate Captions",
                variant = "primary",
                size    = "lg"
            )

            gr.Examples(
                examples   = [],
                inputs     = image_input,
                label      = "Example Images"
            )

        with gr.Column(scale=1):
            best_caption_box = gr.Textbox(
                label       = "Best Caption",
                interactive = False,
                elem_id     = "best-caption",
                lines       = 2
            )
            captions_html = gr.HTML(
                label = "All Captions"
            )

    # Loading state
    predict_btn.click(
        fn      = predict,
        inputs  = [image_input],
        outputs = [best_caption_box, captions_html],
    )

    # Also predict when image is uploaded directly
    image_input.change(
        fn      = predict,
        inputs  = [image_input],
        outputs = [best_caption_box, captions_html],
    )

    gr.HTML("""
    <div style='
        text-align: center;
        margin-top: 24px;
        font-size: 13px;
        color: #9ca3af;
    '>
        Fine-tuned BLIP on Flickr30k &nbsp;|&nbsp;
        Beam Search (5 beams) &nbsp;|&nbsp;
        Running on CPU
    </div>
    """)


if __name__ == "__main__":
    demo.launch(
        share        = False,
        inbrowser    = True,
        server_port  = 7860
    )