"""Generate the companion three-page report from the four models' saved results."""

import json
from pathlib import Path
from xml.sax.saxutils import escape
from matplotlib import get_data_path
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from .data import ROOT, RESULTS, CLASSES
from .report import NAMES, comparison_text


def render():
    path = ROOT / "report" / "Tang_Chengfeng_FinalProject.pdf"
    path.parent.mkdir(exist_ok=True)
    # STIX uses a Times-style design. Embed it so PDF viewers agree on spacing.
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    roman, bold_face = "SceneRoman", "SceneRomanBold"
    pdfmetrics.registerFont(TTFont(roman, str(fonts / "STIXGeneral.ttf")))
    pdfmetrics.registerFont(TTFont(bold_face, str(fonts / "STIXGeneralBol.ttf")))
    c = canvas.Canvas(str(path), pagesize=letter, initialFontName=roman)
    c.setTitle("DSCI 552 Final Project: Transfer Learning for Scene Classification")
    c.setAuthor("Chengfeng Tang")
    left, right = 50, 562
    W = right - left
    inks = "#202020"
    muted = "#555555"
    y = 0

    def start(pg):
        nonlocal y
        c.setFillColor(colors.HexColor(muted))
        c.setFont(roman, 10)
        c.drawString(left, 754, "DSCI 552  |  Final Project")
        c.drawRightString(right, 754, "Chengfeng Tang")
        c.setStrokeColor(colors.HexColor("#777777"))
        c.line(left, 746, right, 746)
        c.drawCentredString(306, 31, str(pg))
        y = 720

    def line(s, size=10.8, leading=14.2, space=7, bold=False):
        nonlocal y
        st = ParagraphStyle(
            "item",
            fontName=bold_face if bold else roman,
            fontSize=size,
            leading=leading,
            textColor=colors.HexColor(inks),
        )
        a = Paragraph(escape(s), st)
        _, h = a.wrap(W, 750)
        y -= h
        a.drawOn(c, left, y)
        y -= space

    def h(s):
        line(s, 13, 16, 5, True)

    def tbl(rows, widths, align="CENTER", group_rows=()):
        nonlocal y
        a = Table(rows, colWidths=widths, hAlign="LEFT")
        styles = [
            ("FONTNAME", (0, 0), (-1, -1), roman),
            ("FONTNAME", (0, 0), (-1, 0), bold_face),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor(inks)),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8edf0")),
            ("ALIGN", (0, 0), (-1, -1), align),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#90989b")),
            ("TOPPADDING", (0, 0), (-1, -1), 3.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ]
        for j in group_rows:
            styles.append(
                ("LINEABOVE", (0, j), (-1, j), 0.9, colors.HexColor("#616a6f"))
            )
        a.setStyle(TableStyle(styles))
        w, hh = a.wrap(W, 700)
        y -= hh
        a.drawOn(c, left + (W - w) / 2, y)
        y -= 9

    def picture(fn, w, maxh=None):
        nonlocal y
        im = ImageReader(str(RESULTS / "figures" / fn))
        iw, ih = im.getSize()
        hh = w * ih / iw
        if maxh and hh > maxh:
            w *= maxh / hh
            hh = maxh
        y -= hh
        c.drawImage(im, left + (W - w) / 2, y, w, hh, mask="auto")
        y -= 6

    def end():
        if y < 40:
            raise ValueError(f"Report content overflows (y={y})")
        c.showPage()

    d = pd.read_csv(RESULTS / "manifest.csv").fillna("")
    metrics = pd.read_csv(RESULTS / "metrics.csv")
    summary = json.loads((RESULTS / "comparison.json").read_text())
    fit = {n: json.loads((RESULTS / n / "fit.json").read_text()) for n in NAMES}
    start(1)
    line("Transfer Learning for Scene Classification", 21, 24, 7, True)
    line("Chengfeng Tang  |  GitHub: tcf2021", 11, 14, 19)
    h("1(a). Seven-scene classification")
    line(
        "Each photograph receives one of seven labels: buildings, desert, forest, glacier, mountain, sea, or street. The predicted class is the largest of the seven softmax probabilities."
    )
    h("1(b)(i). Training, validation and test sets")
    line(
        "I kept the official 3,400-image test set intact. Of 16,034 files in the training folders, I removed 32 copies of official test images, 20 training files with conflicting labels, and 62 redundant training copies. I matched exact file bytes by SHA-256. No test labels were used for this check. I drew a random 20% of each remaining class for validation (nearest whole image, seed 552)."
    )
    counts = pd.crosstab(d.label, d.split).reindex(CLASSES)
    actual = d[d.source == "seg_train"].groupby("label").size()
    rows = [["Scene", "Course train", "Removed", "Fit", "Validation", "Test"]]
    for k, g in counts.iterrows():
        rows.append(
            [
                k.capitalize(),
                f"{actual[k]:,}",
                f"{g.excluded:,}",
                f"{g.train:,}",
                f"{g.validation:,}",
                f"{g.test:,}",
            ]
        )
    rows.append(["Total", "16,034", "114", "12,736", "3,184", "3,400"])
    tbl(rows, [99, 87, 77, 75, 90, 84], group_rows=[8])
    h("1(b)(ii). Image size and labels")
    line(
        "I converted all inputs to RGB, resized them to 224 × 224 with bilinear interpolation, and used one-hot labels during training. Every model saw the same images and split. The examples below are from the fitting set, one per class."
    )
    picture("training_examples.png", W)
    end()
    start(2)
    h("1(c)(i). Frozen ImageNet feature extractors")
    line(
        "I removed the original classifier from each model. The feature lengths were 2,048 for ResNet50 and ResNet101, 1,280 for EfficientNetB0 and 4,096 for VGG16. VGG16 retains its pretrained fc2 layer; the other extractors use global average pooling. I used ResNet101 with the instructor’s approval. The backbones ran in inference mode with their original ImageNet preprocessing and no weight updates."
    )
    h("1(c)(ii). Training augmentation")
    line(
        "Each training photograph contributed one clean and one fixed, randomly augmented view. The transformations were a crop (86–99% per side), horizontal flip (probability 0.5), zoom (0.90–1.15), rotation (±12°), translation (±7% per axis), and contrast scaling (0.8–1.2). Validation and test images were never augmented."
    )
    h("1(c)(iii). Classifier")
    line(
        "I batch-normalized the feature vectors without a learned offset or scale, applied 20% dropout, and fitted one seven-output dense layer with a ReLU activation followed by softmax. Adam used a learning rate of 0.001 and batches of 128. The objective was categorical cross-entropy plus an L2 penalty of 0.0001 on the dense kernel."
    )
    h("1(c)(iv). Training and validation error")
    line(
        "I measured clean training and validation error after each epoch. I ran at least 50 epochs, then stopped after ten epochs without improvement, with an upper limit of 80. The markers show the first epoch with the fewest validation mistakes; I restored that checkpoint for evaluation.",
        space=4,
    )
    picture("error_curves.png", W, maxh=244)
    rows = [["Model", "Epochs run", "Epoch kept", "Validation mistakes"]] + [
        [m, fit[m]["epochs"], fit[m]["selected_epoch"], fit[m]["validation_misses"]]
        for m in NAMES
    ]
    tbl(rows, [130, 102, 102, 138])
    end()
    start(3)
    h("1(c)(v). Training, validation and test results")
    line(
        "Precision, recall and F1 are macro averages over the seven classes. AUC is macro one-vs-rest ROC AUC from the softmax probabilities. Scores are evaluated on clean images using each model’s validation-selected checkpoint."
    )
    rows = [["Split", "Model", "Accuracy", "Precision", "Recall", "F1", "AUC"]]
    for split in ["train", "validation", "test"]:
        for i, m in enumerate(NAMES):
            x = metrics[(metrics.model == m) & (metrics.split == split)].iloc[0]
            rows.append(
                [split.capitalize() if i == 0 else "", m]
                + [
                    f"{x[k]:.4f}"
                    for k in ["accuracy", "precision", "recall", "f1", "auc_ovr"]
                ]
            )
    tbl(rows, [68, 96, 69, 70, 61, 65, 64], group_rows=[5, 9])
    line(comparison_text(summary))
    line(
        "The intervals use 5,000 paired bootstrap resamples, stratified by true scene and adjusted for six comparisons. They describe test-sample uncertainty for these fitted models, not the variation from retraining on different splits.",
        10.2,
        13,
        12,
    )
    h("References")
    line(
        "DSCI 552 Final Project and course image folders; instructor clarification on ResNet101. Keras Applications and Transfer Learning Guide (keras.io). Scikit-learn multiclass ROC AUC documentation (scikit-learn.org).",
        10.2,
        13,
    )
    end()
    c.save()
    return path


if __name__ == "__main__":
    print(render())
