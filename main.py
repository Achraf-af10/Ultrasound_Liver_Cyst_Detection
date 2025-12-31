import os
import cv2
import csv
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# PARAMÈTRES
# ==============================
INPUT_FOLDER = "data/"
OUTPUT_IMAGE_FOLDER = "results/images/final_detection/"
OUTPUT_CSV = "results/metrics/features.csv"

MIN_AREA = 50

os.makedirs(OUTPUT_IMAGE_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

# ==============================
# FENÊTRE 1 : PIPELINE (6 IMAGES)
# ==============================
def show_pipeline(images_dict, title):
    """Affiche 6 images essentielles du pipeline sans couper le texte"""

    keys = list(images_dict.keys())[:6]

    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 11),          
        constrained_layout=True   
    )

    axes = axes.flatten()

    for ax, key in zip(axes, keys):
        img = images_dict[key]

        if len(img.shape) == 2:
            ax.imshow(img, cmap="gray")
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        ax.set_title(
            key,
            fontsize=14,
            pad=12               
        )
        ax.axis("off")

    fig.suptitle(
        title,
        fontsize=20,
        fontweight="bold"
    )

    plt.show()


# ==============================
# HISTOGRAMME
# ==============================
def plot_histogram(gray, name):
    plt.figure(figsize=(8, 5))
    plt.hist(gray.ravel(), bins=256, range=(0, 255),
             color="gray", edgecolor="black")
    plt.title(f"Histogramme – {name}", fontsize=14)
    plt.xlabel("Intensité")
    plt.ylabel("Nombre de pixels")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ==============================
# FENÊTRE 2 : COMPARAISON FILTRES
# ==============================
def show_comparison_filters(gray):
    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    hist_eq = cv2.equalizeHist(gray)

    gaussian = cv2.GaussianBlur(clahe, (5, 5), 1.0)
    median = cv2.medianBlur(clahe, 5)

    _, otsu = cv2.threshold(
        gaussian, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    _, simple = cv2.threshold(
        gaussian, 127, 255, cv2.THRESH_BINARY_INV
    )

    images = [
        ("Originale", gray),
        ("CLAHE", clahe),
        ("Histogramme égalisé", hist_eq),
        ("Gaussian Blur", gaussian),
        ("Median Blur", median),
        ("Seuillage Otsu", otsu),
        ("Seuillage fixe", simple),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(22, 10))
    axes = axes.flatten()

    for ax, (title, img) in zip(axes, images):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=11, pad=6)
        ax.axis("off")

    for ax in axes[len(images):]:
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    fig.suptitle(
        "Comparaison des filtres et méthodes de seuillage",
        fontsize=18,
        fontweight="bold",
        y=0.96
    )
    plt.show()

# ==============================
# TRAITEMENT IMAGE
# ==============================
def process_image(path, writer, display=False):
    name = os.path.basename(path)

    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if display:
        plot_histogram(gray, name)

    clahe = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    blur = cv2.GaussianBlur(clahe, (5, 5), 1.0)

    _, otsu = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel, 1)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, 1)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(clean)

    mask = np.zeros_like(clean)
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= MIN_AREA:
            mask[labels == i] = 255

            perimeter = cv2.arcLength(
                np.array(np.where(labels == i)).T, True
            )
            circularity = (4 * np.pi * area) / (perimeter**2) if perimeter else 0

            writer.writerow({
                "image": name,
                "Contour_ID": i,
                "Area": area,
                "Perimeter": perimeter,
                "Circularity": circularity
            })

    result = img.copy()
    result[mask == 255] = (0, 0, 255)

    if display:
        show_pipeline({
            "Originale": gray,
            "CLAHE": clahe,
            "Gaussian Blur": blur,
            "Otsu": otsu,
            "Masque final": mask,
            "Détection": result
        }, f"Pipeline – {name}")

        show_comparison_filters(gray)

    cv2.imwrite(
        os.path.join(
            OUTPUT_IMAGE_FOLDER,
            name.replace(".png", "_detected.png")
        ),
        result
    )

# ==============================
# MAIN
# ==============================
def main():
    print("Lancement du pipeline")

    images = sorted([
        f for f in os.listdir(INPUT_FOLDER)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image", "Contour_ID",
                "Area", "Perimeter", "Circularity"
            ]
        )
        writer.writeheader()

        for i, img_name in enumerate(images):
            process_image(
                os.path.join(INPUT_FOLDER, img_name),
                writer,
                display=(i == 0)
            )

    print("Traitement terminé")

if __name__ == "__main__":
    main()
