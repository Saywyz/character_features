# Character Features & Fusion Project

This repository is part of a Generative AI project focused on fusing character features. It contains a custom dataset derived from **Genshin Impact** character icons, along with the implementation of **SAM (Segment Anything Model)** running locally to generate segmentation masks for these characters.

## Project Overview

The initial goal of this project was to build a pipeline that could:
1.  **Automate Mask Creation:** Run a local model to automatically generate segmentation masks for every character icon.
2.  **Feature Fusion:** Use these masks to isolate specific features (hair, face, accessories, etc.) and fuse them with other characters using a secondary model.

This repository serves to share the dataset creation part of that work. If you are interested in the dataset or the segmentation approach, feel free to download and use it.

## Dataset

The dataset consists of:
-   **Original Images:** Genshin Impact character icons.
-   **Generated Masks:** Segmentation masks created using SAM 2, isolating different parts of the character icons based on box prompts.

## Notebook Explanation: `sam_2.ipynb`

The Jupyter Notebook `sam_2.ipynb` contains the code used to generate the masks. Here is a breakdown of its workflow:

1.  **Environment Setup:**
    -   Configures PyTorch to use the appropriate hardware accelerator (CUDA for NVIDIA GPUs, MPS for Mac, or CPU).
    -   Sets up precision settings (bfloat16/tfloat32) for efficiency.

2.  **Helper Functions:**
    -   Defines visualization utilities like `show_mask`, `show_points`, and `show_box` to display the segmentation results and bounding boxes on the images.

3.  **Model Initialization:**
    -   Loads the **SAM 2** model (`sam2.1_hiera_large.pt`) using the provided configuration.
    -   Initializes the `SAM2ImagePredictor`.

4.  **Single Image Testing:**
    -   Loads a sample image (e.g., `Aloy_Icon.png`).
    -   Defines specific **Input Boxes** (bounding boxes) to guide the SAM model towards specific features of the icon.
    -   Runs the predictor to generate masks and visualizes the output.

5.  **Batch Processing:**
    -   Iterates through the dataset folders (e.g., `genshin_dataset/png` or `cropped_png`).
    -   Applies the defined bounding box prompts to every image.
    -   Generates a combined mask where different features are color-coded.
    -   Saves the resulting masks to an `output_masks` directory.

## Usage

Feel free to explore the notebook to understand how SAM 2 can be used for local batch processing of images. You are welcome to download the dataset for your own experiments in computer vision or generative AI.
