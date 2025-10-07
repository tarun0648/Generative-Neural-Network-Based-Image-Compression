# Generative Neural Network Based Image Compression

This project explores an extreme image compression scheme using Generative Adversarial Networks (GANs). The goal is to achieve significantly higher compression rates than standard lossy techniques like JPEG, while maintaining high perceptual quality in the reconstructed images, evaluated using metrics like SSIM and PSNR.

## 📜 Table of Contents
- [About The Project](#-about-the-project)
- [Methodology](#-methodology)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Results](#-results)
- [Contributors](#-contributors)

---

## 📖 About The Project

Traditional lossy compression algorithms like JPEG are not data-specific and may not achieve the best possible compression rates for datasets where images are semantically related. This project implements a deep neural network-based compression architecture that leverages a pre-trained GAN to compress images.

The core idea is to find a low-dimensional latent vector that, when fed into the GAN's generator, produces an image that is perceptually very similar to the original image. This latent vector becomes the compressed representation of the image, offering a very high compression ratio.

### Key Features
* **GAN-Based Compression**: Compresses images by optimizing a latent vector for a pre-trained PGAN model.
* **High Compression Ratio**: Achieves significantly higher compression ratios compared to standard methods.
* **Perceptual Quality**: Uses the Structural Similarity Index (SSIM) as the loss function during optimization to ensure the reconstructed image is visually similar to the original.
* **Comparative Analysis**: Automatically runs and compares the GAN-based compression against JPEG and K-Means clustering methods.
* **Quantitative Metrics**: Generates a CSV file with key performance metrics, including **BPP** (Bits Per Pixel), **CR** (Compression Ratio), **PSNR**, **MSE**, and **SSIM**.

---

## 🔬 Methodology

The project's methodology avoids the traditional encoder-decoder structure. Instead, it uses a "GAN Reversal" approach:

1.  **Load a Pre-trained GAN**: A pre-trained PGAN generator, trained on the CelebA-HQ dataset, is loaded. Its weights are frozen, as we are not training the network itself.
2.  **Initialize a Latent Vector**: A random latent vector is created and designated as a trainable parameter.
3.  **Iterative Optimization**: The latent vector is iteratively adjusted using gradient descent (`torch.optim.SGD`). In each step:
    * An image is generated from the current latent vector.
    * The difference between the generated image and the original image is calculated using an SSIM loss function (`1 - SSIM`).
    * The loss is backpropagated to update the latent vector.
4.  **Compressed Representation**: After a set number of iterations, the final optimized latent vector serves as the compressed file. The generator can then reconstruct the image from this vector.

This process is visualized in the compression step diagram from the project report.

---

## 🚀 Getting Started

Follow these instructions to set up and run the project locally.

### Prerequisites

You will need Python 3.x and `pip` installed. The project relies on several Python libraries.

### Installation

1.  **Clone the repository:**
    ```sh
    git clone [https://github.com/your-username/Generative-Neural-Network-Based-Image-Compression.git](https://github.com/your-username/Generative-Neural-Network-Based-Image-Compression.git)
    cd Generative-Neural-Network-Based-Image-Compression
    ```

2.  **Create a `requirements.txt` file** with the following content:
    ```txt
    torch
    torchvision
    scikit-image
    scikit-learn
    numpy
    Pillow
    inquirer
    matplotlib
    opencv-python
    pytorch-ssim
    ```

3.  **Install the dependencies:**
    ```sh
    pip install -r requirements.txt
    ```

---

## ▶️ Usage

To run the compression and analysis on an image, execute the `main.py` script from the terminal.

1.  Place the image you want to compress in the root directory of the project (e.g., `download.jpeg`).

2.  Run the main script:
    ```sh
    python main.py
    ```

3.  The script will prompt you to enter the name of the image file. Type the filename and press Enter:
    ```
    ? Enter the image file name:  download.jpeg
    ```

4.  The script will then perform the following steps:
    * Create a timestamped output directory (e.g., `../57/2025-10-06 08:38:05.123456/`).
    * Load the pre-trained GAN model.
    * Run the GAN compressor, which iteratively optimizes the latent vector. You will see the loss printed every 20 iterations.
    * Perform JPEG and K-Means compression for comparison.
    * Save all results, including the compressed images, the final latent vector (`SSIM.pt`), a loss graph, and an `analysis.csv` file with all performance metrics, inside the timestamped directory.

---

## 📁 Project Structure

Here is an overview of the key files in the project:

| File Name | Description |
| :--- | :--- |
| **`main.py`** | The main entry point to run the compression and analysis pipeline. |
| **`compressor.py`** | Contains the core logic for the GAN-based compression by optimizing the latent vector. |
| **`analysis.py`** | Compares the GAN method against JPEG and K-Means and generates the final metrics report. |
| **`error_functions.py`** | Defines functions to calculate evaluation metrics (SSIM, PSNR, MSE, BPP, CR). |
| **`k_means_compression.py`** | Implements image compression using the K-Means clustering algorithm. |
| **`ssim.py`** | A PyTorch implementation of the SSIM metric, used as the loss function. |
| **`utils.py`** | Contains helper functions, primarily for saving image tensors. |
| **`report.pdf`** | The detailed project report explaining the motivation, methodology, and results. |

---

## 📊 Results

The results demonstrate that the GAN-based approach achieves a significantly higher compression ratio (lower BPP) while maintaining a better perceptual quality (higher SSIM) compared to extreme JPEG compression (e.g., JPEG 1%) and K-Means.


