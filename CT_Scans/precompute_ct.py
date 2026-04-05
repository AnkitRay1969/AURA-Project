import numpy as np
import matplotlib.pyplot as plt

# --- 1. DEFINE PATHS ---
# !!! UPDATE THIS PATH TO YOUR .npy CT SCAN FILE !!!
ct_scan_path = "1.npy"
output_image_path = "ct_segmentation_demo.png"

# --- 2. LOAD THE PREPROCESSED .npy FILE ---
try:
    ct_data = np.load(ct_scan_path)
    print("CT scan loaded. Original shape:", ct_data.shape)

    if ct_data.ndim == 3:
        ct_slice = ct_data[:, :, ct_data.shape[2] // 2]
    else:
        ct_slice = ct_data
    
except Exception as e:
    print(f"Error loading the data: {e}")
    exit()

# --- 3. CREATE A MOCKED SEGMENTATION MASK ---
try:
    mocked_mask = np.zeros(ct_slice.shape, dtype=np.float32)

    # You can customize the shape and location here to match a feature in the CT scan
    center_x, center_y = 120, 160  # Example coordinates
    radius = 35
    for x in range(ct_slice.shape[0]):
        for y in range(ct_slice.shape[1]):
            if (x - center_x)**2 + (y - center_y)**2 < radius**2:
                mocked_mask[x, y] = 1

    print("Mocked segmentation mask created.")

except Exception as e:
    print(f"Error creating mocked mask: {e}")
    exit()

# --- 4. VISUALIZE AND SAVE THE OVERLAID RESULTS ---
try:
    fig, ax = plt.subplots(figsize=(6, 6))

    # Display the original CT scan in grayscale
    ax.imshow(ct_slice, cmap='gray')
    ax.set_title('Original CT Slice with Segmentation Mask')
    ax.axis('off')

    # Overlay the mocked mask in a colored, semi-transparent way
    # We use a colormap and set the alpha value to make it semi-transparent
    ax.imshow(mocked_mask, cmap='viridis', alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_image_path)
    print(f"Demo image saved successfully at: {output_image_path}")

except Exception as e:
    print(f"Error saving the output image: {e}")