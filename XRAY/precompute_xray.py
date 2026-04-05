import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt

# --- DEFINE PATHS ---
# !!! UPDATE THIS PATH TO YOUR X-RAY FILE !!!
xray_path = "xray_scan.png"
output_image_path = "xray_heatmap_demo.png"

# --- MODEL LOADING AND SETUP ---
# [cite_start]This is the same model setup from your original app.py [cite: 24]
weights = models.ResNet18_Weights.DEFAULT
model = models.resnet18(weights=weights)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 4)
model.eval()

# --- Grad-CAM Helper Functions (from your original code) ---
class GradCam:
    def __init__(self, model, target_layer_name):
        self.model = model
        self.target_layer_name = target_layer_name
        self.model.eval()
        self.activations = None
        self.gradients = None
        self.register_hooks()

    def register_hooks(self):
        for name, module in self.model.named_modules():
            if name == self.target_layer_name:
                module.register_forward_hook(self.save_activations)
                module.register_full_backward_hook(self.save_gradients)

    def save_activations(self, module, input, output):
        self.activations = output.detach()

    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate_heatmap(self, input_tensor, target_class_idx):
        self.model.zero_grad()
        output = self.model(input_tensor)
        one_hot_output = torch.zeros_like(output)
        one_hot_output[0, target_class_idx] = 1
        output.backward(gradient=one_hot_output, retain_graph=True)

        guided_gradients = self.gradients.cpu().numpy()[0]
        activations = self.activations.cpu().numpy()[0]
        
        weights = np.mean(guided_gradients, axis=(1, 2))
        heatmap = np.zeros(activations.shape[1:], dtype=np.float32)

        for i, w in enumerate(weights):
            heatmap += w * activations[i, :, :]

        heatmap = np.maximum(heatmap, 0)
        if np.max(heatmap) > 0:
            heatmap /= np.max(heatmap)
        return heatmap

def overlay_heatmap(image, heatmap):
    heatmap_resized = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    overlaid_image = cv2.addWeighted(image, 0.6, heatmap_colored, 0.4, 0)
    return overlaid_image

# --- MAIN SCRIPT EXECUTION ---
try:
    # [cite_start]Preprocess the image (same as your original app.py [cite: 29])
    image_pil = Image.open(xray_path).convert("RGB")
    original_image_np = np.array(image_pil)
    
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    input_tensor = preprocess(image_pil)
    input_batch = input_tensor.unsqueeze(0)

    # Get predictions to find the target class
    with torch.no_grad():
        output = model(input_batch)
    probabilities = torch.nn.functional.softmax(output[0], dim=0)
    predicted_class_idx = torch.argmax(probabilities).item()

    # Generate and overlay the heatmap
    target_layer_name = 'layer4'
    grad_cam = GradCam(model, target_layer_name)
    heatmap = grad_cam.generate_heatmap(input_batch, predicted_class_idx)
    
    overlaid_image = overlay_heatmap(original_image_np, heatmap)

    # Save the output image
    plt.imshow(cv2.cvtColor(overlaid_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.savefig(output_image_path, bbox_inches='tight', pad_inches=0)
    print(f"Heatmap demo image saved successfully at: {output_image_path}")

except Exception as e:
    print(f"An error occurred: {e}")