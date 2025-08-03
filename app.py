# =============================================================================
# ## A Visually Pleasing Desktop App using Tkinter
# =============================================================================

import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import torch

# --- Configuration ---
MODEL_PATH = 'runs/detect/finetune_with_ssl/weights/best.pt'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_DISPLAY_SIZE = (800, 600)  # Max width, height for the displayed image

# --- UI Styling Configuration ---
style_config = {
    "bg_color": "#2E2E2E",
    "fg_color": "#EAEAEA",
    "btn_color": "#007ACC",
    "btn_fg_color": "#FFFFFF",
    "frame_color": "#3C3C3C",
    "font_normal": ("Segoe UI", 10),
    "font_bold": ("Segoe UI", 12, "bold"),
    "font_title": ("Segoe UI", 18, "bold")
}

# --- Load the Model (once, at the start) ---
print("Loading YOLOv8 model...")
try:
    model = YOLO(MODEL_PATH)
    model.to(DEVICE)
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"🚨 Error loading model: {e}")
    model = None

# --- Helper Function to Resize Image ---
def resize_image(image, max_size):
    """Resizes a PIL image to fit within a max size, preserving aspect ratio."""
    ratio = min(max_size[0] / image.width, max_size[1] / image.height)
    new_size = (int(image.width * ratio), int(image.height * ratio))
    return image.resize(new_size, Image.Resampling.LANCZOS)

# --- Main Application Logic ---
def select_image_and_detect():
    if model is None:
        status_var.set("Error: Model is not loaded.")
        return

    file_path = filedialog.askopenfilename(
        title="Select an Image File",
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")]
    )
    if not file_path:
        return

    status_var.set(f"Processing '{file_path.split('/')[-1]}'...")
    root.update_idletasks() # Force UI update

    input_image = cv2.imread(file_path)
    output_image = input_image.copy()

    results = model(input_image, verbose=False)

    for result in results:
        names = result.names
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = names[cls_id]

            red_val = int(255 * (1 - conf))
            green_val = int(255 * conf)
            color = (0, green_val, red_val)

            cv2.rectangle(output_image, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {conf:.2f}"
            cv2.putText(output_image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    
    image_rgb = cv2.cvtColor(output_image, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(image_rgb)
    
    # Resize the image before displaying
    pil_image_resized = resize_image(pil_image, MAX_DISPLAY_SIZE)
    
    tk_image = ImageTk.PhotoImage(pil_image_resized)
    
    image_label.config(image=tk_image, text="") # Remove placeholder text
    image_label.image = tk_image
    status_var.set("Detection complete. Ready for next image.")

# --- Create the GUI ---
root = tk.Tk()
root.title("🛰️ Safe-Sight Detector")
root.geometry("850x750") # Set a default window size
root.configure(bg=style_config["bg_color"])

# --- Main Frame ---
main_frame = tk.Frame(root, bg=style_config["bg_color"])
main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)

# --- Title Label ---
title_label = tk.Label(main_frame, text="Space Station Object Detector", font=style_config["font_title"], bg=style_config["bg_color"], fg=style_config["fg_color"])
title_label.pack(pady=(0, 20))

# --- Controls Frame ---
controls_frame = tk.Frame(main_frame, bg=style_config["bg_color"])
controls_frame.pack(fill=tk.X, pady=(0, 10))

select_button = tk.Button(controls_frame, text="Select Image and Detect", command=select_image_and_detect, font=style_config["font_bold"], bg=style_config["btn_color"], fg=style_config["btn_fg_color"], relief=tk.FLAT, padx=15, pady=8)
select_button.pack()

# --- Image Display Frame ---
image_frame = tk.Frame(main_frame, bg=style_config["frame_color"], relief=tk.SUNKEN, borderwidth=2)
image_frame.pack(fill=tk.BOTH, expand=True)

image_label = tk.Label(image_frame, text="Your processed image will appear here", font=("Segoe UI", 14, "italic"), bg=style_config["frame_color"], fg="#B0B0B0")
image_label.pack(padx=10, pady=10, expand=True)

# --- Status Bar ---
status_var = tk.StringVar()
status_var.set("Model loaded successfully. Please select an image.")
status_bar = tk.Label(root, textvariable=status_var, relief=tk.SUNKEN, anchor=tk.W, font=("Segoe UI", 9), bg="#2E2E2E", fg="#FFFFFF", padx=10)
status_bar.pack(side=tk.BOTTOM, fill=tk.X)

# --- Run the application ---
print("Launching enhanced Tkinter app...")
root.mainloop()