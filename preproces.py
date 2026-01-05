import cv2
import numpy as np
import os
from rembg import remove

def clean_images(input_dir, output_dir, bg_color=(255,255,255)):
    """
    Remove background from every image in input_dir and save to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    for fn in os.listdir(input_dir):
        if not fn.lower().endswith((".png",".jpg",".jpeg")):
            continue
        in_path = os.path.join(input_dir, fn)
        out_path = os.path.join(output_dir, fn)
        # read and remove background
        img = cv2.imread(in_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        fg = remove(img_rgb)  # returns RGBA
        # composite onto solid bg_color
        alpha = fg[:, :, 3] / 255.0
        comp = np.zeros_like(fg[:, :, :3], dtype=np.uint8)
        for c in range(3):
            comp[:,:,c] = (alpha * fg[:,:,c] + (1-alpha)*bg_color[c]).astype(np.uint8)
        comp_bgr = cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)
        cv2.imwrite(out_path, comp_bgr)
        print(f"Cleaned {fn} {out_path}")


if __name__ == "__main__":
    import argparse, os, cv2, numpy as np
    parser = argparse.ArgumentParser(description="Preprocess images and smooth a COLMAP mesh")
    parser.add_argument("--input_images",      required=True, help="Folder of raw images")
    parser.add_argument("--cleaned_images",    required=True, help="Folder to write cleaned images")
    parser.add_argument("--bg_color",          default="255,255,255",
                        help="Background RGB for compositing (default white)")
    
    args = parser.parse_args()

    # parse bg_color
    bg = tuple(map(int, args.bg_color.split(",")))
    clean_images(args.input_images, args.cleaned_images, bg_color=bg)