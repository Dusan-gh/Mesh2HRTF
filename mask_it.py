import os
import cv2
import numpy as np

def mask_images(input_dir, mask_dir, bg_color=(255, 255, 255)):
    """
    Create binary masks for images in input_dir where pixels not equal to bg_color are marked as foreground.
    """
    for fn in os.listdir(input_dir):
        if not fn.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        img = cv2.imread(os.path.join(input_dir, fn))
        # mask where pixel != BG_COLOR
        mask = np.any(img != bg_color, axis=2).astype(np.uint8) * 255
        cv2.imwrite(os.path.join(mask_dir, fn), mask)
        print(f"Saved mask for {fn}")

if __name__ == "__main__":
    import argparse, os, cv2, numpy as np
    parser = argparse.ArgumentParser(description="Preprocess images and smooth a COLMAP mesh")
    parser.add_argument("--input_dir",      required=True, help="Folder of raw images")
    parser.add_argument("--masked_images",    required=True, help="Folder to write cleaned images")
    parser.add_argument("--bg_color",          default="255,255,255",
                        help="Background RGB for compositing (default white)")
    
    args = parser.parse_args()

    # parse bg_color
    bg = tuple(map(int, args.bg_color.split(",")))
    mask_images(args.input_dir, args.masked_images, bg_color=bg)