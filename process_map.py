#!/usr/bin/env python3
"""
Process map image for RL environment.
Converts an image to a binary grid map representation.
"""

import cv2
import numpy as np
import os

def process_map(image_path='image_ce439a.png', output_npy='grid_map.npy', output_txt='grid_map.txt'):
    """
    Process map image to create binary grid map.
    
    Args:
        image_path: Path to input image file
        output_npy: Path to save numpy array output
        output_txt: Path to save text representation
    """
    # Check if image exists in current directory
    if not os.path.exists(image_path):
        # Try Downloads directory as fallback
        downloads_path = os.path.join(os.path.expanduser('~'), 'Downloads', image_path)
        if os.path.exists(downloads_path):
            image_path = downloads_path
            print(f"Found image in Downloads directory: {image_path}")
        else:
            raise FileNotFoundError(f"Image file not found: {image_path}")
    
    print(f"Reading image from: {image_path}")
    
    # Read the image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image from {image_path}")
    
    print(f"Original image shape: {img.shape}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Resize to 100x100 using INTER_AREA (preserves wall thickness)
    resized = cv2.resize(gray, (100, 100), interpolation=cv2.INTER_AREA)
    print(f"Resized image shape: {resized.shape}")
    
    # Apply binary threshold
    # Dark pixels (obstacles) -> 1, Light pixels (free space) -> 0
    # Using Otsu's threshold for automatic threshold selection
    _, binary = cv2.threshold(resized, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Convert to int for clarity (0s and 1s)
    grid_map = binary.astype(np.int32)
    
    print(f"Grid map shape: {grid_map.shape}")
    print(f"Obstacles (1s): {np.sum(grid_map == 1)}")
    print(f"Free space (0s): {np.sum(grid_map == 0)}")
    
    # Save as numpy array
    np.save(output_npy, grid_map)
    print(f"Saved numpy array to: {output_npy}")
    
    # Save as text file for visual verification
    with open(output_txt, 'w') as f:
        for row in grid_map:
            f.write(''.join(map(str, row)) + '\n')
    print(f"Saved text representation to: {output_txt}")
    
    return grid_map

if __name__ == '__main__':
    # Get current directory
    current_dir = os.getcwd()
    print(f"Current directory: {current_dir}")
    
    # Process the map
    grid_map = process_map()
    
    print("\nProcessing complete!")
    print(f"Grid map saved as: grid_map.npy and grid_map.txt")
