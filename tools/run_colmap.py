import argparse
import os
import subprocess
from structure_from_motion import COLMAPPipeline


def run_colmap_pipeline(image_dir, output_dir):
    """
    Run COLMAP SfM pipeline
    
    Args:
        image_dir: Directory with images
        output_dir: Output directory for SfM results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Run COLMAP pipeline
    pipeline = COLMAPPipeline()
    pipeline.run_full_pipeline(image_dir, output_dir)
    
    print(f"COLMAP pipeline completed. Results in {output_dir}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    args = parser.parse_args()
    
    run_colmap_pipeline(args.image_dir, args.output_dir)