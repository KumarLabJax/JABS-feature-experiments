# Inference script to infer on video using trained SuperAnimals DLC model
# Takes in a video file path and runs the inference on the video
# Run this from the superanimals conda environment. Instructions on how to install one are in the README.md
# Typically used in the superanimals-inference.sh script which will take in the video file path as an argument

import deeplabcut
import argparse, sys


def main(argv):
    parser = argparse.ArgumentParser(description='Infer on video using trained SuperAnimals DLC model')
    parser.add_argument('--file_path', help='Path to the video file', required=True)
    args = parser.parse_args()
    # Run inference on the video
    deeplabcut.video_inference_superanimal([args.file_path], 'superanimal_topviewmouse', scale_list=[], videotype='.avi')


if __name__  == '__main__':
    main(sys.argv[1:])
