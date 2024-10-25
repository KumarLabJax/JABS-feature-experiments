# Inference script to infer on video using trained SuperAnimals DLC model

import deeplabcut
import argparse, sys


def main(argv):
    parser = argparse.ArgumentParser(description='Infer on video using trained SuperAnimals DLC model')
    parser.add_argument('--file_path', help='Path to the video file', required=True)

    args = parser.parse_args()

    deeplabcut.video_inference_superanimal([args.file_path], 'superanimal_topviewmouse', scale_list=[], videotype='.avi')


if __name__  == '__main__':
    main(sys.argv[1:])
