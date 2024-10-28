# Super Animals Pipeline

This repository contains the code and resources for running the Super Animals pipeline, which processes pose estimations for animal tracking.

## Installation

To set up and run the Super Animals pipeline, follow these steps:

### 1. Create a Conda Environment

Install the required dependencies, including DeepLabCut's Model Zoo:

```bash
pip install deeplabcut[modelzoo]
```

### 2. Install Required Packages

Install additional dependencies from `superanimals-requirements.txt`:

```bash
pip install -r superanimals-requirements.txt
```


### 3. Requirements to run pipeline

Reqruiements to run the pipeline are a folder with all the videos to be inferred on. Generate a batch file using a find command

```bash
find . -name '*.avi' > batch_file.txt
```


### 4. Run the Pipeline

Run the pipeline by executing the following command. Replace `/path/to/batch/file.txt` with the path to your batch file:

```bash
/projects/kumar-lab/choij/cvpr_2024/superanimals/superanimals-inference.sh /path/to/batch/file.txt
```

This will generate `posev6` files in a subfolder within the output directory.

### 5. Post-Processing

After running the pipeline:

- **Remove** any files with `DLC_snapshot-200000` in the filename, as they are intermediate outputs.
- **Move** the `posev6` files to a designated folder following the JABS project structure for further analysis.
