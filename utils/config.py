import os.path as osp

FILE_NAME = "dat"
FILE_EXTENTION = ".jpg"
INPUT_PATH = f"images/input/{FILE_NAME}{FILE_EXTENTION}"
OUTPUT_PATH = "images/output"
MODEL_FOLDER_PATH = "weights"
MODEL_NAME = "79999_iter.pth"
MODEL_PATH = osp.join(MODEL_FOLDER_PATH, MODEL_NAME)
SHOW_IDS = [447, 356]
FONT_SCALE = {
    'small' : 0.25,
    'medium': 0.5
}
THICKNESS = 1
CIRCLE_RADIUS = 4
        