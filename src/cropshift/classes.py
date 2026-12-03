"""The 27 classes shared by PlantVillage (lab) and PlantDoc (field).

Every PlantDoc class has exactly one PlantVillage counterpart, so the label space is
identical in both domains and the only change is the image distribution.
(name, PlantVillage folder, PlantDoc folder)
"""
from __future__ import annotations

CLASSES: list[tuple[str, str, str]] = [
    ("apple_scab",              "Apple___Apple_scab",                                   "Apple Scab Leaf"),
    ("apple_rust",              "Apple___Cedar_apple_rust",                             "Apple rust leaf"),
    ("apple_healthy",           "Apple___healthy",                                      "Apple leaf"),
    ("blueberry_healthy",       "Blueberry___healthy",                                  "Blueberry leaf"),
    ("cherry_healthy",          "Cherry_(including_sour)___healthy",                    "Cherry leaf"),
    ("corn_gray_leaf_spot",     "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",   "Corn Gray leaf spot"),
    ("corn_rust",               "Corn_(maize)___Common_rust_",                          "Corn rust leaf"),
    ("corn_leaf_blight",        "Corn_(maize)___Northern_Leaf_Blight",                  "Corn leaf blight"),
    ("grape_black_rot",         "Grape___Black_rot",                                    "grape leaf black rot"),
    ("grape_healthy",           "Grape___healthy",                                      "grape leaf"),
    ("peach_healthy",           "Peach___healthy",                                      "Peach leaf"),
    ("pepper_bacterial_spot",   "Pepper,_bell___Bacterial_spot",                        "Bell_pepper leaf spot"),
    ("pepper_healthy",          "Pepper,_bell___healthy",                               "Bell_pepper leaf"),
    ("potato_early_blight",     "Potato___Early_blight",                                "Potato leaf early blight"),
    ("potato_late_blight",      "Potato___Late_blight",                                 "Potato leaf late blight"),
    ("raspberry_healthy",       "Raspberry___healthy",                                  "Raspberry leaf"),
    ("soybean_healthy",         "Soybean___healthy",                                    "Soyabean leaf"),
    ("squash_powdery_mildew",   "Squash___Powdery_mildew",                              "Squash Powdery mildew leaf"),
    ("strawberry_healthy",      "Strawberry___healthy",                                 "Strawberry leaf"),
    ("tomato_bacterial_spot",   "Tomato___Bacterial_spot",                              "Tomato leaf bacterial spot"),
    ("tomato_early_blight",     "Tomato___Early_blight",                                "Tomato Early blight leaf"),
    ("tomato_late_blight",      "Tomato___Late_blight",                                 "Tomato leaf late blight"),
    ("tomato_leaf_mold",        "Tomato___Leaf_Mold",                                   "Tomato mold leaf"),
    ("tomato_septoria",         "Tomato___Septoria_leaf_spot",                          "Tomato Septoria leaf spot"),
    ("tomato_yellow_curl",      "Tomato___Tomato_Yellow_Leaf_Curl_Virus",               "Tomato leaf yellow virus"),
    ("tomato_mosaic",           "Tomato___Tomato_mosaic_virus",                         "Tomato leaf mosaic virus"),
    ("tomato_healthy",          "Tomato___healthy",                                     "Tomato leaf"),
]
NAMES = [c[0] for c in CLASSES]
PV_TO_IDX = {pv: i for i, (_, pv, _) in enumerate(CLASSES)}
PD_TO_IDX = {pd: i for i, (_, _, pd) in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
