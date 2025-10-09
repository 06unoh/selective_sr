import os
import torch
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    AutoProcessor, AutoModelForZeroShotObjectDetection
)
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OUTPUT_DIR = "output"

# 경로
GDINO_ID = "openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det"
SAM2_CFG  = "configs/sam2.1/sam2.1_hiera_b+.yaml"
SAM2_CKPT = "weights/sam2.1_hiera_base_plus.pt"
CKPT_SWIN = "weights/swinir_best.pth"
IMAGE_PATH = "assets/demo.jpg"

BOX_MIN_SCORE=0.2
MAX_OVERLAP=0.5
MORPHO_KERNEL=5
PAD_FRAC=0.1
PAD_MIN=12
PAD_MAX=128

# 번역기
TR_NAME = "Helsinki-NLP/opus-mt-ko-en"
tok_tr  = AutoTokenizer.from_pretrained(TR_NAME)
mdl_tr  = AutoModelForSeq2SeqLM.from_pretrained(TR_NAME).to(DEVICE).eval()

# GDINO
GDINO_PROCESSOR = AutoProcessor.from_pretrained(GDINO_ID)
GDINO_MODEL = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).to(DEVICE).eval()

# SAM2
sam2_model = build_sam2(SAM2_CFG, SAM2_CKPT, device=DEVICE)
SAM_PREDICTOR = SAM2ImagePredictor(sam2_model)