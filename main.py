import os
import numpy as np
import cv2
import torch
from PIL import Image

import utils.config as cfg
from utils.translate import ko2en
from utils.image_process import (
    nms_xyxy,
    final_refine_mask,
    swinir_inference,
    final_rgba_x4
)
from models.swinir import SwinIR

def save_rgb(path: str, rgb_np: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR))
    print(f"saved: {path}")


def save_rgba(path: str, rgba_np: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(rgba_np).save(path)
    print(f"saved: {path}")


def main():
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    processor = cfg.GDINO_PROCESSOR
    gdino = cfg.GDINO_MODEL
    predictor = cfg.SAM_PREDICTOR
    DEVICE = cfg.DEVICE

    raw_image = Image.open(cfg.IMAGE_PATH).convert("RGB")
    img_rgb = np.array(raw_image)
    H, W = img_rgb.shape[:2]

    ko_prompt = os.getenv("PROMPT")
    if not ko_prompt:
        while True:
            ko_prompt = input("Enter the Korean prompt: ").strip()
            if ko_prompt:
                break
            print("Prompt is empty. Please try again.")
        
    print(f"'{ko_prompt}' Finding Object...")
    en_prompt = ko2en(ko_prompt)
    print(f"'{ko_prompt}' -> Translated En : {en_prompt}")

    # Grounding DINO 추론
    with torch.inference_mode():
        inputs = processor(images=raw_image, text=en_prompt, return_tensors="pt").to(DEVICE)
        outputs = gdino(**inputs)
        res = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, target_sizes=[(H, W)]
        )[0]

    boxes, scores = res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()
    keep = scores >= cfg.BOX_MIN_SCORE
    boxes, scores = boxes[keep].tolist(), scores[keep].tolist()
    keep_i = nms_xyxy(boxes, scores, min_ol_ratio=cfg.MAX_OVERLAP)
    all_boxes = [boxes[i] for i in keep_i]
    print(f"{len(all_boxes)} Found Objects.")

    if not all_boxes:
        print("No detect object.")
        return

    image_with_all_boxes = img_rgb.copy()
    for i, (x1, y1, x2, y2) in enumerate(all_boxes):
        cv2.rectangle(image_with_all_boxes, (int(x1), int(y1)), (int(x2), int(y2)), (36, 255, 12), 3)
        cv2.putText(
            image_with_all_boxes, str(i + 1),
            (int(x1), int(y1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (36, 255, 12), 4
        )
    save_rgb(os.path.join(cfg.OUTPUT_DIR, "all_detections.png"), image_with_all_boxes)
    print(f"Gdino result Saved: {os.path.join(cfg.OUTPUT_DIR, 'all_detections.png')}")

    print("Processing segmentation on Highest score object.")
    idx = 0
    sel_box = all_boxes[idx]
    x1, y1, x2, y2 = sel_box

    w_box, h_box = x2 - x1, y2 - y1
    pad = int(np.clip(cfg.PAD_FRAC * max(w_box, h_box), cfg.PAD_MIN, cfg.PAD_MAX))
    cx1, cy1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
    cx2, cy2 = min(W - 1, int(x2 + pad)), min(H - 1, int(y2 + pad))
    crop = img_rgb[cy1:cy2, cx1:cx2].copy()
    det_box_in_crop = [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]

    # 마스크 생성
    mask = final_refine_mask(predictor, crop, det_box_in_crop)

    # 투명화
    alpha = (mask.astype(np.uint8) * 255)
    rgb_cutout = crop.copy()
    rgb_cutout[~mask] = 0
    rgba_crop = np.dstack([rgb_cutout, alpha]).astype(np.uint8)

    save_rgb(os.path.join(cfg.OUTPUT_DIR, f"crop_{idx+1:02d}.png"), crop)
    save_rgba(os.path.join(cfg.OUTPUT_DIR, f"masked_rgba_{idx+1:02d}.png"), rgba_crop)

    # SR
    model = SwinIR(
        img_dim=3, embed_dim=256, num_heads=8,
        window_size=8, drop_prob=0.0,
        depth=4, depths=3
    )
    swin_model = swinir_inference(model, ckpt_path=cfg.CKPT_SWIN, device=DEVICE, strict=True)
    cutout_rgba_x4 = final_rgba_x4(crop, mask, swin_model=swin_model, scale=4, feather_px=2.0)

    # 결과 붙이기
    canvas = np.zeros((H * 4, W * 4, 4), dtype=np.uint8)
    y1x4, y2x4 = cy1 * 4, cy2 * 4
    x1x4, x2x4 = cx1 * 4, cx2 * 4
    canvas[y1x4:y2x4, x1x4:x2x4] = cutout_rgba_x4

    # 저장
    save_rgba(os.path.join(cfg.OUTPUT_DIR, "segmented.png"), rgba_crop)
    save_rgba(os.path.join(cfg.OUTPUT_DIR, "sr_result.png"), cutout_rgba_x4)
    save_rgba(os.path.join(cfg.OUTPUT_DIR, f"sr_canvas_x4_{idx+1:02d}.png"), canvas)

    print("Done! save in output folder.")


if __name__ == "__main__":
    main()
