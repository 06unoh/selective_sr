import utils.config as cfg 

import os
import torch
import numpy as np
import cv2



def swinir_inference(model, ckpt_path=cfg.CKPT_SWIN, device=cfg.DEVICE):
    ckpt=torch.load(ckpt_path, map_location='cpu')
    state=ckpt['model_state_dict'] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model

def swinir_x4(rgb_np, swinir_model, window_size=8, scale=4, device=cfg.DEVICE):
    if rgb_np.ndim !=3 or (rgb_np.shape[2]!=3 and rgb_np.shape[2]!=4): 
        raise ValueError(f'Image Shape recheck:{rgb_np.shape}')
    if rgb_np.shape[2]==4:
        rgb_np=rgb_np[:,:,:3]
        
    swinir_model.eval()
    # 메모리 공유
    x=torch.from_numpy(rgb_np.astype(np.float32)/255).permute(2, 0, 1).unsqueeze(0).to(device)
    _,_,H,W=x.shape
    pad_h=(window_size - (H % window_size)) % window_size
    pad_w=(window_size - (W % window_size)) % window_size

    if pad_h!=0 or pad_w!=0:
        # (l, r, top, bot)
        x=torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), model='replicate')
    with torch.no_grad():
        y=swinir_model(x).clamp(0, 1)
    y=y[:, :, :H*scale, :W*scale]
    out=(y.squeeze(0).permute(1,2,0).cpu().numpy()*255.).round().astype(np.uint8)
    return out

def mask_soft_x4(mask_bool, scale=4, feather_px=2.0):
    mask=mask_bool.astype(np.float32)
    H, W=mask.shape
    mask_x4=cv2.resize(mask, (W*scale, H*scale), interpolation=cv2.INTER_LINEAR)
    if feather_px>0:
        mask_x4=cv2.GaussianBlur(mask_x4, ksize=(0, 0), sigmaX=feather_px, sigmaY=feather_px)
    return np.clip(mask_x4, 0.0, 1.0)


def final_rgba_x4(crop_rgb, crop_mask_bool, swinir_model, scale=4, feather_px=2.0):
    if crop_mask_bool.sum()==0:
        ValueError("Not detect object")
    img_x4 = swinir_x4(crop_rgb, swinir_model, window_size=8, scale=scale)  
    mask_x4  = mask_soft_x4(crop_mask_bool, scale=scale, feather_px=feather_px)
    img_x4[(mask_x4 < 1e-3)] = 0  
    rgba = np.dstack([img_x4, (mask_x4*255).astype(np.uint8)]) 
    return rgba

def nms_xyxy(boxes, scores, min_ol_ratio):
    if not boxes:
        return []
    np_boxes=np.asarray(boxes, dtype=np.float32)
    np_scores=np.asarray(scores, dtype=np.float32)

    x1, y1, x2, y2=np_boxes[:, 0], np_boxes[:, 1], np_boxes[:, 2], np_boxes[:, 3]
    # pixel coordinate
    areas=(x2-x1+1)*(y2-y1+1)
    
    order=np_scores.argsort()[::-1] #index 추출
    keep=[]
    while order.size>0:
        i=order[0]
        keep.append(i)
        if order.size==1:
            break
        max_x1=np.maximum(x1[i], x1[order[1:]])
        max_y1=np.maximum(y1[i], y1[order[1:]])
        min_x2=np.minimum(x2[i], x2[order[1:]])
        min_y2=np.minimum(y2[i], y2[order[1:]])
        w=np.maximum(0.0, min_x2 - max_x1 +1)
        h=np.maximum(0.0, min_y2 - max_y1 +1)
        # 각 원소별 % 계산
        ol_ratio=(w*h)/(areas[i]+areas[order[1:]] - (w*h)+1e-6)
        order=order[np.where(ol_ratio<=min_ol_ratio)[0]+1]
    return keep

def smooth_tune_maskmask(mask_bool, kernel=cfg.MORPHO_KERNEL):
    if not kernel or kernel<3:
        return mask_bool
    mask_tuned=(mask_bool.astype(np.uint8)*255)
    kernel_size=np.ones((kernel, kernel), np.uint8)
    mask_tuned=cv2.morphologyEx(mask_tuned, cv2.MORPH_CLOSE, kernel_size, iterations=1)
    mask_tuned=cv2.erode(mask_tuned, kernel_size, iterations=1)
    return mask_tuned>127

def choose_main_mask(mask_bool):
    num, label, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), 8)
    if num <= 1: 
        return mask_bool
    return label == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))

def evaluate_mask(mask, box_xyxy, min_mask_ratio=0.15, max_mask_ratio=0.85):
    box_x1, box_y1, box_x2, box_y2 = box_xyxy
    box_area = (box_x2 - box_x1) * (box_y2 - box_y1)
    # if box_area == 0: 
    #     return 'BAD_BOX'
    mask_area = mask.sum()
    area_ratio = mask_area / box_area

    if area_ratio < min_mask_ratio: 
        return "SMALL_MASK"
    if area_ratio > max_mask_ratio: 
        return "BIG_MASK"
    return "GOOD_MASK"

def final_refine_mask(predictor, crop_rgb, box_xyxy):
    predictor.set_image(np.clip(crop_rgb, 0, 255).astype(np.uint8))

    masks, scores, logits = predictor.predict(
        box=np.array(box_xyxy)[None, :],
        multimask_output=True
    )

    best_idx = np.argmax(scores)
    mask = masks[best_idx]
    logit = logits[best_idx:best_idx+1, :, :]
    
    status = evaluate_mask(mask, box_xyxy)

    if status == 'GOOD_MASK':
        final_mask = mask

    elif status == 'SMALL_MASK':
        center_point = np.array([[(box_xyxy[0] + box_xyxy[2]) / 2, (box_xyxy[1] + box_xyxy[3]) / 2]])
        refined_masks, _, _ = predictor.predict(
            point_coords=center_point,
            point_labels=np.array([1]),
            mask_input=logit,
            multimask_output=False
        )
        final_mask = refined_masks[0]

    elif status == 'BIG_MASK':
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            mx, my, mw, mh = cv2.boundingRect(largest_contour)

            neg_points = np.array([
                [mx + mw / 2, (box_xyxy[1] + my) / 2],
                [mx + mw / 2, (my + mh + box_xyxy[3]) / 2],
                [(box_xyxy[0] + mx) / 2, my + mh / 2],
                [(mx + mw + box_xyxy[2]) / 2, my + mh / 2],
            ])

            refined_masks, _, _ = predictor.predict(
                point_coords=neg_points,
                point_labels=np.array([0, 0, 0, 0]),
                mask_input=logit,
                multimask_output=False,
            )
            final_mask = refined_masks[0]
        else:
            final_mask = mask
    else:
        final_mask = mask

    final_mask = choose_main_mask(final_mask)
    final_mask = tune_mask(final_mask, k=cfg.MORPHO_KERNEL)
    return final_mask


