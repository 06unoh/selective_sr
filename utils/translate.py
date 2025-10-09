import utils.config as cfg
import torch

def ko2en(text: str) -> str:
    with torch.no_grad():
        inputs = cfg.tok_tr(text, return_tensors="pt").to(cfg.DEVICE)
        out = cfg.mdl_tr.generate(**inputs, max_new_tokens=96, num_beams=4)
        return cfg.tok_tr.decode(out[0], skip_special_tokens=True)
