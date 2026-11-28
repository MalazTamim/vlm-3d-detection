"""Open-vocabulary 2D detection with Qwen3-VL: prompt for a JSON list of {bbox_2d, label}, parse it, and score each
box by the model's own token probabilities (the VLM gives no confidence, and mAP needs a ranking).

Box convention: Qwen3-VL answers in coordinates relative to the image, scaled to 0-1000 (Qwen2.5-VL used absolute
pixels of the resized input). `coords='rel1000'` converts to pixels of the original image.
"""
import json
import re

import numpy as np
import torch
from transformers import StoppingCriteria

# Spelling out "four numbers" matters: on driving images Qwen3-VL otherwise often answers in its 9-number 3D-box
# format (8 of 18 test images with the cookbook's grounding prompt, 1 of 18 with this one)
PROMPT = ('Detect all objects of these categories in this image: {classes}. For each object output its 2D bounding '
          'box in image coordinates as {{"bbox_2d": [x1, y1, x2, y2], "label": "<category>"}} '
          '(exactly four numbers: top-left and bottom-right corner). Output a JSON list only.')

_OBJECT = re.compile(r'\{[^{}]*\}')
_OPEN_BAD = re.compile(r'"bbox_3d"|"bbox_2d"\s*:\s*\[[^\]]*(,[^\],]*){4}')  # a 3D box, or a 5th number
_EMPTY = re.compile(r'^\s*(```json\s*)?\[\s*\]')


def off_format(raw, dets):
    """True if an answer kept no box although it is not an empty list: it went into the 3D-box format (or looped)
    from its first box. A plain "[]" is usually right (on nuScenes-mini 220 of 288 such images have no object)."""
    return not dets and not _EMPTY.match(raw)


def _iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def bad_start(text):
    """Character offset where the answer stops being a list of new 2D boxes, or None. With greedy decoding Qwen3-VL
    lists the real objects first and then (a) switches to its 9-number 3D-box format, (b) repeats an earlier box, also
    under another label (it walks the category list over one spot), (c) emits a row of equal boxes, or (d) walks a
    "staircase" of boxes that all move by the same step (e.g. along a lane marking), sometimes from its very first box;
    everything from there on is dropped, for (d) including the first two boxes of the staircase."""
    seen, end = [], 0
    for m in _OBJECT.finditer(text):
        try:
            obj = json.loads(m.group())
            box, label = [float(v) for v in obj['bbox_2d']], obj['label']
        except (ValueError, KeyError, TypeError):
            return m.start()
        if len(box) != 4 or any(_iou(box, b) > 0.7 for _, b, _ in seen):
            return m.start()
        if len(seen) >= 2 and all(lab == label and abs(b[1] - box[1]) < 1 and abs(b[3] - box[3]) < 1
                                  and abs((b[2] - b[0]) - (box[2] - box[0])) < 1 for lab, b, _ in seen[-2:]):
            return m.start()
        if len(seen) >= 2 and seen[-1][0] == seen[-2][0] == label:
            step, prev_step = np.subtract(box, seen[-1][1]), np.subtract(seen[-1][1], seen[-2][1])
            if np.abs(step - prev_step).max() <= 2 and np.abs(step).max() >= 1:
                return seen[-2][2]
        seen.append((label, box, m.start()))
        end = m.end()
    return end if _OPEN_BAD.search(text, end) else None


class QwenDetector:
    def __init__(self, model_id='Qwen/Qwen3-VL-4B-Instruct', coords='rel1000', max_new_tokens=1024, device='cuda'):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        # bf16 is emulated (slow) before Ampere; fp16 there
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype, device_map=device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.processor.tokenizer.padding_side = 'left'  # batched generation
        self.coords, self.max_new_tokens = coords, max_new_tokens

    @torch.no_grad()
    def detect(self, images, classes, sample=False):
        """images: list of PIL images; classes: list of category phrases. Returns, per image, (raw text, dets).
        sample: sample (temperature 0.7, top-p 0.9) instead of greedy decoding; used for retries.

        Each det: {'label', 'bbox' [x1, y1, x2, y2] in pixels of that image, 'score', 'label_prob'}.
        """
        prompt = PROMPT.format(classes=', '.join(classes))
        conversations = [[{'role': 'user', 'content': [{'type': 'image', 'image': im}, {'type': 'text', 'text': prompt}]}]
                         for im in images]
        inputs = self.processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors='pt',
                                                    processor_kwargs={'padding': True})
        inputs = inputs.to(self.model.device)
        decoding = dict(do_sample=True, temperature=0.7, top_p=0.9) if sample else dict(do_sample=False)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, **decoding,
                                  return_dict_in_generate=True, output_logits=True,
                                  stopping_criteria=[_StopWhenBad(self.processor.tokenizer, inputs['input_ids'].shape[1])])
        new_tokens = out.sequences[:, inputs['input_ids'].shape[1]:]
        # log-prob of each generated token, one step at a time (stacking [B, steps, vocab] needs > 5 GB)
        token_logprobs = torch.stack([step.float().log_softmax(-1).gather(-1, new_tokens[:, k, None])[:, 0]
                                      for k, step in enumerate(out.logits)], dim=1).cpu().numpy()
        results = []
        for b, image in enumerate(images):
            ids = new_tokens[b].tolist()
            pieces = [self.processor.tokenizer.decode([i], skip_special_tokens=True) for i in ids]
            results.append(self._parse(pieces, token_logprobs[b], image.size, classes))
        return results

    def _parse(self, pieces, token_logprobs, image_size, classes):
        """Find each complete JSON object in the answer; a box cut off by max_new_tokens is dropped."""
        text = ''.join(pieces)
        ends = np.cumsum([len(p) for p in pieces])  # token k covers characters [ends[k-1], ends[k])
        width, height = image_size
        dets = []
        cut = bad_start(text)
        for m in _OBJECT.finditer(text[:cut]):
            try:
                obj = json.loads(m.group())
                x1, y1, x2, y2 = [float(v) for v in obj['bbox_2d']]
                label = str(obj['label']).strip().lower()
            except (ValueError, KeyError, TypeError):
                continue
            if self.coords == 'rel1000':
                x1, x2, y1, y2 = x1 / 1000 * width, x2 / 1000 * width, y1 / 1000 * height, y2 / 1000 * height
            x1, x2 = sorted((np.clip(x1, 0, width), np.clip(x2, 0, width)))
            y1, y2 = sorted((np.clip(y1, 0, height), np.clip(y2, 0, height)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            # tokens of the whole object, and of the label value alone
            obj_tokens = slice(np.searchsorted(ends, m.start(), 'right'), np.searchsorted(ends, m.end() - 1, 'right') + 1)
            lab = m.group().rfind(str(obj['label']))
            label_prob = float('nan')
            if lab >= 0:
                lab_start, lab_end = m.start() + lab, m.start() + lab + len(str(obj['label']))
                lab_tokens = slice(np.searchsorted(ends, lab_start, 'right'),
                                   np.searchsorted(ends, lab_end - 1, 'right') + 1)
                label_prob = float(np.exp(token_logprobs[lab_tokens].sum()))
            dets.append({'label': label, 'bbox': [round(v, 1) for v in (x1, y1, x2, y2)],
                         'score': float(np.exp(token_logprobs[obj_tokens].mean())), 'label_prob': label_prob})
        return text, dets


class _StopWhenBad(StoppingCriteria):
    """Stop a sequence once bad_start() finds the point where its answer goes wrong (saves generating to the cap)."""

    def __init__(self, tokenizer, prompt_len):
        self.tokenizer, self.prompt_len = tokenizer, prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        texts = self.tokenizer.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)
        return torch.tensor([bad_start(t) is not None for t in texts], device=input_ids.device)
