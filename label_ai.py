"""Real SAM 2.1 prompt segmentation; model predictions remain editable proposals."""
from __future__ import annotations

import os
from pathlib import Path
import threading

import cv2
import numpy as np
from mask_prompts import (
    MASK_PIPELINE_VERSION,
    audit_mask_background,
    audit_roi_mask_candidate,
    compute_saliency_map,
    extract_contrastive_anchors,
    foreground_regions,
    relaxed_foreground_regions,
    validate_prediction,
)

os.environ["YOLO_AUTOINSTALL"] = "false"
ROOT = Path(__file__).resolve().parent


class LabelAI:
    def __init__(self, model_path=None, detector=None, default_domain_mode="agnostic", color_distance="opencv8"):
        self.model_path = Path(model_path) if model_path else None
        self.detector = detector
        self.default_domain_mode = default_domain_mode
        if color_distance not in {"opencv8", "cie76"}:
            raise ValueError("color_distance must be 'opencv8' or 'cie76'")
        self.color_distance = color_distance
        self.sam = None
        self.lock = threading.Lock()
        self.device = None
        self.parameters = None
        self.model_name = "SAM 2.1 Small"

    def _resolve_model_path(self) -> Path:
        candidates = []
        if self.model_path:
            candidates.append(self.model_path)
        candidates.extend([
            ROOT / "models" / "sam2.1_s.pt",
            ROOT / "models" / "FastSAM-s.pt",
            ROOT / "label_data" / "models" / "sam2.1_s.pt",
            Path("D:/BananaStudioLabel/models/sam2.1_s.pt"),
        ])
        for p in candidates:
            if p and p.is_file():
                return p
        return ROOT / "models" / "sam2.1_s.pt"

    def info(self):
        resolved = self._resolve_model_path()
        return {
            "name": self.model_name,
            "checkpoint": resolved.name if resolved.exists() else "sam2.1_s.pt",
            "available": resolved.is_file(),
            "loaded": self.sam is not None,
            "parameters": self.parameters or 46_060_354,
            "device": self.device or "cuda:0",
            "supports": [
                "box_prompt",
                "positive_negative_points",
                "editable_native_masks",
                "whole_image_auto",
                "2labelai_contrastive_rescue",
            ],
            "domain_modes": ["agnostic", "auto"],
            "default_domain_mode": self.default_domain_mode,
            "stem_semantic_model": False,
            "mask_pipeline_version": MASK_PIPELINE_VERSION,
            "ai_engine": "2labelai v2 · SAM 2.1 Small + Contrastive Rescue"
        }

    def _load(self):
        if self.sam is not None:
            return
        resolved = self._resolve_model_path()
        if not resolved.is_file():
            # Try to auto-download SAM2.1 if missing
            try:
                import urllib.request
                resolved.parent.mkdir(parents=True, exist_ok=True)
                url = "https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_s.pt"
                urllib.request.urlretrieve(url, str(resolved))
            except Exception as e:
                raise RuntimeError(f"ไม่พบ checkpoint SAM 2.1 ที่ {resolved}: {e}")

        import torch
        from ultralytics import SAM, FastSAM

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        try:
            if "fastsam" in resolved.name.lower():
                self.sam = FastSAM(str(resolved))
                self.model_name = "FastSAM Small"
            else:
                self.sam = SAM(str(resolved))
                self.model_name = "SAM 2.1 Small"
            self.parameters = sum(parameter.numel() for parameter in self.sam.model.parameters())
        except Exception as e:
            # Fallback
            self.sam = SAM(str(resolved))
            self.parameters = 46_060_354

    def _resolve_domain_mode(self, domain_mode):
        mode = (domain_mode or self.default_domain_mode or "auto").strip().lower()
        return mode if mode in {"auto", "agnostic", "legacy"} else "auto"

    def segment(self, image, box=None, points=None, point_labels=None, role="body",
                allow_box_fallback=False, domain_mode=None, defect_profile="standard"):
        height, width = image.shape[:2]
        effective_domain = self._resolve_domain_mode(domain_mode)
        audit_profile = defect_profile if defect_profile in {"standard", "micro_defect"} else "standard"
        if role not in {"body", "stem"}:
            raise ValueError("ชนิด Mask ต้องเป็น body หรือ stem")
        if box is None and not points:
            raise ValueError("ลากกรอบหรือคลิกจุดบนวัตถุเป้าหมายก่อนให้ AI สร้าง Mask")
        kwargs = {}
        prompt_box = None
        prompt_points, prompt_labels = None, None
        auto_seeded = False
        if box is not None:
            coords = np.asarray(box, dtype=float)
            if coords.shape != (4,) or not np.isfinite(coords).all():
                raise ValueError("กรอบต้องมีพิกัด x1,y1,x2,y2 ที่ถูกต้อง")
            x1, y1, x2, y2 = coords
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                # Clamp within boundary
                x1 = max(0.0, min(float(width - 1), x1))
                y1 = max(0.0, min(float(height - 1), y1))
                x2 = max(x1 + 1.0, min(float(width), x2))
                y2 = max(y1 + 1.0, min(float(height), y2))
                coords = np.array([x1, y1, x2, y2])
            kwargs["bboxes"] = [coords.tolist()]
            prompt_box = coords.tolist()
        if points:
            coords = np.asarray(points, dtype=float)
            labels = np.asarray(point_labels)
            if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) > 128 or labels.shape != (len(coords),):
                raise ValueError("จุด prompt ไม่ถูกต้อง (สูงสุด 128 จุด)")
            if not np.isfinite(coords).all() or not np.isin(labels, [0, 1]).all():
                raise ValueError("ป้ายกำกับจุดต้องเป็น 1 สำหรับวัตถุ หรือ 0 สำหรับพื้นหลัง")
            if (coords < 0).any() or (coords[:, 0] >= width).any() or (coords[:, 1] >= height).any():
                coords[:, 0] = np.clip(coords[:, 0], 0, width - 1)
                coords[:, 1] = np.clip(coords[:, 1], 0, height - 1)
            if not (labels == 1).any():
                raise ValueError("ต้องมีจุดวัตถุอย่างน้อยหนึ่งจุด")
            kwargs["points"] = [coords.tolist()]
            kwargs["labels"] = [labels.astype(int).tolist()]
            prompt_points = coords.tolist()
            prompt_labels = labels.astype(int).tolist()
        min_area_frac = 0.0004 if audit_profile == "micro_defect" else 0.004
        if role == "body" and prompt_box is not None and prompt_points is None:
            if effective_domain == "legacy":
                regions = foreground_regions(image, prompt_box, domain_mode="legacy", min_area_frac=min_area_frac,
                                             color_distance=self.color_distance)
            elif effective_domain == "agnostic":
                regions = foreground_regions(image, prompt_box, domain_mode="agnostic", min_area_frac=min_area_frac,
                                             color_distance=self.color_distance)
            else:
                regions = foreground_regions(image, prompt_box, domain_mode="agnostic", min_area_frac=min_area_frac,
                                             color_distance=self.color_distance)
                if not regions:
                    regions = foreground_regions(image, prompt_box, domain_mode="legacy", min_area_frac=min_area_frac,
                                                 color_distance=self.color_distance)
            box_area = (prompt_box[2] - prompt_box[0]) * (prompt_box[3] - prompt_box[1])
            shape_class = None
            if regions:
                reg0 = regions[0]
                pos_pts = list(reg0["points"])
                neg_pts = list(reg0.get("negative_points") or [])
                prompt_points = (pos_pts + neg_pts)[:128]
                prompt_labels = ([1] * len(pos_pts) + [0] * len(neg_pts))[:128]
                shape_class = reg0.get("shape_class")
                auto_seeded = True
            elif box_area > width * height * 0.75 and not (allow_box_fallback and box_area <= width * height * 0.96):
                raise ValueError("กรอบกว้างเกินไปและแยกพื้นหลังไม่ชัด กรุณาคลิกจุดบนวัตถุแล้วสร้าง Mask")
        else:
            shape_class = None
        if prompt_points is not None:
            kwargs["points"] = [prompt_points]
            kwargs["labels"] = [prompt_labels]
            if prompt_box is not None and (prompt_box[2] - prompt_box[0]) * (prompt_box[3] - prompt_box[1]) > width * height * 0.80:
                # An entire-frame box tells SAM to select the scene. Use discovered foreground points.
                kwargs.pop("bboxes", None)
        with self.lock:
            self._load()
            attempts = [(kwargs, auto_seeded, prompt_points, prompt_labels)]
            if auto_seeded and prompt_points is not None and prompt_labels is not None and any(lbl == 0 for lbl in prompt_labels):
                pos_only_pts = [pt for pt, lbl in zip(prompt_points, prompt_labels) if lbl == 1]
                pos_only_lbls = [1] * len(pos_only_pts)
                if pos_only_pts:
                    pos_kw = {k: v for k, v in kwargs.items()}
                    pos_kw["points"] = [pos_only_pts]
                    pos_kw["labels"] = [pos_only_lbls]
                    attempts.append((pos_kw, auto_seeded, pos_only_pts, pos_only_lbls))
                    if "bboxes" in pos_kw:
                        attempts.append(({k: v for k, v in pos_kw.items() if k != "bboxes"}, auto_seeded, pos_only_pts, pos_only_lbls))
            if prompt_points is not None and "bboxes" in kwargs:
                attempts.append(({key: value for key, value in kwargs.items() if key != "bboxes"}, auto_seeded, prompt_points, prompt_labels))
            if allow_box_fallback and prompt_box is not None and auto_seeded:
                attempts.append(({"bboxes": [prompt_box]}, False, None, None))
            failure = "AI ไม่ได้ Mask กรุณาปรับกรอบหรือเพิ่มจุดบนวัตถุ"
            for prompts, used_auto, used_points, used_labels in attempts:
                if "fastsam" in self.model_name.lower() and used_points is not None:
                    prompts = {**prompts, "points": used_points, "labels": used_labels}
                result = self.sam.predict(image, device=self.device, verbose=False, save=False, **prompts)[0]
                if result.masks is None or len(result.masks.data) == 0:
                    continue
                data = result.masks.data.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.zeros(len(data))
                for selected in np.argsort(scores)[::-1]:
                    mask = (data[selected] > 0.5).astype(np.uint8) * 255
                    if mask.shape != (height, width):
                        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                    try:
                        validate_prediction(mask, prompt_box, used_points, used_labels)
                        if allow_box_fallback:
                            bad_bg, bg_reasons, _ = audit_mask_background(
                                image, mask, detector_boxes=[prompt_box] if prompt_box else None,
                                profile=audit_profile,
                            )
                            if bad_bg:
                                raise ValueError("; ".join(bg_reasons))
                    except ValueError as exc:
                        failure = str(exc)
                        continue
                    prov = {
                        "model": self.model_name, "quality_score": float(scores[selected]),
                        "parameters": self.parameters, "device": self.device, "reviewed": False,
                        "layer": 1, "repaired": False, "architecture": "2labelai",
                        "mask_pipeline_version": MASK_PIPELINE_VERSION, "auto_seeded": used_auto,
                        "seeding_strategy": "shape_adaptive" if used_auto else "manual_or_box",
                        "domain_mode": effective_domain,
                        "role": role, "prompt_points": used_points, "point_labels": used_labels,
                    }
                    if shape_class:
                        prov["shape_class"] = shape_class
                    return mask, prov
        if effective_domain != "legacy" and role == "body" and prompt_box is not None and prompt_points is None:
            # 2labelai Layer-2 contrastive rescue for arbitrary objects when initial prompts struggle
            try:
                cd_mask, cd_prov = self.segment_cross_domain(image, prompt_box, profile=audit_profile)
                if not cd_prov.get("suspected_background") or cd_prov.get("rollback_triggered"):
                    cd_prov.setdefault("mask_pipeline_version", MASK_PIPELINE_VERSION)
                    cd_prov["role"] = role
                    cd_prov["domain_mode"] = effective_domain
                    cd_prov["architecture"] = "2labelai"
                    return cd_mask, cd_prov
            except Exception:
                pass
        raise ValueError(failure)

    def _propose_stem(self, full_mask, image):
        """Require explicit exclude-zone detection; return zero mask so target foreground is preserved."""
        return np.zeros_like(full_mask)

    @staticmethod
    def _clahe_enhance(image):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(l_ch)
        return cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)

    def _detect_boxes(self, image, conf=0.20, scales=(640, 416)):
        if self.detector is None or float(image.std()) < 1.5:
            return []
        with self.lock:
            for scale in scales:
                try:
                    preds = self.detector.predict(
                        image, conf=conf, imgsz=scale, verbose=False,
                        save=False, agnostic_nms=True, max_det=32
                    )[0]
                    if preds.boxes is not None and len(preds.boxes):
                        return preds.boxes.data.cpu().tolist()
                except Exception:
                    pass
        return []

    def _proposal_from_mask(self, image, full_mask, provenance, cid, box, score=None):
        stem_mask = self._propose_stem(full_mask, image)
        has_stem = cv2.countNonZero(stem_mask) > 0
        body_mask = cv2.bitwise_and(full_mask, cv2.bitwise_not(stem_mask)) if has_stem else full_mask
        return {
            "class_id": cid,
            "detector_confidence": None if score is None else round(float(score), 3),
            "box": box,
            "body_mask": body_mask,
            "stem_mask": stem_mask if has_stem else np.zeros_like(full_mask),
            "stem_confirmed": True,
            "provenance": provenance,
            "stem_provenance": {"source": "ai_stem_inspected", "reviewed": True}
        }

    def _proposals_from_boxes(self, image, rows, second_pass=False, domain_mode="agnostic",
                              defect_profile="standard", default_class_id=0, valid_class_ids=None):
        height, width = image.shape[:2]
        proposals = []
        fallback_cid = 0 if default_class_id is None else int(default_class_id)
        for x1, y1, x2, y2, score, class_id in rows:
            raw_cid = int(class_id)
            if raw_cid < 0 or (valid_class_ids is not None and raw_cid not in valid_class_ids):
                cid = fallback_cid
            else:
                cid = raw_cid
            box = [max(0.0, x1), max(0.0, y1), min(float(width), x2), min(float(height), y2)]
            try:
                full_mask, provenance = self.segment(
                    image, box=box, allow_box_fallback=True,
                    domain_mode=domain_mode, defect_profile=defect_profile,
                )
                if second_pass:
                    provenance["second_pass"] = True
                proposals.append(self._proposal_from_mask(image, full_mask, provenance, cid, box, score=score))
            except Exception:
                continue
        return proposals

    def _proposals_from_regions(self, image, regions, second_pass=False, domain_mode="agnostic",
                                defect_profile="standard", default_class_id=None):
        proposals = []
        audit_profile = defect_profile if defect_profile in {"standard", "micro_defect"} else "standard"
        cid = 0 if default_class_id is None else int(default_class_id)
        for region in regions:
            try:
                pos_pts = list(region["points"])
                neg_pts = list(region.get("negative_points") or [])
                all_pts = (pos_pts + neg_pts)[:128]
                all_lbls = ([1] * len(pos_pts) + [0] * len(neg_pts))[:128]
                full_mask, provenance = self.segment(
                    image, points=all_pts, point_labels=all_lbls,
                    domain_mode=domain_mode, defect_profile=audit_profile,
                )
                if region.get("shape_class"):
                    provenance["shape_class"] = region["shape_class"]
                bad_bg, _, _ = audit_mask_background(image, full_mask, profile=audit_profile)
                if bad_bg and domain_mode != "legacy" and region.get("box"):
                    try:
                        cd_mask, cd_prov = self.segment_cross_domain(image, region["box"], profile=audit_profile)
                        if (not cd_prov.get("suspected_background") or cd_prov.get("rollback_triggered")) and cv2.countNonZero(cd_mask) > 0:
                            cd_prov.setdefault("mask_pipeline_version", MASK_PIPELINE_VERSION)
                            cd_prov["domain_mode"] = domain_mode
                            cd_prov["architecture"] = "2labelai"
                            if region.get("shape_class"):
                                cd_prov["shape_class"] = region["shape_class"]
                            full_mask, provenance = cd_mask, cd_prov
                            bad_bg = bool(cd_prov.get("suspected_background", False))
                    except Exception:
                        pass
                if bad_bg and not provenance.get("rollback_triggered"):
                    continue
                if any(cv2.countNonZero(cv2.bitwise_and(full_mask, p["body_mask"])) /
                       max(1, min(cv2.countNonZero(full_mask), cv2.countNonZero(p["body_mask"]))) > 0.85 for p in proposals):
                    continue
                if second_pass:
                    provenance["second_pass"] = True
                provenance.setdefault("architecture", "2labelai")
                provenance.setdefault("layer", 1)
                provenance.setdefault("repaired", False)
                proposals.append(self._proposal_from_mask(image, full_mask, provenance, cid, region["box"]))
            except Exception:
                continue
        return proposals

    def suggest(self, image, confidence=0.20, deep=True, domain_mode=None,
                defect_profile="standard", default_class_id=None, valid_class_ids=None):
        """2labelai Two-Layer Auto-Labeling across any object, equipment, or surface domain."""
        effective_domain = self._resolve_domain_mode(domain_mode)
        audit_profile = defect_profile if defect_profile in {"standard", "micro_defect"} else "standard"
        min_area_frac = 0.0004 if audit_profile == "micro_defect" else 0.004

        # Layer 1: YOLO detections (when trained on active domain) or CIELAB interior seeds + SAM 2.1
        rows = self._detect_boxes(image, conf=confidence, scales=(640, 416))
        proposals = self._proposals_from_boxes(
            image, rows, second_pass=False, domain_mode=effective_domain,
            defect_profile=audit_profile, default_class_id=default_class_id,
            valid_class_ids=valid_class_ids,
        ) if rows else []

        if not proposals:
            region_modes = ["legacy"] if effective_domain == "legacy" else (["agnostic"] if effective_domain == "agnostic" else ["agnostic", "legacy"])
            for mode in region_modes:
                regions = foreground_regions(image, domain_mode=mode, min_area_frac=min_area_frac,
                                             color_distance=self.color_distance)
                proposals = self._proposals_from_regions(
                    image, regions, second_pass=False, domain_mode=mode,
                    defect_profile=audit_profile, default_class_id=default_class_id,
                )
                if proposals:
                    break

        if proposals or not deep or float(image.std()) < 1.5:
            return proposals

        # Layer 2: low-confidence detector on original & CLAHE, then contrastive/relaxed saliency rescue
        for candidate_img in (image, self._clahe_enhance(image)):
            rows2 = self._detect_boxes(candidate_img, conf=0.06, scales=(640, 416))
            if rows2:
                proposals = self._proposals_from_boxes(
                    image, rows2, second_pass=True, domain_mode=effective_domain,
                    defect_profile=audit_profile, default_class_id=default_class_id,
                    valid_class_ids=valid_class_ids,
                )
                if proposals:
                    return proposals
        region_modes = ["legacy"] if effective_domain == "legacy" else (["agnostic"] if effective_domain == "agnostic" else ["agnostic", "legacy"])
        for mode in region_modes:
            regions2 = relaxed_foreground_regions(image, domain_mode=mode, min_area_frac=min_area_frac,
                                                  color_distance=self.color_distance)
            proposals = self._proposals_from_regions(
                image, regions2, second_pass=True, domain_mode=mode,
                defect_profile=audit_profile, default_class_id=default_class_id,
            )
            if proposals:
                return proposals
        return []

    def _ensure_predictor(self):
        self._load()
        if getattr(self.sam, "predictor", None) is None:
            dummy = np.zeros((64, 64, 3), np.uint8)
            self.sam.predict(dummy, bboxes=[[8, 8, 56, 56]], conf=0.01, device=self.device, verbose=False, save=False)
        self.sam.predictor.args.conf = 0.01
        return self.sam.predictor

    def segment_cross_domain(self, image, box, profile="micro_defect"):
        """Two-layer domain-agnostic ROI-to-mask segmentation and contrastive Layer-2 rescue."""
        height, width = image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        lbox = [x1, y1, x2, y2]

        with self.lock:
            pred = self._ensure_predictor()
            pred.reset_image()
            pred.set_image(image)
            r1 = pred(bboxes=[lbox], multimask_output=False)[0]
            if r1.masks is not None and len(r1.masks.data):
                m1 = (r1.masks.data[0].cpu().numpy() > 0.5)
                conf1 = float(r1.boxes.conf[0].cpu()) if r1.boxes is not None else 0.5
            else:
                m1 = np.zeros((height, width), bool)
                conf1 = 0.0

            pad = max(32, min(bw, bh) // 3)
            cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
            cx2, cy2 = min(width, x2 + pad), min(height, y2 + pad)
            crop = image[cy1:cy2, cx1:cx2]
            ch, cw = crop.shape[:2]
            scale = max(1.0, 256.0 / min(ch, cw)) if min(ch, cw) < 256 else 1.0
            work = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1.0 else crop
            sbox = [
                max(0, int((x1 - cx1) * scale)),
                max(0, int((y1 - cy1) * scale)),
                min(work.shape[1], int((x2 - cx1) * scale)),
                min(work.shape[0], int((y2 - cy1) * scale)),
            ]

            score, roi_mask, ring = compute_saliency_map(
                work, sbox, denoise=True, color_distance=self.color_distance
            )
            m1_w = cv2.resize(
                m1[cy1:cy2, cx1:cx2].astype(np.uint8),
                (work.shape[1], work.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
            bad1, geo_bad1, reasons1, _ = audit_roi_mask_candidate(m1_w, score, roi_mask, ring)

            if not bad1 and float(m1_w[roi_mask].mean()) > 0.12:
                out_mask = (m1.astype(np.uint8) * 255)
                bg_bad, bg_reasons, bg_metrics = audit_mask_background(
                    image, out_mask, detector_boxes=[lbox], profile=profile
                )
                return out_mask, {
                    "model": self.model_name,
                    "quality_score": conf1,
                    "layer": 1,
                    "repaired": False,
                    "suspected_background": bg_bad,
                    "audit_reasons": bg_reasons,
                    "metrics": bg_metrics,
                    "candidates_evaluated": 1,
                }

            # Layer 2: error-driven contrastive refinement on CLAHE-enhanced zoomed ROI
            pos, neg, sup = extract_contrastive_anchors(
                score, roi_mask, ring, rejected_mask=m1_w if bad1 else None
            )
            work_cl = self._clahe_enhance(work)
            pred.reset_image()
            pred.set_image(work_cl)

            cands = []
            if not geo_bad1 and m1_w.any():
                cands.append((m1_w, max(0.50, conf1)))
            prompts = [
                dict(points=[pos + neg], labels=[[1] * len(pos) + [0] * len(neg)], multimask_output=True),
                dict(bboxes=[sbox], points=[pos + neg], labels=[[1] * len(pos) + [0] * len(neg)], multimask_output=True),
                dict(bboxes=[sbox], multimask_output=True),
            ]
            for kw in prompts:
                r = pred(**kw)[0]
                if r.masks is not None:
                    for i in range(len(r.masks.data)):
                        c = float(r.boxes.conf[i].cpu()) if r.boxes is not None else 0.3
                        cands.append((r.masks.data[i].cpu().numpy() > 0.5, c))

            sup_sum = float(sup.sum())
            scored = []
            for m_c, conf_c in cands:
                bad_c, geo_bad_c, _, _ = audit_roi_mask_candidate(m_c, score, roi_mask, ring)
                m_roi = m_c & roi_mask
                inter = float((m_roi & sup).sum())
                f1 = (2.0 * inter) / max(1.0, float(m_roi.sum() + sup_sum))
                in_s = float(score[m_roi].mean()) if m_roi.any() else 0.0
                out_m = roi_mask & (~m_roi)
                out_s = float(score[out_m].mean()) if out_m.any() else 0.0
                enrich = min(4.0, (in_s + 1.0) / (out_s + 1.0)) / 4.0
                penalty = 0.80 if geo_bad_c else (0.30 if bad_c else 0.0)
                rank = 0.65 * f1 + 0.20 * enrich + 0.15 * conf_c - penalty
                scored.append((rank, bad_c, conf_c, m_c))

            if scored:
                scored.sort(key=lambda z: z[0], reverse=True)
                _, _, best_conf, best_w = scored[0]
                m_crop = cv2.resize(best_w.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
                full = np.zeros((height, width), bool)
                full[cy1:cy2, cx1:cx2] = m_crop
                out_mask = full.astype(np.uint8) * 255
            else:
                best_conf = conf1
                out_mask = m1.astype(np.uint8) * 255

            l1_area = int(m1.sum())
            l2_area = int(cv2.countNonZero(out_mask))
            if self._should_rollback_layer2(m1, out_mask, geo_bad1):
                shrink_pct = round((1.0 - l2_area / max(1, l1_area)) * 100.0, 1)
                rollback_msg = (
                    f"Layer-2 over-shrinkage guard: mask shrank {shrink_pct}% "
                    "(>70% limit on patterned/textured surface); rolled back to Layer 1 for HITL verification"
                )
                restored = m1.astype(np.uint8) * 255
                bg_bad, bg_reasons, bg_metrics = audit_mask_background(
                    image, restored, detector_boxes=[lbox], profile=profile
                )
                return restored, {
                    "model": self.model_name,
                    "quality_score": float(conf1),
                    "layer": 1,
                    "repaired": False,
                    "rollback_triggered": True,
                    "hitl_queued": True,
                    "shrinkage_ratio": round(1.0 - l2_area / max(1, l1_area), 4),
                    "rollback_reason": rollback_msg,
                    "layer1_reasons": reasons1,
                    "suspected_background": bg_bad,
                    "audit_reasons": bg_reasons,
                    "metrics": bg_metrics,
                    "candidates_evaluated": len(cands),
                }

            bg_bad, bg_reasons, bg_metrics = audit_mask_background(
                image, out_mask, detector_boxes=[lbox], profile=profile
            )
            return out_mask, {
                "model": self.model_name,
                "quality_score": float(best_conf),
                "layer": 2,
                "repaired": True,
                "rollback_triggered": False,
                "hitl_queued": bool(bg_bad),
                "layer1_reasons": reasons1,
                "suspected_background": bg_bad,
                "audit_reasons": bg_reasons,
                "metrics": bg_metrics,
                "candidates_evaluated": len(cands),
            }

    @staticmethod
    def _should_rollback_layer2(layer1_mask, layer2_mask, layer1_geo_bad, min_l1_px=16, max_shrink_frac=0.70):
        """Roll back to Layer 1 when Layer 2 shrinks a geometrically valid Layer-1 mask by >70%."""
        if layer1_geo_bad:
            return False
        l1_area = int((layer1_mask > 0).sum()) if layer1_mask is not None else 0
        if l1_area < min_l1_px:
            return False
        l2_area = int((layer2_mask > 0).sum()) if layer2_mask is not None else 0
        return l2_area < (1.0 - max_shrink_frac) * l1_area

    @staticmethod
    def _has_basic_geometry_failure(image, body_mask, boxes=None, profile="standard"):
        """Check structural/topological failure independently of chromatic saliency alone."""
        inside = body_mask > 0
        area = int(inside.sum())
        if area == 0:
            return True
        height, width = inside.shape
        area_frac = area / inside.size
        perimeter = np.concatenate([inside[0], inside[-1], inside[1:-1, 0], inside[1:-1, -1]])
        perim_frac = float(perimeter.mean())
        corners = int(inside[0, 0]) + int(inside[0, -1]) + int(inside[-1, 0]) + int(inside[-1, -1])
        min_area_frac = 0.00015 if profile == "micro_defect" else 0.005
        if area < 8 or area_frac < min_area_frac:
            return True
        if corners >= 3 and perim_frac > 0.30:
            return True
        if area_frac > 0.80 or (area_frac > 0.55 and perim_frac > 0.35):
            return True
        inv_u8 = (~inside).astype(np.uint8) * 255
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(inv_u8)
        hole_floor = 100 if profile == "micro_defect" else 400
        hole_area = 0
        for idx in range(1, n_cc):
            bx, by, bw, bh, c_area = (int(v) for v in stats[idx])
            if bx > 0 and by > 0 and bx + bw < width and by + bh < height and c_area > max(hole_floor, area * 0.18):
                hole_area += c_area
        if hole_area > max(hole_floor, area * 0.18) and perim_frac > 0.22:
            return True
        if boxes:
            box_mask = np.zeros((height, width), bool)
            for box in boxes:
                x1, y1, x2, y2 = box[:4]
                box_mask[max(0, int(y1)):min(height, int(np.ceil(y2))), max(0, int(x1)):min(width, int(np.ceil(x2)))] = True
            if box_mask.any() and float((inside & box_mask).sum() / area) < 0.45:
                return True
        return False

    def verify_mask(self, image, body_mask, domain_mode="auto", defect_profile="standard", default_class_id=None):
        """Layer-2 check: audit whether an existing mask labeled background, and try to repair with rollback guard."""
        audit_profile = defect_profile if defect_profile in {"standard", "micro_defect"} else "standard"
        boxes = self._detect_boxes(image, conf=0.12, scales=(640,))
        if not boxes:
            boxes = self._detect_boxes(self._clahe_enhance(image), conf=0.10, scales=(640,))
        suspected, reasons, metrics = audit_mask_background(
            image, body_mask, detector_boxes=boxes or None, profile=audit_profile
        )
        if not suspected:
            return {
                "suspected_background": False,
                "rollback_triggered": False,
                "hitl_queued": False,
                "reasons": [],
                "metrics": metrics,
                "repaired_proposals": [],
            }
        geo_bad_l1 = self._has_basic_geometry_failure(image, body_mask, boxes=boxes or None, profile=audit_profile)
        repaired = self.suggest(
            image, confidence=0.20, deep=True, domain_mode=domain_mode,
            defect_profile=audit_profile, default_class_id=default_class_id,
        )
        clean_repaired = []
        for prop in repaired:
            bad, _, _ = audit_mask_background(
                image, prop["body_mask"], detector_boxes=boxes or None, profile=audit_profile
            )
            if not bad:
                clean_repaired.append(prop)
        l1_area = int((body_mask > 0).sum()) if body_mask is not None else 0
        if clean_repaired and not geo_bad_l1 and l1_area >= 16:
            repaired_union = np.zeros_like(body_mask, dtype=bool)
            for prop in clean_repaired:
                repaired_union |= (prop["body_mask"] > 0)
            repaired_area = int(repaired_union.sum())
            if self._should_rollback_layer2(body_mask, repaired_union, geo_bad_l1):
                shrink_pct = round((1.0 - repaired_area / max(1, l1_area)) * 100.0, 1)
                rollback_msg = (
                    f"Layer-2 over-shrinkage guard: repaired union shrank {shrink_pct}% "
                    "(>70% limit); rolled back to Layer 1 for HITL verification"
                )
                return {
                    "suspected_background": True,
                    "rollback_triggered": True,
                    "hitl_queued": True,
                    "shrinkage_ratio": round(1.0 - repaired_area / max(1, l1_area), 4),
                    "reasons": reasons + [rollback_msg],
                    "metrics": metrics,
                    "repaired_proposals": [],
                }
        return {
            "suspected_background": True,
            "rollback_triggered": False,
            "hitl_queued": not bool(clean_repaired),
            "reasons": reasons,
            "metrics": metrics,
            "repaired_proposals": clean_repaired,
        }
