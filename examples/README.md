# Synthetic Industrial Mask Examples (MIT-Licensed)

Original 400x400 binary PNG fixtures mimicking the three core failure/success modes analysed in PaperV13:
1. `clean_defect_mask.png` — compact defect inside prompt box
2. `bg_flood_mask.png` — coarse-box background flooding (`inside_frac` drop)
3. `fragmented_mask.png` — fragmented speckled noise (`n_cc` high, `solidity` low)

Run live T1-L quality scoring:

```bash
python scripts/demo_t1l_scorer.py --example
```
