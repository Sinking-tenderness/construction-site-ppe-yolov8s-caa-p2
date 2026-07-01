# Figure QA

- Core conclusion: CAA improves overall accuracy; P2 improves small-object AP/AR; localization fine-tuning improves AP75; TensorRT accelerates inference with a measurable accuracy trade-off.
- Archetype: quantitative grid.
- Backend: Python/matplotlib only.
- Final width: 183 mm-equivalent double-column figures.
- Exports: editable SVG, PDF, 600 DPI PNG and LZW-compressed TIFF.
- Font: Arial-compatible sans-serif; SVG text remains editable.
- Color: consistent method colors across panels; signed deltas additionally encoded by numeric labels.
- Statistics: one seed (88), so no error bars or significance claims are shown.
- Source traceability: every plotted value is exported under `source_data/`.
- Dataset disclosure: train/validation/test = 2605/114/82 images; test = 760 instances.
- Reviewer risk: single-seed variability is unknown; TensorRT results are tied to the tested GPU/runtime; AP-small uses COCO area thresholds.
