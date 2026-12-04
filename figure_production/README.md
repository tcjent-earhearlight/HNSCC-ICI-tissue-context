# Production layout for Figures 1 and 5

The submitted figures retained the original single-line panel headings. The final production step enlarged the numbers at risk, added a second visual encoding for groups and models, and distinguished ROC lines without changing their underlying paths or reported estimates.

```sh
python layout.py ORIGINAL_TIFF_ARCHIVE MATCHED_SOURCE_DIRECTORY
```

Requires NumPy, SciPy, Pillow, pypdf, reportlab and Poppler's pdftoppm on PATH. The two inputs are the original six-TIFF submission archive and its matching directory containing PDF_vector and TIFF_upload. The script checks that corresponding TIFFs are byte-identical before making incremental changes. Original artwork is not distributed with this code. This step is optional and is independent of inference. See the revision figure script for Figure S9 and image-source attribution.

