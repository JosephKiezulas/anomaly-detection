# Data

## wifi_band_boosted.cfile

This file is the raw IQ recording used as the clean training signal across all notebooks.

| Property | Value |
|---|---|
| Format | GNU Radio complex float32 (`.cfile`) |
| Sample rate | 5 MHz |
| Signal type | WiFi (clean, no anomalies) |
| Encoding | Interleaved `float32` pairs (real, imaginary) |

### Loading

```python
import numpy as np
from pathlib import Path

z = np.fromfile(Path("wifi_band_boosted.cfile"), dtype=np.complex64)
```

### Usage in notebooks

The file is referenced via `CFILE_NAME = "wifi_band_boosted.cfile"` in the CONFIG cell of each notebook. Place the file in the same directory as the notebook, or update `BASE_DIR` to point to its location.

In Google Colab, upload it to `/content/` or mount Google Drive and update the path.

### Anomaly injection

Anomalies are never written to this file. They are injected synthetically into test-set windows at runtime inside each notebook. The file always contains only clean WiFi signal.
