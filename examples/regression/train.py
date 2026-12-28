import json
import os
import time
from pathlib import Path

xs = [i / 100 for i in range(-100, 101)]
weight = 0
for epoch in range(12):
    weight -= sum((weight * x - 3 * x) * x for x in xs) / len(xs)
    print(f"epoch {epoch+1:02d}  weight={weight:.4f}")
    time.sleep(0.25)
output = Path(os.environ["FORGE_OUTPUT"])
(output / "model.json").write_text(json.dumps({"weight": weight}))
