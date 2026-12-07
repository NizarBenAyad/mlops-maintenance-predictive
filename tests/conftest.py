import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="tests-mlops-"))
os.environ["PREDICTIONS_LOG"] = str(_TMP / "predictions.jsonl")
os.environ["FEEDBACK_LOG"] = str(_TMP / "feedback.jsonl")