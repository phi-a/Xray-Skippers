import os, sys, re, types
from datetime import datetime
from pathlib import Path
import importlib

# Ensure parent directory is on path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# === Data Root Discovery ===
FORMSPATH = Path(__file__).resolve().parents[2]
LOCAL_DATA = FORMSPATH / "data"

# Google Drive locations
GDRIVE_WIN = Path(r"G:/My Drive/DarkNESS/data")
GDRIVE_WSL = Path("/mnt/g/My Drive/DarkNESS/data")

# Environment override
ENV_DATA = os.getenv("DARKNESS_DATA_ROOT")

_candidates = [Path(ENV_DATA)] if ENV_DATA else []
_candidates += [GDRIVE_WIN, GDRIVE_WSL, LOCAL_DATA]

DATA_ROOT = next((p for p in _candidates if p.exists()), LOCAL_DATA)

# === Sensor Regions ===
RegLotemr1300 = {
    'xaa': (8, 537), 'yaa': (0, 1278),
    'xos': (538, 700), 'yos': (0, 1278),
}

RegI002r1300 = {
    'xaa': (8, 537), 'yaa': (0, 639),
    'xos': (538, 700), 'yos': (0, 650),
}

RegI002r100 = {
    'xaa': (8, 537), 'yaa': (0, 100),
    'xos': (538, 700), 'yos': (0, 100)
}

# === Helper Functions ===
def DataByDate(folder, start=None, end=None, patterns=("*.fz",), verbose=True):
    """
    Filter files by date token (e.g., 2025AUG04T20).
    
    Parameters
    ----------
    folder : Path or str
    start, end : None | datetime | 'YYYY-MM-DD' | 'YYYY-MM-DDTHH:MM:SS'
    patterns : tuple of glob patterns
    verbose : bool
    
    Returns
    -------
    list of Path
    """
    folder = Path(folder)
    
    def parse_dt(s):
        if s is None or isinstance(s, datetime):
            return s
        s = s.strip()
        if "T" not in s:
            s += "T00:00"
        return datetime.fromisoformat(s)
    
    start_dt = parse_dt(start)
    end_dt = parse_dt(end)
    
    DATE_RE = re.compile(r'(?P<Y>\d{4})(?P<MON>[A-Z]{3})(?P<D>\d{2})T(?P<H>\d{2})')
    MONTHS = {"JAN":1,"FEB":2,"MAR":3,"APR":4,"MAY":5,"JUN":6,
              "JUL":7,"AUG":8,"SEP":9,"OCT":10,"NOV":11,"DEC":12}
    
    def dt_from_name(name):
        m = DATE_RE.search(name.upper())
        if not m:
            return None
        mon = MONTHS.get(m.group("MON"))
        if not mon:
            return None
        return datetime(int(m.group("Y")), mon, int(m.group("D")), int(m.group("H")))
    
    candidates = []
    for pat in patterns:
        candidates.extend(folder.glob(pat))
    
    kept, skipped = [], []
    for p in sorted(set(candidates)):
        dt = dt_from_name(p.name)
        if dt is None:
            skipped.append((p, "no date"))
            continue
        if start_dt and dt < start_dt:
            skipped.append((p, f"< {start_dt.date()}"))
            continue
        if end_dt and dt > end_dt:
            skipped.append((p, f"> {end_dt.date()}"))
            continue
        kept.append(p)
    
    if verbose:
        if skipped:
            print(f"[info] Skipped {len(skipped)} files")
        print(f"[info] Using {len(kept)} files")
    
    return kept


class DatasetConfig:
    """
    Configuration for X-ray analysis datasets.
    
    Usage
    -----
    cfg = DatasetConfig(
        name="I002_r1300A1",
        dataset_name="I002",  # folder name
        data_root=DATA_ROOT,
        aa=((8, 536), (0, 639)),
        os=((537, 700), (0, 639)),
        nsamp=10,
        amp=1
    )
    """
    
    def __init__(self, name: str, **overrides):
        self.name = name
        self.cfg = self._load_config(overrides)
    
    def _load_config(self, overrides):
        # Load defaults
        try:
            settings = importlib.import_module("src.config.settings")
        except ModuleNotFoundError:
            settings = types.SimpleNamespace()
        
        combined = types.SimpleNamespace()
        
        # Copy defaults
        for key in dir(settings):
            if not key.startswith("__"):
                setattr(combined, key, getattr(settings, key))
        
        # Apply overrides
        for key, val in overrides.items():
            setattr(combined, key, val)
        
        # Extract base dataset name (e.g., "I002" from "I002_r1300A1")
        if not hasattr(combined, "dataset_name"):
            base = self.name.split('_')[0] if '_' in self.name else self.name
            combined.dataset_name = overrides.get("dataset_name", base)
        
        if not hasattr(combined, "data_root"):
            combined.data_root = DATA_ROOT
        
        return combined
    
    def processed_path(self, filename=None):
        """
        Generate path: data_root/dataset_name/processed/filename
        
        If filename is None, uses "{self.name}.npy"
        """
        base = Path(self.cfg.data_root) / self.cfg.dataset_name / "processed"
        base.mkdir(parents=True, exist_ok=True)
        
        if filename is None:
            filename = f"{self.name}.npy"
        
        return str(base / filename)
    
    def get(self, name, default=None):
        return getattr(self.cfg, name, default)
    
    def __getattr__(self, item):
        return getattr(self.cfg, item)
    
    def __repr__(self):
        return f"DatasetConfig(name={self.name!r}, dataset_name={self.cfg.dataset_name!r})"