import re
import pandas as pd
from src import config as conf

# ni buat standardisasi nama kolom cm kayanya di oulad udah konsisten y,,,,
def label_norm(col: str) -> str:
    return re.sub(r"[ \-]+", "_", col.strip())

# ntar kl mau load raw data pake ini yh
def load_raw(table_name: str) -> pd.DataFrame:
    path = conf.RAW_DATA / f"{table_name}.csv"
    df = pd.read_csv(path, low_memory=False)
    df.columns = [label_norm(c) for c in df.columns]
    return df

