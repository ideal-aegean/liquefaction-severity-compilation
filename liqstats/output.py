"""Writing tables and the numbers quoted in the text."""
import pandas as pd

from .data import RESULTS


def write_table(df, name):
    """results/<name>.csv. The paper's tables (Table*) are written as printed,
    counts with thousands separators (1,217); figure data stay plain."""
    if name.startswith("Table"):
        df = df.copy()
        for c in df.columns:
            if pd.api.types.is_integer_dtype(df[c]):
                df[c] = df[c].map("{:,}".format)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f"{name}.csv", index=False)
    print(f"  {name}.csv written")


class TextNumbers:
    """Numbers quoted in the text but shown in no table, written to
    results/text_<section>.csv as (quantity, value) rows."""

    def __init__(self, section):
        self.section = section
        self.rows = []

    def add(self, quantity, value):
        self.rows.append({"quantity": quantity, "value": value})

    def write(self):
        write_table(pd.DataFrame(self.rows), f"text_{self.section}")
