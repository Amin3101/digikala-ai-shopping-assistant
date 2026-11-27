import ast
import datetime
import re
import unittest
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "Final_Merged_Project.ipynb"
notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)

# Execute only the pure preprocessing-helper cells; no CSV, DuckDB or Parquet work is run here.
namespace = {
    "ast": ast,
    "datetime": datetime,
    "np": np,
    "pd": pd,
    "re": re,
}
exec(notebook.cells[9].source, namespace)
exec(notebook.cells[11].source, namespace)


class PreprocessingHelperTests(unittest.TestCase):
    def test_persian_normalisation(self):
        result = namespace["normalize_persian_series"](
            pd.Series(["ي ك ۱۲۳", "نمی‌خواهم"])
        ).fillna("<NA>").tolist()
        self.assertEqual(result, ["ی ک 123", "نمی‌خواهم"])

    def test_recommendation_label_normalisation(self):
        result = namespace["normalize_recommendation_status"](
            pd.Series(["Not Recommended", "no idea", "recommended", None])
        ).fillna("<NA>").tolist()
        self.assertEqual(
            result,
            ["not_recommended", "no_idea", "recommended", "<NA>"],
        )

    def test_aspects_list_and_dict_flattening(self):
        self.assertEqual(
            namespace["aspect_to_text"]("['کیفیت خوب', 'قیمت مناسب']"),
            "کیفیت خوب، قیمت مناسب",
        )
        self.assertEqual(
            namespace["aspect_to_text"]("{'0': 'اول', '1': 'دوم'}"),
            "اول، دوم",
        )

    def test_jalali_date_conversion(self):
        y, m, d = namespace["extract_jalali_parts"](
            pd.Series(["23 شهریور 1402", "1402/06/23", "23/06/1402", "bad"])
        )
        converted = namespace["jalali_parts_to_gregorian"](y, m, d)
        self.assertEqual(
            converted.iloc[:3].dt.strftime("%Y-%m-%d").tolist(),
            ["2023-09-14", "2023-09-14", "2023-09-14"],
        )
        self.assertTrue(pd.isna(converted.iloc[3]))
        self.assertTrue(pd.isna(namespace["jalali_to_gregorian"](1402, 12, 30)))

    def test_comment_preprocessing_score_flags_and_text(self):
        sample = pd.DataFrame({
            "id": [1, 2],
            "title": ["عنوان", None],
            "body": ["متن نظر", "نظر دوم"],
            "created_at": ["23 شهریور 1402", "1402/06/23"],
            "rate": [0.0, 2500.0],
            "recommendation_status": ["recommended", "not_recommended"],
            "is_buyer": [True, True],
            "product_id": [100, 100],
            "advantages": ["['مزیت']", None],
            "disadvantages": [None, "['عیب']"],
            "likes": [0, 2],
            "dislikes": [0, 1],
            "seller_title": ["فروشنده", "فروشنده"],
            "seller_code": ["A1", "A1"],
            "true_to_size_rate": [np.nan, np.nan],
        })
        cleaned = namespace["preprocess_comments_chunk"](sample)
        self.assertEqual(cleaned.loc[0, "review_text"], "عنوان متن نظر")
        self.assertFalse(bool(cleaned.loc[0, "rate_out_of_range"]))
        self.assertTrue(bool(cleaned.loc[1, "rate_out_of_range"]))
        self.assertEqual(cleaned.loc[0, "advantages_text"], "مزیت")
        self.assertEqual(cleaned.loc[1, "disadvantages_text"], "عیب")
        self.assertEqual(str(cleaned.loc[0, "created_at_gregorian"].date()), "2023-09-14")


if __name__ == "__main__":
    unittest.main()
