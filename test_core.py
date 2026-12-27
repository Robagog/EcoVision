import unittest
import pandas as pd
from core import analyze, evaluate, export, taxon


class Checks(unittest.TestCase):
    def test_taxon(self):
        self.assertEqual(taxon("a;b;c;Canis latrans;coyote"), "coyote")

    def test_unknown(self):
        self.assertEqual(taxon(""), "unknown")

    def test_lost_response(self):
        df, boxes = analyze([], {"absent.jpg": dict(source="", hour="", truth="empty")})
        self.assertEqual(df.iloc[0].status, "Ошибка")
        self.assertEqual(sum(evaluate(df).values()), 0)
        self.assertEqual(boxes["absent.jpg"], [])

    def test_csv(self):
        data = export(pd.DataFrame({"source": ["=1+2"]}))
        self.assertIn("'=1+2", data.decode("utf-8-sig"))
