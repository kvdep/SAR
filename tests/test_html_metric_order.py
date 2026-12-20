import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_PATH = ROOT / "HTML Визуализация" / "код" / "html_template.py"


class HtmlMetricOrderTests(unittest.TestCase):
    def test_comparison_metrics_follow_user_priority(self):
        source = TEMPLATE_PATH.read_text(encoding="utf-8")
        start = source.index("const allMetricDefs = [")
        end = source.index("];", start)
        keys = re.findall(r"\{ key: '([^']+)'", source[start:end])

        self.assertEqual(keys, [
            "judge1_status",
            "judge1_score",
            "judge2_rmse_pct",
            "judge2_mse_ln",
            "judge1_bias_db",
            "judge1_var_ln_r",
            "judge1_psi1_target",
            "judge1_rho_s_target",
            "judge1_d_rho",
            "looks_est",
            "enl",
            "epi",
            "bias_db",
            "ratio_var",
            "moran_i",
            "ssi",
            "smpi",
            "vh_judge1_score",
            "vh_judge2_rmse_pct",
            "vh_bias_db",
            "psnr",
            "ssim",
            "time_ms",
        ])


if __name__ == "__main__":
    unittest.main()
