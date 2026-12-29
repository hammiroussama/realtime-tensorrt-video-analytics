import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from video_analytics.benchmarking import percentile, summarize_latencies


class BenchmarkingTests(unittest.TestCase):
    def test_percentile_interpolates(self):
        self.assertAlmostEqual(percentile([1, 2, 3, 4, 5], 50), 3.0)
        self.assertAlmostEqual(percentile([1, 2, 3, 4, 5], 95), 4.8)

    def test_summary_reports_latency_and_throughput(self):
        result = summarize_latencies([10, 20, 30])
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["median_ms"], 20)
        self.assertAlmostEqual(result["throughput_fps"], 50.0)

    def test_invalid_latency_is_rejected(self):
        with self.assertRaises(ValueError):
            summarize_latencies([10, 0, 20])


if __name__ == "__main__":
    unittest.main()
