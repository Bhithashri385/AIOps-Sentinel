import unittest
import numpy as np
from fastapi.testclient import TestClient
from app import app
from drift import compare

class UpgradeTests(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
    def test_real_metrics(self):
        r=self.client.get("/real-metrics")
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["rows"],4032)
    def test_real_forecast(self):
        r=self.client.post("/real-forecast",json={"cpu_history":[.13]*12})
        self.assertEqual(r.status_code,200)
        self.assertTrue(0<=r.json()["next_cpu_pct"]<=100)
    def test_real_forecast_invalid(self):
        self.assertEqual(self.client.post("/real-forecast",json={"cpu_history":[101]*12}).status_code,422)
    def test_drift_no_change(self):
        x=np.linspace(0,100,100)
        self.assertEqual(compare(x,x)["ks_distance"],0)
        self.assertFalse(compare(x,x)["drift_flag"])
    def test_drift_shift(self):
        self.assertTrue(compare([.13]*30,[50]*30)["drift_flag"])
    def test_drift_api(self):
        r=self.client.post("/drift",json={"cpu_window":[30]*30})
        self.assertEqual(r.status_code,200)
        self.assertTrue(r.json()["drift_flag"])
    def test_drift_invalid(self):
        self.assertEqual(self.client.post("/drift",json={"cpu_window":[10]*5}).status_code,422)
if __name__=="__main__":
    unittest.main()
