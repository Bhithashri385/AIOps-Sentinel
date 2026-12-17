import unittest
from fastapi.testclient import TestClient
from app import app

class APITest(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
    def test_dashboard(self):
        self.assertIn("AIOps Sentinel", self.client.get("/").text)
    def test_health(self):
        self.assertTrue(self.client.get("/health").json()["model_available"])
    def test_predict(self):
        response=self.client.post("/predict",json={"cpu_pct":65,"memory_pct":60,"disk_busy_pct":27,"network_mbps":30})
        self.assertEqual(response.status_code,200)
        self.assertIn("anomaly_flag",response.json())
        self.assertTrue(0<=response.json()["synthetic_fault_probability"]<=1)
    def test_forecast(self):
        response=self.client.post("/forecast",json={"cpu_history":[20,25,32,33,37,38]})
        self.assertEqual(response.status_code,200)
        self.assertTrue(0<=response.json()["next_cpu_pct"]<=100)
    def test_invalid(self):
        self.assertEqual(self.client.post("/predict",json={"cpu_pct":120}).status_code,422)
        self.assertEqual(self.client.post("/forecast",json={"cpu_history":[200]*6}).status_code,422)
    def test_metrics(self):
        self.assertEqual(self.client.get("/metrics").json()["test_rows"],600)
    def test_live(self):
        self.assertIn("cpu_pct",self.client.get("/live").json())

if __name__=="__main__":
    unittest.main()
