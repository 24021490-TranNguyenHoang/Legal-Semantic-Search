import unittest
from fastapi.testclient import TestClient

from src.api.main import app


client = TestClient(app)


class TestSearchEnginesAPI(unittest.TestCase):
    def test_empty_query_returns_400(self):
        res = client.post("/api/v1/search", json={"query": "   ", "engine": "bm25_v6"})
        self.assertEqual(res.status_code, 400)

    def test_invalid_top_k_returns_422(self):
        res = client.post("/api/v1/search", json={"query": "vượt đèn đỏ", "top_k": 0, "engine": "bm25_v6"})
        self.assertEqual(res.status_code, 422)

    def test_bm25_v6_engine_search(self):
        res = client.post(
            "/api/v1/search",
            json={
                "query": "vượt đèn đỏ",
                "top_k": 3,
                "vehicle_type": "xe_may",
                "engine": "bm25_v6",
            },
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body.get("status"), "success")
        self.assertEqual(body.get("engine"), "bm25_v6")
        self.assertIsInstance(body.get("analysis"), dict)
        results = body.get("results") or []
        self.assertTrue(1 <= len(results) <= 3)
        for item in results:
            self.assertIn("citation_path", item)
            self.assertIn("original_text", item)
            self.assertIn("vehicle_type", item)

    def test_switch_engines_and_hybrid_search(self):
        r_v6 = client.post(
            "/api/v1/search",
            json={"query": "đi ngược chiều", "top_k": 2, "engine": "bm25_v6"},
        )
        self.assertEqual(r_v6.status_code, 200)
        self.assertEqual(r_v6.json().get("engine"), "bm25_v6")

        r_hyb = client.post(
            "/api/v1/search",
            json={
                "query": "Lái xe ô tô vượt đèn đỏ bị xử lý ra sao?",
                "top_k": 3,
                "vehicle_type": "oto",
                "engine": "hybrid",
            },
        )
        if r_hyb.status_code == 500 and "already accessed by another instance" in r_hyb.text:
            self.skipTest("qdrant_db đang bị tiến trình khác giữ lock")

        self.assertEqual(r_hyb.status_code, 200)
        body = r_hyb.json()
        self.assertEqual(body.get("status"), "success")
        self.assertEqual(body.get("engine"), "hybrid")
        results = body.get("results") or []
        self.assertTrue(1 <= len(results) <= 3)
        self.assertTrue(any(item.get("fine_amount") for item in results))


if __name__ == "__main__":
    unittest.main(verbosity=2)
