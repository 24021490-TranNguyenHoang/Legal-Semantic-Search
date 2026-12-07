"""Regression tests for mode isolation and the Qdrant binding boundary."""
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

from .api import TT38_PDF, TT38_PDF_SHA256, app
from .backend import DemoError, RERANK_DEPTH, Service, checked_archive
from .query import classify
from .smoke import request
from .vector_store import DIM, QdrantScores, VectorStoreError


class ModeTests(TestCase):
    def test_gazette_pdf_is_inline_and_bound_to_source(self):
        from hashlib import sha256

        client = TestClient(app)
        route = "/sources/tt38-cong-bao.pdf"
        response = client.get(route)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/pdf")
        self.assertTrue(response.headers["content-disposition"].startswith("inline;"))
        self.assertEqual(sha256(response.content).hexdigest(), TT38_PDF_SHA256)
        with patch("v6_demo.api.TT38_PDF_SHA256", "0" * 64):
            self.assertEqual(client.get(route).status_code, 409)
        with patch("v6_demo.api.TT38_PDF", TT38_PDF.with_name("missing-source.pdf")):
            self.assertEqual(client.get(route).status_code, 404)

    def test_dense_failure_preserves_bm25_and_original_error(self):
        service = Service()
        with patch.object(service, "start", side_effect=[("BM25",), DemoError("pinned encoder unavailable")]) as start:
            self.assertEqual(service.ensure("bm25"), ("BM25",))
            for _ in range(2):
                with self.assertRaisesRegex(DemoError, "pinned encoder unavailable"):
                    service.ensure("dense")
            self.assertEqual(start.call_count, 2)
            self.assertEqual(service.ensure("bm25"), ("BM25",))
            self.assertEqual(service.status()["modes"]["bm25"]["phase"], "ready")

    def test_rerank_off_by_default(self):
        with patch.dict("os.environ", {"VTLS_ENABLE_RERANK": "0"}):
            service = Service()
        with self.assertRaisesRegex(DemoError, "VTLS_ENABLE_RERANK"):
            service.ensure("hybrid_rerank")
        self.assertEqual(service.status()["modes"]["hybrid_rerank"]["phase"], "disabled")

    def test_reranker_receives_rrf_prefix_and_preserves_tail(self):
        service = Service()
        service.resources["bm25"] = (object(), {})
        hybrid = Mock()
        hits = [{"record_id": f"fixture-{rank}", "rank": rank} for rank in range(1, 21)]
        hybrid.search_hybrid_rrf.return_value = {
            "results": hits, "rrf_top_pool": hits, "timings_ms": {},
        }
        reversed_prefix = [{**hit, "rank": rank} for rank, hit in
                           enumerate(reversed(hits[:RERANK_DEPTH]), 1)]
        hybrid.rerank_rrf_candidates.return_value = {"results": reversed_prefix, "rerank_only_ms": 1}
        resource = (hybrid, object(), object(), object())
        self.assertEqual(service.rank("hybrid", resource, "fixture", 20)["results"], hits)
        hybrid.rerank_rrf_candidates.assert_not_called()
        answer = service.rank("hybrid_rerank", resource, "fixture", 20)
        self.assertEqual(hybrid.rerank_rrf_candidates.call_args.args[-1], hits[:RERANK_DEPTH])
        self.assertEqual(answer["results"], reversed_prefix + hits[RERANK_DEPTH:])
        query = "Ô tô vượt đèn đỏ bị phạt bao nhiêu?"
        with patch("v6_demo.backend.condition_rank.rerank", return_value={
            "results": hits[:3], "condition_policy": {"policy": "fixture"},
        }) as conditions:
            answer = service.rank("hybrid_rerank", resource, query, 3, prefer_conditions=True)
        self.assertEqual(conditions.call_args.args[:2], (query, reversed_prefix + hits[RERANK_DEPTH:]))
        self.assertEqual(answer["ranking"]["policy"], "fixture")
        self.assertEqual(answer["results"], hits[:3])

    def test_explicit_demo_guards(self):
        self.assertEqual(classify("  ")[1], "empty")
        self.assertEqual(classify("Cách làm bánh bông lan?")[1], "out_of_scope")
        self.assertEqual(classify("sử dụng xe độ chế tham gia giao thông thì bị gì")[1], "clarify")
        self.assertEqual(classify("Xe độ chế đã đăng ký nhưng đổi kết cấu?")[1], "search")

    def test_archive_rejects_missing_or_bad_bytes_for_each_mode(self):
        with TemporaryDirectory() as temp:
            bad = Path(temp) / "bad.zip"
            for kind in ("bm25", "hybrid"):
                with self.assertRaisesRegex(DemoError, "Thiếu gói"):
                    checked_archive(bad, kind)
            bad.write_bytes(b"bad test input")
            for kind in ("bm25", "hybrid"):
                with self.assertRaisesRegex(DemoError, "SHA-256 ZIP"):
                    checked_archive(bad, kind)

    def test_http_shell_and_readiness_with_missing_package(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        with TemporaryDirectory() as temp:
            env = dict(os.environ, VTLS_BM25_ZIP=str(Path(temp) / "missing.zip"), VTLS_DEMO_RUNTIME=temp)
            command = [sys.executable, "-B", "-m", "uvicorn", "v6_demo.api:app", "--host", "127.0.0.1",
                       "--port", str(port)]
            process = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                for _ in range(60):
                    try:
                        shell = request(url, "/")
                        break
                    except OSError:
                        if process.poll() is not None:
                            raise
                        sleep(.1)
                else:
                    self.fail("Loopback smoke server did not start")
                self.assertEqual(shell["http"], 200)
                self.assertTrue(shell["body"]["has_form"])
                self.assertEqual(request(url, "/api/ready?mode=bm25")["http"], 503)
                error = request(url, "/api/load/bm25", {})
                self.assertEqual(error["http"], 503)
                self.assertIn("Thiếu gói", error["body"]["detail"]["message"])
                self.assertNotIn("results", error["body"])
            finally:
                process.terminate()
                process.wait(timeout=10)


class VectorTests(TestCase):
    def test_reads_score_in_index_order_and_rejects_bad_binding(self):
        keys = ("record_type", "unit_id", "content_sha256", "payload_sha256", "row_vector_sha256")
        rows = [{**dict.fromkeys(keys, "fixture"), "internal_doc_id": i, "record_id": f"fixture-{i}"}
                for i in (0, 1)]
        vectors = np.eye(DIM, dtype=np.float32)[:2]
        store = QdrantScores("http://127.0.0.1:16333", rows, vectors)
        a, b = list(store.payloads)
        hits = [{"id": b, "payload": store.payloads[b], "score": 1.0},
                {"id": a, "payload": store.payloads[a], "score": 0.0}]
        with patch.object(store, "request", return_value={"points": hits}) as request:
            self.assertEqual((store @ vectors[1]).tolist(), [0., 1.])
            self.assertTrue(request.call_args.args[1]["params"]["exact"])
            for invalid in ([hits[0], hits[0]], hits[:1],
                            [{**hits[0], "payload": {**hits[0]["payload"], "record_id": "other"}}, hits[1]]):
                request.return_value = {"points": invalid}
                with self.assertRaises(VectorStoreError):
                    store @ vectors[1]
