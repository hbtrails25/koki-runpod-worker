import os
import unittest

os.environ["KOKI_ALLOWED_HOST"] = "koki.ntekcache.com"

import handler


class HandlerTests(unittest.TestCase):
    def test_health_does_not_load_model(self):
        result = handler.handler({"input": {"action": "health"}})
        self.assertTrue(result["ok"])
        self.assertEqual(result["worker_version"], "0.8.1")
        self.assertIsNone(handler._model)

    def test_parse_fenced_json(self):
        self.assertEqual(handler.parse_json_object('```json\n{"ok":true}\n```'), {"ok": True})

    def test_parse_common_json_damage(self):
        self.assertEqual(handler.parse_json_object("<think>draft</think>{'ok': True,}"), {"ok": True})

    def test_parse_product_array(self):
        self.assertEqual(handler.parse_json_object('[{"product_name":"Widget"}]')["items"][0]["product_name"], "Widget")

    def test_payload_rejects_wrong_host(self):
        with self.assertRaises(ValueError):
            handler.validate_payload(
                {
                    "job_id": 1,
                    "lease_token": "a" * 64,
                    "job_type": "mixed",
                    "prompt": "test",
                    "image_url": "https://example.com/image.jpg",
                    "enrich_url": "https://example.com/enrich",
                    "complete_url": "https://example.com/complete",
                    "fail_url": "https://example.com/fail",
                }
            )

    def test_payload_accepts_only_one_koki_host(self):
        payload = handler.validate_payload(
            {
                "job_id": 7,
                "lease_token": "b" * 64,
                "job_type": "mixed",
                "prompt": "Return JSON.",
                "image_url": "https://koki.ntekcache.com/api/runpod/image.php?id=7",
                "enrich_url": "https://koki.ntekcache.com/api/runpod/enrich.php",
                "complete_url": "https://koki.ntekcache.com/api/runpod/complete.php",
                "fail_url": "https://koki.ntekcache.com/api/runpod/fail.php",
                "max_items": 99,
            }
        )
        self.assertEqual(payload["job_id"], 7)
        self.assertEqual(payload["max_items"], 30)

    def test_mixed_result_is_bounded_and_reviewed(self):
        result = handler.normalize_result(
            {
                "items": [
                    {"product_name": "Widget", "confidence": 2, "quantity": 0, "bbox": [-1, 0.2, 2, 0.9]},
                    {"confidence": 0.9, "quantity": 1, "bbox": "bad"},
                ]
            },
            "mixed",
            1,
        )
        self.assertEqual(len(result["items"]), 1)
        self.assertEqual(result["items"][0]["confidence"], 1.0)
        self.assertEqual(result["items"][0]["quantity"], 1)
        self.assertEqual(result["items"][0]["bbox"], [0.0, 0.2, 1.0, 0.9])

    def test_mixed_alias_and_bad_numbers_are_recovered(self):
        result = handler.normalize_result(
            {"products": [{"product_name": "Widget", "confidence": "unknown", "quantity": "many"}]},
            "mixed",
            2,
        )
        self.assertEqual(result["items"][0]["confidence"], 0.0)
        self.assertEqual(result["items"][0]["quantity"], 1)

    def test_repair_prompt_is_strict_and_bounded(self):
        prompt = handler.repair_prompt("broken", "mixed", 4)
        self.assertIn("valid minified JSON", prompt)
        self.assertIn("at most 4 item", prompt)

    def test_enrichment_prompt_is_evidence_limited(self):
        prompt = handler.build_prompt(
            "Inspect the image.",
            ["012345678905"],
            "VISIBLE LABEL",
            {"lookups": [{"title": "Catalog match"}], "verified_examples": [{"title": "Approved example"}]},
        )
        self.assertIn("Supporting context", prompt)
        self.assertIn("Never copy an identity", prompt)


if __name__ == "__main__":
    unittest.main()
