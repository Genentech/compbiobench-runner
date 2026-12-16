import json
import unittest

from benchmark.providers.codex import CodexProvider


class CodexProviderTests(unittest.TestCase):
    def setUp(self):
        self.provider = CodexProvider()

    def test_gpt_5_6_sol_pricing_is_configured_without_gpt_5_5(self):
        pricing = self.provider.get_model_pricing("gpt-5.6-sol")

        self.assertEqual(pricing["input_usd_per_1m"], 5.00)
        self.assertEqual(pricing["cached_input_usd_per_1m"], 0.50)
        self.assertEqual(pricing["cache_write_input_usd_per_1m"], 6.25)
        self.assertEqual(pricing["output_usd_per_1m"], 30.00)
        self.assertNotIn("gpt-5.5", self.provider.model_pricing)

    def test_cost_classifies_cache_reads_and_writes_within_total_input(self):
        cost = self.provider.calculate_cost_with_cache(
            input_tokens=1_000,
            cached_input_tokens=200,
            cache_write_input_tokens=300,
            output_tokens=100,
            model="gpt-5.6-sol",
        )

        self.assertEqual(cost, 0.007475)

    def test_cost_rejects_cache_subtypes_exceeding_total_input(self):
        with self.assertRaisesRegex(ValueError, "cannot exceed total input tokens"):
            self.provider.calculate_cost_with_cache(
                input_tokens=1_000,
                cached_input_tokens=800,
                cache_write_input_tokens=300,
                output_tokens=100,
                model="gpt-5.6-sol",
            )

    def test_gpt_5_4_archived_run_cost_is_unchanged(self):
        cost = self.provider.calculate_cost_with_cache(
            input_tokens=43_031_095,
            cached_input_tokens=41_812_608,
            output_tokens=232_152,
            model="gpt-5.4",
        )

        self.assertEqual(cost, 16.981649)

    def test_parse_output_captures_new_codex_usage_fields(self):
        stdout = "\n".join([
            json.dumps({
                "type": "item.completed",
                "item": {"type": "agent_message", "text": "OK"},
            }),
            json.dumps({
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 1_000,
                    "cached_input_tokens": 200,
                    "cache_write_input_tokens": 300,
                    "output_tokens": 100,
                    "reasoning_output_tokens": 40,
                },
            }),
        ])

        trace, usage = self.provider.parse_output(stdout, "gpt-5.6-sol")

        self.assertIn("**Codex:** OK", trace)
        self.assertEqual(usage["cache_write_input_tokens"], 300)
        self.assertEqual(usage["reasoning_output_tokens"], 40)
        self.assertEqual(usage["estimated_cost_usd"], 0.007475)
        self.assertEqual(usage["models"][0]["cache_write_input_tokens"], 300)
        self.assertEqual(usage["models"][0]["reasoning_output_tokens"], 40)

if __name__ == "__main__":
    unittest.main()
