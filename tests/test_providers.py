import unittest
from unittest.mock import patch

from social_analysis.providers import LLMProvider, ProviderError


class RateLimited(Exception):
    status_code = 429


class FakeProvider(LLMProvider):
    name = "fake"
    model = "m"

    def __init__(self, failures=0):
        self.failures = failures
        self.calls = 0

    def _request(self, prompt):
        self.calls += 1
        if self.calls <= self.failures:
            raise RateLimited()
        return "ok"


class ThrottleTests(unittest.TestCase):
    def test_spaces_consecutive_requests(self):
        provider = FakeProvider()
        provider.min_interval = 6.0
        with patch("social_analysis.providers.time.sleep") as sleep, \
                patch("social_analysis.providers.time.monotonic", side_effect=[0, 1, 1]):
            provider.generate("a")
            provider.generate("b")
        sleep.assert_called_once()
        self.assertAlmostEqual(sleep.call_args[0][0], 5.0)

    def test_backoff_doubles_on_429_then_succeeds(self):
        provider = FakeProvider(failures=2)
        provider.min_interval = 0
        provider.backoff_base = 10
        with patch("social_analysis.providers.time.sleep") as sleep:
            self.assertEqual(provider.generate("a"), "ok")
        self.assertEqual([c[0][0] for c in sleep.call_args_list], [10, 20])

    def test_gives_up_with_actionable_error(self):
        provider = FakeProvider(failures=99)
        provider.min_interval = 0
        provider.backoff_base = 0
        with patch("social_analysis.providers.time.sleep"):
            with self.assertRaisesRegex(ProviderError, "--min-interval"):
                provider.generate("a", retries=2)

    def test_zero_interval_disables_waiting(self):
        provider = FakeProvider()
        provider.min_interval = 0
        with patch("social_analysis.providers.time.sleep") as sleep:
            provider.generate("a")
            provider.generate("b")
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
