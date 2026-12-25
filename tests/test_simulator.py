import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from simulator import (Impression, constant_bid, linear_bid, make_campaign, simulate,
                       simulate_adaptive, simulate_paced, TRAIN_SEEDS, VALIDATION_SEEDS, TEST_SEEDS)


class SimulatorTests(unittest.TestCase):
    def test_first_price_budget_and_late_purchase(self):
        stream = [Impression(0, .1, .2, True, 3), Impression(1, .1, .2, True, 0)]
        result = simulate(stream, .5, constant_bid, .4, 2)
        self.assertAlmostEqual(result['spend'], .4)
        self.assertEqual(result['wins'], 1)
        self.assertEqual(result['purchases_registered_at_end'], 0)
        self.assertEqual(result['purchases_final'], 1)
        self.assertEqual(result['late_purchases'], 1)

    def test_zero_bid_and_no_purchase(self):
        result = simulate([Impression(0, .1, 0, True, 0)], 1, linear_bid, 0, 1)
        self.assertEqual(result['wins'], 0)
        self.assertIsNone(result['final_cpa'])

    def test_reproducibility(self):
        self.assertEqual(make_campaign(17, 2, 5), make_campaign(17, 2, 5))

    def test_seed_splits_are_disjoint(self):
        train, validation, test = map(set, (TRAIN_SEEDS, VALIDATION_SEEDS, TEST_SEEDS))
        self.assertEqual((len(train), len(validation), len(test)), (60, 20, 40))
        self.assertFalse(train & validation or train & test or validation & test)

    def test_changing_delay_keeps_the_rest_of_the_stream(self):
        immediate = make_campaign(17, 2, 10, mean_delay=0)
        delayed = make_campaign(17, 2, 10, mean_delay=24)
        self.assertEqual([(x.hour, x.probability, x.competitor_bid, x.purchase) for x in immediate],
                         [(x.hour, x.probability, x.competitor_bid, x.purchase) for x in delayed])
        self.assertTrue(all(x.delay == 0 for x in immediate))

    def test_shift_changes_only_potential_purchases_after_midpoint(self):
        normal = make_campaign(17, 4, 100, mean_delay=6)
        shifted = make_campaign(17, 4, 100, mean_delay=6,
                                conversion_multiplier_after_midpoint=0)
        for a, b in zip(normal, shifted):
            self.assertEqual((a.hour, a.probability, a.competitor_bid, a.delay),
                             (b.hour, b.probability, b.competitor_bid, b.delay))
            if a.hour < 2:
                self.assertEqual(a.purchase, b.purchase)
            else:
                self.assertFalse(b.purchase)

    def test_future_purchase_does_not_change_earlier_decisions(self):
        original = [Impression(0, .1, .01, True, 3), Impression(1, .1, .01, False, 0)]
        changed = [Impression(0, .1, .01, False, 3), Impression(1, .1, .01, False, 0)]
        first = simulate_adaptive(original, 10, 5, 1, .1, 4)
        second = simulate_adaptive(changed, 10, 5, 1, .1, 4)
        for hour in (0, 1):
            for key in ('spend', 'registered', 'k_used', 'k_next'):
                self.assertEqual(first['trace'][hour][key], second['trace'][hour][key])
        self.assertEqual(first['trace'][2]['registered'], 1)
        self.assertEqual(second['trace'][2]['registered'], 0)

    def test_adaptive_observes_purchase_only_after_delay(self):
        stream = [Impression(0, .1, .01, True, 2.0)]
        result = simulate_adaptive(stream, 10, 10, 1, .1, 3)
        self.assertEqual([row['registered'] for row in result['trace']], [0, 1, 1])
        self.assertEqual([row['eventual_purchases'] for row in result['trace']], [1, 1, 1])
        self.assertAlmostEqual(result['trace'][0]['k_next'], .9)
        self.assertAlmostEqual(result['trace'][1]['k_next'], .99)
        self.assertEqual(result['purchases_final'], 1)

    def test_wait_uses_matching_spend_and_observed_purchase(self):
        stream = [Impression(0, .1, .01, True, 2.0)]
        result = simulate_adaptive(stream, 10, 10, 1, .1, 3, wait_hours=2)
        self.assertEqual(result['trace'][0]['eligible_spend'], 0)
        self.assertEqual(result['trace'][0]['k_next'], 1)
        self.assertAlmostEqual(result['trace'][1]['eligible_spend'], .1)
        self.assertEqual(result['trace'][1]['eligible_registered'], 1)
        self.assertAlmostEqual(result['trace'][1]['k_next'], 1.1)

    def test_adaptive_freezes_k_after_budget_exhaustion(self):
        stream = [Impression(0, .5, .01, True, 2)]
        result = simulate_adaptive(stream, .5, 5, 1, .1, 4)
        self.assertAlmostEqual(result['spend'], .5)
        self.assertEqual([row['k_next'] for row in result['trace']], [1, 1, 1, 1])
        self.assertEqual(result['purchases_final'], 1)

    def test_paced_never_uses_unregistered_purchase(self):
        original = [Impression(0, .1, .01, True, 3)]
        changed = [Impression(0, .1, .01, False, 3)]
        a = simulate_paced(original, 10, 5, 1, .05, .2, 4)
        b = simulate_paced(changed, 10, 5, 1, .05, .2, 4)
        for i in (0, 1):
            self.assertEqual(a['trace'][i], b['trace'][i])
        self.assertEqual(a['trace'][2]['eligible_registered'], 1)

    def test_paced_respects_budget_and_freezes_at_exhaustion(self):
        stream = [Impression(hour, .5, .01, False, 0) for hour in range(3)]
        result = simulate_paced(stream, .5, 5, 1, .1, .2, 3)
        self.assertAlmostEqual(result['spend'], .5)
        self.assertTrue(all(row['k_next'] == 1 for row in result['trace']))


if __name__ == '__main__':
    unittest.main()
