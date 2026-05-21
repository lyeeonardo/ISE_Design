from __future__ import annotations

import unittest

from counting import DirectionalLineCounter, TrackClassVotes


class DirectionalLineCounterTest(unittest.TestCase):
    def test_left_to_right_crossing_counts_once(self):
        counter = DirectionalLineCounter(line_x=50, direction="ltr")

        self.assertIsNone(counter.update(track_id=1, center=(40, 10), label=1, timestamp_sec=0.0))
        event = counter.update(track_id=1, center=(60, 10), label=1, timestamp_sec=1.0)

        self.assertIsNotNone(event)
        self.assertEqual(counter.total_count, 1)

    def test_right_to_left_is_ignored_for_ltr_counter(self):
        counter = DirectionalLineCounter(line_x=50, direction="ltr")

        counter.update(track_id=1, center=(60, 10), label=1, timestamp_sec=0.0)
        event = counter.update(track_id=1, center=(40, 10), label=1, timestamp_sec=1.0)

        self.assertIsNone(event)
        self.assertEqual(counter.total_count, 0)

    def test_object_that_never_crosses_is_ignored(self):
        counter = DirectionalLineCounter(line_x=50, direction="ltr")

        counter.update(track_id=1, center=(30, 10), label=1, timestamp_sec=0.0)
        event = counter.update(track_id=1, center=(45, 10), label=1, timestamp_sec=1.0)

        self.assertIsNone(event)
        self.assertEqual(counter.total_count, 0)

    def test_same_track_is_counted_once(self):
        counter = DirectionalLineCounter(line_x=50, direction="ltr")

        counter.update(track_id=1, center=(40, 10), label=1, timestamp_sec=0.0)
        self.assertIsNotNone(counter.update(track_id=1, center=(60, 10), label=1, timestamp_sec=1.0))
        counter.update(track_id=1, center=(40, 10), label=1, timestamp_sec=2.0)
        second_event = counter.update(track_id=1, center=(60, 10), label=1, timestamp_sec=3.0)

        self.assertIsNone(second_event)
        self.assertEqual(counter.total_count, 1)

    def test_label_filter_excludes_non_selected_classes(self):
        counter = DirectionalLineCounter(line_x=50, direction="ltr", allowed_labels={1})

        counter.update(track_id=1, center=(40, 10), label=2, timestamp_sec=0.0)
        blocked_event = counter.update(track_id=1, center=(60, 10), label=2, timestamp_sec=1.0)
        counter.update(track_id=2, center=(40, 10), label=1, timestamp_sec=0.0)
        allowed_event = counter.update(track_id=2, center=(60, 10), label=1, timestamp_sec=1.0)

        self.assertIsNone(blocked_event)
        self.assertIsNotNone(allowed_event)
        self.assertEqual(counter.total_count, 1)

    def test_per_type_counts_aggregate(self):
        counter = DirectionalLineCounter(line_x=50, direction="ltr")

        counter.update(track_id=1, center=(40, 10), label=1, timestamp_sec=0.0)
        counter.update(track_id=1, center=(60, 10), label=1, timestamp_sec=1.0)
        counter.update(track_id=2, center=(40, 10), label=2, timestamp_sec=0.0)
        counter.update(track_id=2, center=(60, 10), label=2, timestamp_sec=1.0)
        counter.update(track_id=3, center=(40, 10), label=1, timestamp_sec=0.0)
        counter.update(track_id=3, center=(60, 10), label=1, timestamp_sec=1.0)

        self.assertEqual(counter.total_count, 3)
        self.assertEqual(counter.counts_by_label, {1: 2, 2: 1})

    def test_class_smoothing_chooses_strongest_vote(self):
        votes = TrackClassVotes()

        votes.update(track_id=1, label=1, score=0.3)
        votes.update(track_id=1, label=2, score=0.8)
        votes.update(track_id=1, label=1, score=0.4)

        self.assertEqual(votes.best_label(track_id=1, fallback_label=1), 2)
        self.assertEqual(votes.best_label(track_id=2, fallback_label=3), 3)


if __name__ == "__main__":
    unittest.main()
