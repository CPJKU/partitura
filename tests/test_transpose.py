#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This module contains tests for the key estimation methods.
"""

import unittest

from partitura import EXAMPLE_MUSICXML
from partitura import load_score
from partitura.score import Interval, KeySignature
from partitura.utils.music import transpose, transpose_note_attributes
import numpy as np


class TransposeScoreByInterval(unittest.TestCase):
    def test_transpose(self):
        score = load_score(EXAMPLE_MUSICXML)

        # Test transposing up a diminished fifth
        # A4 C5 E5 -> Eb5 Gb5 Bb5 (from C to Gb key)
        interval = Interval(number=5, quality="d", direction="up")
        new_score = transpose(score, interval, transpose_key_signatures=True)
        note_array = new_score.note_array(include_pitch_spelling=True)
        steps = np.array(["E", "G", "B"])
        alters = np.array([-1, -1, -1])
        octaves = np.array([5, 5, 5])
        self.assertEqual(np.all(steps == note_array["step"]), True)
        self.assertEqual(np.all(alters == note_array["alter"]), True)
        self.assertEqual(np.all(octaves == note_array["octave"]), True)
        self.assertEqual(next(new_score[0].iter_all(KeySignature)).name, "Gb")

        # Test transposing down a diminished fifth
        # A4 C5 E5 -> D#4 F#4 A#4 (from C to F# key)
        interval = Interval(number=5, quality="d", direction="down")
        new_score = transpose(score, interval, transpose_key_signatures=True)
        note_array = new_score.note_array(include_pitch_spelling=True)
        steps = np.array(["D", "F", "A"])
        alters = np.array([1, 1, 1])
        octaves = np.array([4, 4, 4])
        self.assertEqual(np.all(steps == note_array["step"]), True)
        self.assertEqual(np.all(alters == note_array["alter"]), True)
        self.assertEqual(np.all(octaves == note_array["octave"]), True)
        self.assertEqual(next(new_score[0].iter_all(KeySignature)).name, "F#")


class CompoundIntervals(unittest.TestCase):
    def test_semitones(self):
        self.assertEqual(Interval(8, "P").semitones, 12)
        self.assertEqual(Interval(9, "m").semitones, 13)
        self.assertEqual(Interval(9, "M").semitones, 14)
        self.assertEqual(Interval(10, "M").semitones, 16)
        self.assertEqual(Interval(11, "A").semitones, 18)
        self.assertEqual(Interval(12, "d").semitones, 18)
        self.assertEqual(Interval(15, "P").semitones, 24)
        # Simple intervals are unchanged
        self.assertEqual(Interval(3, "M").semitones, 4)
        self.assertEqual(Interval(7, "m").semitones, 10)

    def test_simple_number_and_octaves(self):
        for number, simple, octaves in [
            (1, 1, 0),
            (7, 7, 0),
            (8, 1, 1),
            (9, 2, 1),
            (14, 7, 1),
            (15, 1, 2),
        ]:
            interval = Interval(number, "M" if simple in (2, 3, 6, 7) else "P")
            self.assertEqual(interval.simple_number, simple)
            self.assertEqual(interval.octaves, octaves)

    def test_change_quality(self):
        self.assertEqual(Interval(11, "P").change_quality(1).quality, "A")
        self.assertEqual(Interval(12, "P").change_quality(-1).quality, "d")
        self.assertEqual(Interval(8, "P").change_quality(1).quality, "A")
        self.assertEqual(Interval(9, "M").change_quality(-1).quality, "m")
        self.assertEqual(Interval(10, "m").change_quality(1).quality, "M")

    def test_transpose_note_attributes(self):
        cases = [
            # (interval, step, alter, octave, expected)
            (Interval(8, "P"), "C", 0, 4, ("C", 0, 5)),
            (Interval(8, "P", "down"), "C", 0, 4, ("C", 0, 3)),
            (Interval(9, "M"), "C", 0, 4, ("D", 0, 5)),
            (Interval(9, "M", "down"), "C", 0, 4, ("B", -1, 2)),
            (Interval(10, "m"), "A", 0, 4, ("C", 0, 6)),
            (Interval(10, "M", "down"), "E", 0, 5, ("C", 0, 4)),
            (Interval(11, "A"), "C", 0, 4, ("F", 1, 5)),
            (Interval(12, "d"), "C", 0, 4, ("G", -1, 5)),
            (Interval(15, "P"), "C", 0, 4, ("C", 0, 6)),
            (Interval(15, "P", "down"), "F", 1, 4, ("F", 1, 2)),
        ]
        for interval, step, alter, octave, expected in cases:
            self.assertEqual(
                transpose_note_attributes(interval, step, alter, octave),
                expected,
                msg=f"{interval.quality}{interval.number} {interval.direction}",
            )

    def test_transpose_score_octave(self):
        score = load_score(EXAMPLE_MUSICXML)
        original = score.note_array(include_pitch_spelling=True)
        for direction, shift in [("up", 1), ("down", -1)]:
            new_score = transpose(score, Interval(8, "P", direction))
            note_array = new_score.note_array(include_pitch_spelling=True)
            self.assertTrue(np.all(note_array["step"] == original["step"]))
            self.assertTrue(np.all(note_array["alter"] == original["alter"]))
            self.assertTrue(np.all(note_array["octave"] == original["octave"] + shift))
            self.assertTrue(
                np.all(note_array["pitch"] == original["pitch"] + 12 * shift)
            )
