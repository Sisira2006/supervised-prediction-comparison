
# BOUNDARY TESTS
# Supervised Prediction Comparison

import math
import unittest


# --------------------------------
# Numerical Input Validation
# --------------------------------

def validate_numeric_data(values):

    # Check empty input
    if len(values) == 0:
        raise ValueError("Input cannot be empty.")

    result = []

    for value in values:

        # Check whether the value is numeric
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Only numerical values are allowed.")

        # Check for infinity and NaN
        if not math.isfinite(value):
            raise ValueError("Values must be finite.")

        result.append(float(value))

    return result


# --------------------------------
# Boundary Test Cases
# --------------------------------

class TestBoundaryCases(unittest.TestCase):

    # Test 1: Empty input
    def test_empty_input(self):
        with self.assertRaises(ValueError):
            validate_numeric_data([])

    # Test 2: Single value
    def test_single_value(self):
        result = validate_numeric_data([5])
        self.assertEqual(result, [5.0])

    # Test 3: Zero value
    def test_zero_value(self):
        result = validate_numeric_data([0])
        self.assertEqual(result, [0.0])

    # Test 4: Negative values
    def test_negative_values(self):
        result = validate_numeric_data([-5, -2])
        self.assertEqual(result, [-5.0, -2.0])

    # Test 5: Duplicate values
    def test_duplicate_values(self):
        result = validate_numeric_data([3, 3, 1])
        self.assertEqual(result, [3.0, 3.0, 1.0])

    # Test 6: Invalid text input
    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            validate_numeric_data([10, "hello", 20])

    # Test 7: Infinity input
    def test_infinity_input(self):
        with self.assertRaises(ValueError):
            validate_numeric_data([10, float("inf")])

    # Test 8: NaN input
    def test_nan_input(self):
        with self.assertRaises(ValueError):
            validate_numeric_data([10, float("nan")])


# --------------------------------
# Run All Tests
# --------------------------------

if __name__ == "__main__":

    test_suite = unittest.TestLoader().loadTestsFromTestCase(
        TestBoundaryCases
    )

    test_runner = unittest.TextTestRunner(verbosity=2)

    test_runner.run(test_suite)
