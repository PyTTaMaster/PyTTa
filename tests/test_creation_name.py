"""
Tests for the creation name of PyTTa objects: it is a convenience, and
failing to find it must not stop an object from being created. Each test
pins one rule.
"""
import unittest
from unittest import mock

import numpy as np

import pytta
from pytta.classes import _instanceinfo


def from_a_function_whose_first_local_is_an_array(data):
    return pytta.SignalObj(data, 'time', 8000)


def from_a_function_whose_first_local_is_not_set_yet():
    signal = pytta.SignalObj(np.ones(16), 'time', 8000)
    return signal


class TestCreationName(unittest.TestCase):

    def test_object_is_created_wherever_the_call_is(self):
        for make in (
                lambda: from_a_function_whose_first_local_is_an_array(
                    np.ones(16)),
                from_a_function_whose_first_local_is_not_set_yet,
                lambda: [pytta.SignalObj(np.ones(16), 'time', 8000)
                         for _ in range(2)][0]):
            signal = make()
            self.assertEqual(signal.numSamples, 16)
            self.assertIsInstance(signal.creation_name, str)

    def test_name_of_the_class_when_the_name_is_not_found(self):
        def fail(self):
            raise _instanceinfo.InstanceCreationError('no frame')
        with mock.patch.object(_instanceinfo.RememberInstanceCreationInfo,
                               '__init__', fail):
            signal = pytta.SignalObj(np.ones(16), 'time', 8000)
        self.assertEqual(signal.creation_name, 'SignalObj')
        self.assertIsNone(signal.creation_file)
        self.assertEqual(signal.samplingRate, 8000)

    def test_name_is_still_found_in_the_plain_case(self):
        mySignal = pytta.SignalObj(np.ones(16), 'time', 8000)
        self.assertEqual(mySignal.creation_name, 'mySignal')


if __name__ == '__main__':
    unittest.main()
