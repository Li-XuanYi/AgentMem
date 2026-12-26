from unittest import TestCase

from agentmem import RecencyMemory


class RecencyMemoryTests(TestCase):
    def test_evicts_oldest_across_tasks(self):
        memory = RecencyMemory[str](2)
        memory.write("task A / step 1")
        memory.write("task A / step 2")
        previous = memory.read()
        memory.write("task B / step 1")
        self.assertEqual(memory.read(), ("task A / step 2", "task B / step 1"))
        self.assertEqual(previous, ("task A / step 1", "task A / step 2"))

    def test_zero_capacity_never_retains_items(self):
        memory = RecencyMemory[int](0)
        memory.write(1)
        self.assertEqual(memory.read(), ())

    def test_clear_isolates_runs(self):
        memory = RecencyMemory[int](1)
        memory.write(1)
        memory.clear()
        self.assertEqual(memory.read(), ())
        memory.write(2)
        self.assertEqual(memory.read(), (2,))

    def test_rejects_invalid_capacity(self):
        with self.assertRaises(ValueError):
            RecencyMemory(-1)
        for invalid in (True, 1.5, "2"):
            with self.subTest(capacity=invalid), self.assertRaises(TypeError):
                RecencyMemory(invalid)
