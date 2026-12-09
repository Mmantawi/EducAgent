import random
import unittest

from eduagent_kg.tracing.bkt import BKTParams
from eduagent_kg.tracing.evaluate import Prediction, Response, auc, compare, shuffled
from eduagent_kg.tracing.state import STRONG, WEAK, PrerequisiteGraph, StudentState

CHAIN = [f"k{i}" for i in range(8)]
CHAIN_PREREQS = {CHAIN[i]: {CHAIN[i - 1]} for i in range(1, len(CHAIN))}


def synthetic_students(count: int = 300, seed: int = 1) -> dict[str, list[Response]]:
    """Each student knows the first few skills of the chain and none after: the graph is true."""
    rng = random.Random(seed)
    students = {}
    for n in range(count):
        level = rng.randint(0, len(CHAIN))
        order = rng.sample(CHAIN, len(CHAIN))
        students[f"s{n}"] = [Response(skill, rng.random() < (0.9 if CHAIN.index(skill) < level else 0.15))
                             for skill in order for _ in range(2)]
    return students


class GraphTests(unittest.TestCase):
    def test_neighbours_directions_and_decay(self):
        graph = PrerequisiteGraph({"b": {"a"}, "c": {"b"}, "d": {"c"}})
        right = graph.neighbours("c", True)
        self.assertEqual(right["b"], STRONG)
        self.assertEqual(right["a"], STRONG * 0.5)
        self.assertEqual(right["d"], WEAK)
        wrong = graph.neighbours("c", False)
        self.assertEqual(wrong["d"], STRONG)
        self.assertEqual(wrong["b"], WEAK)
        self.assertNotIn("c", right)

    def test_shared_evidence_has_no_learning_step(self):
        params = BKTParams(prior=0.25, learn=0.15, guess=0.1, slip=0.1)
        state = StudentState(PrerequisiteGraph({"b": {"a"}}), prior=0.25)
        state.observe(["b"], True, params)
        self.assertAlmostEqual(state.get("b"), 0.7875)          # full update, with learning
        self.assertAlmostEqual(state.get("a"), 0.25 + 0.5 * (0.75 - 0.25))  # half the Bayes step


class EvaluateTests(unittest.TestCase):
    def test_auc(self):
        def p(chance, correct):
            return Prediction(0, True, chance, correct)
        self.assertEqual(auc([p(0.9, True), p(0.1, False)]), 1.0)
        self.assertEqual(auc([p(0.1, True), p(0.9, False)]), 0.0)
        self.assertEqual(auc([p(0.5, True), p(0.5, False)]), 0.5)
        self.assertIsNone(auc([p(0.5, True)]))

    def test_true_graph_beats_none_and_shuffled_on_new_skills(self):
        students = synthetic_students()
        results = compare(students, {
            "none": None,
            "graph": PrerequisiteGraph(CHAIN_PREREQS),
            "shuffled": PrerequisiteGraph(shuffled(CHAIN_PREREQS, seed=3)),
        })
        self.assertEqual(results["none"]["new skill"]["auc"], 0.5)  # every first answer gets the prior
        self.assertGreater(results["graph"]["new skill"]["auc"], 0.7)
        self.assertGreater(results["graph"]["new skill"]["auc"], results["shuffled"]["new skill"]["auc"])
        self.assertGreater(results["graph"]["first 10"]["auc"], results["none"]["first 10"]["auc"])

    def test_shuffled_keeps_link_count(self):
        shuffled_links = shuffled(CHAIN_PREREQS, seed=0)
        self.assertEqual(sum(map(len, shuffled_links.values())), sum(map(len, CHAIN_PREREQS.values())))


if __name__ == "__main__":
    unittest.main()
